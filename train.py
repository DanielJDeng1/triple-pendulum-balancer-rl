"""
train.py
ppo training loop for mujoco environments with lqr residual control and online telemetry.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import time
from collections import deque
from dataclasses import dataclass

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter

from agent import ActorCritic
import env_utils 
import lqr_controller


@dataclass
class PPOConfig:
    env_id: str = "InvertedTriplePendulum-v0"
    total_steps: int = 2_000_000_000
    num_envs: int = 8
    num_steps: int = 2048
    num_minibatches: int = 32
    update_epochs: int = 10
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    clip_vloss: bool = True
    ent_coef: float = 0.0
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    learning_rate: float = 3e-4
    anneal_lr: bool = False
    adaptive_lr: bool = True
    lr_min: float = 1e-5
    lr_max: float = 5e-4
    lr_decay_factor: float = 0.7
    lr_increase_factor: float = 1.03
    hidden_size: int = 128
    obs_clip: float = 10.0
    seed: int = 1
    checkpoint_every_updates: int = 10
    run_name: str = "ppo_triple_pendulum"
    healthy_z: float | None = None
    reset_noise_scale: float | None = None
    target_kl: float | None = 0.02
    anneal_log_std: bool = True
    log_std_init: float = 0.0
    log_std_final: float = -2.0
    use_lqr_baseline: bool = True
    lqr_residual_scale_init: float = 0.05
    lqr_residual_scale: float = 0.3
    lqr_clip_init: float = 0.95
    lqr_clip: float = 0.7
    normalize_rewards: bool = True
    reward_clip: float = 10.0


class RunningMeanStd:
    """online welford tracking for feature and return normalization."""

    def __init__(self, shape: tuple, epsilon: float = 1e-4):
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = epsilon

    def update(self, x: np.ndarray):
        batch_mean = np.mean(x, axis=0)
        batch_var = np.var(x, axis=0)
        batch_count = x.shape[0]

        delta = batch_mean - self.mean
        tot_count = self.count + batch_count

        new_mean = self.mean + delta * batch_count / tot_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + np.square(delta) * self.count * batch_count / tot_count
        new_var = m2 / tot_count

        self.mean, self.var, self.count = new_mean, new_var, tot_count

    def normalize(self, x: np.ndarray, clip: float) -> np.ndarray:
        normed = (x - self.mean) / np.sqrt(self.var + 1e-8)
        return np.clip(normed, -clip, clip)


def make_env(env_id: str, seed: int, env_kwargs: dict | None = None):
    env_kwargs = env_kwargs or {}

    def thunk():
        env = gym.make(env_id, **env_kwargs)
        env = gym.wrappers.RecordEpisodeStatistics(env)
        env.action_space.seed(seed)
        env.observation_space.seed(seed)
        return env
    return thunk


def get_device() -> torch.device:
    if torch.cuda.is_available():
        try:
            # verify backend kernel execution before selecting cuda
            _ = torch.zeros(1, device="cuda") + 1
            return torch.device("cuda")
        except RuntimeError as e:
            print(
                "[warn] CUDA device detected but a test kernel failed to run "
                f"({e}). Falling back to CPU."
            )
            return torch.device("cpu")
    return torch.device("cpu")


def main(cfg: PPOConfig):
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    device = get_device()
    print(f"[info] using device: {device}")

    run_dir = os.path.join("runs", cfg.run_name)
    os.makedirs(run_dir, exist_ok=True)
    os.makedirs("models", exist_ok=True)
    writer = SummaryWriter(run_dir)
    writer.add_text("config", str(cfg))

    status_path = os.path.join(run_dir, "status.json")
    stats_path = os.path.join(run_dir, "stats.json")
    stats_history: list[dict] = []

    def write_status(state: str, **extra):
        payload = {
            "state": state,
            "run_name": cfg.run_name,
            "env_id": cfg.env_id,
            "device": str(device),
            "num_envs": cfg.num_envs,
            "total_steps": cfg.total_steps,
            "checkpoint_path": os.path.join("models", f"{cfg.run_name}.pth"),
            "start_time": start_time_wall,
            "timestamp": time.time(),
        }
        payload.update(extra)
        tmp = status_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(payload, f)
        os.replace(tmp, status_path)

    def write_stats():
        tmp = stats_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(stats_history, f)
        os.replace(tmp, stats_path)

    start_time_wall = time.time()
    write_status("running")

    env_kwargs = {}
    if cfg.healthy_z is not None:
        env_kwargs["healthy_z"] = cfg.healthy_z
    if cfg.reset_noise_scale is not None:
        env_kwargs["reset_noise_scale"] = cfg.reset_noise_scale
    envs = gym.vector.SyncVectorEnv(
        [make_env(cfg.env_id, cfg.seed + i, env_kwargs) for i in range(cfg.num_envs)]
    )
    obs_dim = int(np.prod(envs.single_observation_space.shape))
    act_dim = int(np.prod(envs.single_action_space.shape))

    lqr_K = None
    if cfg.use_lqr_baseline:
        try:
            probe_env = gym.make(cfg.env_id, **env_kwargs)
            lqr_K, lqr_A, lqr_B = lqr_controller.linearize_lqr(probe_env)
            probe_nq, probe_nv = probe_env.unwrapped.model.nq, probe_env.unwrapped.model.nv
            probe_env.close()
            stability_margin = np.max(np.abs(np.linalg.eigvals(lqr_A - lqr_B @ lqr_K)))
            print(f"[info] LQR baseline active: gain shape {lqr_K.shape}, "
                  f"closed-loop spectral radius {stability_margin:.4f} (<1 is locally stable)")
        except Exception as e:  # pragma: no cover
            print(f"[warn] LQR linearization failed ({e}); continuing without LQR baseline.")
            lqr_K = None
    act_low = torch.as_tensor(envs.single_action_space.low, device=device)
    act_high = torch.as_tensor(envs.single_action_space.high, device=device)

    agent = ActorCritic(obs_dim, act_dim, cfg.hidden_size).to(device)

    if cfg.anneal_log_std:
        # lock std parameter so explicit decay schedule governs action noise
        agent.actor_log_std.requires_grad_(False)

    optimizer = optim.Adam(
        [p for p in agent.parameters() if p.requires_grad], lr=cfg.learning_rate, eps=1e-5
    )

    obs_rms = RunningMeanStd(shape=(obs_dim,))
    ret_rms = RunningMeanStd(shape=())
    running_returns = np.zeros(cfg.num_envs, dtype=np.float64)

    def normalize_rewards(reward: np.ndarray, done: np.ndarray) -> np.ndarray:
        if not cfg.normalize_rewards:
            return reward
        nonlocal running_returns
        running_returns = running_returns * cfg.gamma + reward
        ret_rms.update(running_returns)
        normed = reward / np.sqrt(ret_rms.var + 1e-8)
        normed = np.clip(normed, -cfg.reward_clip, cfg.reward_clip)
        running_returns[done] = 0.0  # reset return tracking on episode boundary
        return normed

    batch_size = cfg.num_envs * cfg.num_steps
    minibatch_size = batch_size // cfg.num_minibatches
    num_updates = cfg.total_steps // batch_size

    # initialize rollout buffers
    obs_buf = torch.zeros((cfg.num_steps, cfg.num_envs, obs_dim), device=device)
    actions_buf = torch.zeros((cfg.num_steps, cfg.num_envs, act_dim), device=device)
    logprobs_buf = torch.zeros((cfg.num_steps, cfg.num_envs), device=device)
    rewards_buf = torch.zeros((cfg.num_steps, cfg.num_envs), device=device)
    dones_buf = torch.zeros((cfg.num_steps, cfg.num_envs), device=device)
    values_buf = torch.zeros((cfg.num_steps, cfg.num_envs), device=device)

    raw_next_obs, _ = envs.reset(seed=cfg.seed)
    obs_rms.update(raw_next_obs)
    next_obs = torch.as_tensor(
        obs_rms.normalize(raw_next_obs, cfg.obs_clip), dtype=torch.float32, device=device
    )
    next_done = torch.zeros(cfg.num_envs, device=device)
    raw_obs_cur = raw_next_obs

    recent_returns: deque = deque(maxlen=50)
    recent_lengths: deque = deque(maxlen=50)

    # capture interruption signals to flush checkpoints before exit
    stop_requested = {"flag": False}

    def _handle_stop(signum, frame):
        stop_requested["flag"] = True

    signal.signal(signal.SIGINT, _handle_stop)
    signal.signal(signal.SIGTERM, _handle_stop)

    global_step = 0
    start_time = time.time()
    interrupted = False

    def save_checkpoint():
        ckpt_path = os.path.join("models", f"{cfg.run_name}.pth")
        torch.save({
            "model_state_dict": agent.state_dict(),
            "obs_dim": obs_dim,
            "act_dim": act_dim,
            "hidden_size": cfg.hidden_size,
            "env_id": cfg.env_id,
            "env_kwargs": env_kwargs,
            "global_step": global_step,
            "obs_rms_mean": obs_rms.mean,
            "obs_rms_var": obs_rms.var,
            "obs_rms_count": obs_rms.count,
            "obs_clip": cfg.obs_clip,
            "lqr_K": lqr_K,
            "lqr_residual_scale": cfg.lqr_residual_scale,
            "lqr_clip": cfg.lqr_clip,
            "lqr_nq": probe_nq if lqr_K is not None else None,
            "lqr_nv": probe_nv if lqr_K is not None else None,
        }, ckpt_path)
        return ckpt_path

    for update in range(1, num_updates + 1):
        if stop_requested["flag"]:
            interrupted = True
            print(f"\n[info] stop requested — exiting after update {update - 1}.")
            break

        if cfg.anneal_lr:
            frac = 1.0 - (update - 1.0) / num_updates
            optimizer.param_groups[0]["lr"] = frac * cfg.learning_rate

        # progress fraction drives parameter annealing schedules across training
        progress = (update - 1.0) / max(num_updates - 1, 1)

        if cfg.anneal_log_std:
            target_log_std = cfg.log_std_init + progress * (cfg.log_std_final - cfg.log_std_init)
            with torch.no_grad():
                agent.actor_log_std.fill_(target_log_std)

        current_residual_scale = (
            cfg.lqr_residual_scale_init
            + progress * (cfg.lqr_residual_scale - cfg.lqr_residual_scale_init)
        )
        current_lqr_clip = cfg.lqr_clip_init + progress * (cfg.lqr_clip - cfg.lqr_clip_init)

        # collect environment rollouts
        for step in range(cfg.num_steps):
            global_step += cfg.num_envs
            obs_buf[step] = next_obs
            dones_buf[step] = next_done

            with torch.no_grad():
                action, logprob, _, value = agent.get_action_and_value(next_obs)
                values_buf[step] = value

            actions_buf[step] = action
            logprobs_buf[step] = logprob

            residual_np = action.cpu().numpy()
            if lqr_K is not None:
                lqr_u = lqr_controller.lqr_action(lqr_K, raw_obs_cur, probe_nq, probe_nv)
                lqr_u = np.clip(lqr_u, -current_lqr_clip, current_lqr_clip)
                combined_action = lqr_u + current_residual_scale * residual_np
            else:
                combined_action = residual_np
            clipped_action = np.clip(combined_action, act_low.cpu().numpy(), act_high.cpu().numpy())

            raw_next_obs, reward, terminated, truncated, infos = envs.step(clipped_action)
            done = np.logical_or(terminated, truncated)

            obs_rms.update(raw_next_obs)
            next_obs_np = obs_rms.normalize(raw_next_obs, cfg.obs_clip)

            rewards_buf[step] = torch.as_tensor(
                normalize_rewards(reward, done), dtype=torch.float32, device=device
            )
            next_obs = torch.as_tensor(next_obs_np, dtype=torch.float32, device=device)
            next_done = torch.as_tensor(done, dtype=torch.float32, device=device)
            raw_obs_cur = raw_next_obs

            if "episode" in infos:
                ep_returns = infos["episode"]["r"]
                ep_lengths = infos["episode"]["l"]
                mask = infos["_episode"] if "_episode" in infos else None
                for i in range(cfg.num_envs):
                    if mask is None or mask[i]:
                        writer.add_scalar("charts/episodic_return", ep_returns[i], global_step)
                        writer.add_scalar("charts/episodic_length", ep_lengths[i], global_step)
                        recent_returns.append(float(ep_returns[i]))
                        recent_lengths.append(float(ep_lengths[i]))

        # compute generalized advantage estimates
        with torch.no_grad():
            next_value = agent.get_value(next_obs)
            advantages = torch.zeros_like(rewards_buf, device=device)
            last_gae_lam = torch.zeros(cfg.num_envs, device=device)
            for t in reversed(range(cfg.num_steps)):
                if t == cfg.num_steps - 1:
                    next_non_terminal = 1.0 - next_done
                    next_val = next_value
                else:
                    next_non_terminal = 1.0 - dones_buf[t + 1]
                    next_val = values_buf[t + 1]
                delta = rewards_buf[t] + cfg.gamma * next_val * next_non_terminal - values_buf[t]
                last_gae_lam = delta + cfg.gamma * cfg.gae_lambda * next_non_terminal * last_gae_lam
                advantages[t] = last_gae_lam
            returns = advantages + values_buf

        b_obs = obs_buf.reshape(-1, obs_dim)
        b_actions = actions_buf.reshape(-1, act_dim)
        b_logprobs = logprobs_buf.reshape(-1)
        b_advantages = advantages.reshape(-1)
        b_returns = returns.reshape(-1)
        b_values = values_buf.reshape(-1)

        # update policy and value networks
        b_inds = np.arange(batch_size)
        clipfracs = []
        approx_kl = torch.tensor(0.0)
        epochs_run = 0
        kl_triggered = False
        for epoch in range(cfg.update_epochs):
            epochs_run = epoch + 1
            np.random.shuffle(b_inds)
            for start in range(0, batch_size, minibatch_size):
                mb_inds = b_inds[start:start + minibatch_size]

                _, new_logprob, entropy, new_value = agent.get_action_and_value(
                    b_obs[mb_inds], b_actions[mb_inds]
                )
                log_ratio = new_logprob - b_logprobs[mb_inds]
                ratio = log_ratio.exp()

                with torch.no_grad():
                    # k3 kl estimator (low variance, non-negative)
                    approx_kl = ((ratio - 1) - log_ratio).mean()
                    clipfracs.append(((ratio - 1.0).abs() > cfg.clip_coef).float().mean().item())

                mb_advantages = b_advantages[mb_inds]
                mb_advantages = (mb_advantages - mb_advantages.mean()) / (mb_advantages.std() + 1e-8)

                pg_loss1 = -mb_advantages * ratio
                pg_loss2 = -mb_advantages * torch.clamp(ratio, 1 - cfg.clip_coef, 1 + cfg.clip_coef)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                if cfg.clip_vloss:
                    v_loss_unclipped = (new_value - b_returns[mb_inds]) ** 2
                    v_clipped = b_values[mb_inds] + torch.clamp(
                        new_value - b_values[mb_inds], -cfg.clip_coef, cfg.clip_coef
                    )
                    v_loss_clipped = (v_clipped - b_returns[mb_inds]) ** 2
                    v_loss = 0.5 * torch.max(v_loss_unclipped, v_loss_clipped).mean()
                else:
                    v_loss = 0.5 * ((new_value - b_returns[mb_inds]) ** 2).mean()

                entropy_loss = entropy.mean()
                loss = pg_loss - cfg.ent_coef * entropy_loss + cfg.vf_coef * v_loss

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), cfg.max_grad_norm)
                optimizer.step()

                if cfg.target_kl is not None and approx_kl.item() > cfg.target_kl:
                    # check kl boundary per minibatch to prevent target overshoot
                    kl_triggered = True
                    break
            if kl_triggered:
                # terminate epoch loop early when kl target is breached
                break

        if cfg.adaptive_lr and not cfg.anneal_lr:
            current_lr = optimizer.param_groups[0]["lr"]
            if kl_triggered and epochs_run <= 2:
                # shrink learning rate on early kl limit breaches
                current_lr *= cfg.lr_decay_factor
            elif not kl_triggered and epochs_run == cfg.update_epochs:
                # scale up learning rate when full epoch budget completes under target kl
                current_lr *= cfg.lr_increase_factor
            optimizer.param_groups[0]["lr"] = float(np.clip(current_lr, cfg.lr_min, cfg.lr_max))

        # record telemetry and export runtime metrics
        sps = int(global_step / (time.time() - start_time))
        writer.add_scalar("charts/learning_rate", optimizer.param_groups[0]["lr"], global_step)
        writer.add_scalar("charts/action_std", agent.actor_log_std.exp().mean().item(), global_step)
        writer.add_scalar("losses/value_loss", v_loss.item(), global_step)
        writer.add_scalar("losses/policy_loss", pg_loss.item(), global_step)
        writer.add_scalar("losses/entropy", entropy_loss.item(), global_step)
        writer.add_scalar("losses/approx_kl", approx_kl.item(), global_step)
        writer.add_scalar("losses/clipfrac", float(np.mean(clipfracs)), global_step)
        writer.add_scalar("charts/epochs_run", epochs_run, global_step)
        writer.add_scalar("charts/SPS", sps, global_step)

        avg_return_str = f"{np.mean(recent_returns):.1f}" if recent_returns else "n/a"
        avg_length_str = f"{np.mean(recent_lengths):.0f}" if recent_lengths else "n/a"
        kl_note = f" [kl-stop @ epoch {epochs_run}/{cfg.update_epochs}]" if kl_triggered else ""
        action_std = agent.actor_log_std.exp().mean().item()
        print(f"[update {update}/{num_updates}] step={global_step} sps={sps} "
              f"avg_return(last{len(recent_returns)})={avg_return_str} "
              f"avg_length={avg_length_str} "
              f"policy_loss={pg_loss.item():.4f} value_loss={v_loss.item():.4f} "
              f"approx_kl={approx_kl.item():.4f} action_std={action_std:.4f} "
              f"residual_scale={current_residual_scale:.4f} lqr_clip={current_lqr_clip:.4f}{kl_note}")

        stats_history.append({
            "update": update,
            "num_updates": num_updates,
            "global_step": global_step,
            "sps": sps,
            "elapsed": time.time() - start_time,
            "avg_return": float(np.mean(recent_returns)) if recent_returns else None,
            "avg_length": float(np.mean(recent_lengths)) if recent_lengths else None,
            "policy_loss": pg_loss.item(),
            "value_loss": v_loss.item(),
            "learning_rate": optimizer.param_groups[0]["lr"],
            "approx_kl": approx_kl.item(),
            "epochs_run": epochs_run,
            "action_std": action_std,
        })
        write_stats()
        write_status("running", update=update, num_updates=num_updates, global_step=global_step,
                     sps=sps, avg_return=stats_history[-1]["avg_return"])

        if update % cfg.checkpoint_every_updates == 0 or update == num_updates:
            ckpt_path = save_checkpoint()
            print(f"[info] checkpoint saved -> {ckpt_path}")

    if interrupted:
        ckpt_path = save_checkpoint()
        print(f"[info] final checkpoint saved on stop -> {ckpt_path}")

    write_status("stopped" if interrupted else "finished", global_step=global_step,
                 update=update, num_updates=num_updates)

    envs.close()
    writer.close()


def parse_args() -> PPOConfig:
    p = argparse.ArgumentParser()
    p.add_argument("--env-id", type=str, default="InvertedTriplePendulum-v0")
    p.add_argument("--total-steps", type=int, default=1_000_000)
    p.add_argument("--num-envs", type=int, default=8)
    p.add_argument("--num-steps", type=int, default=2048)
    p.add_argument("--learning-rate", type=float, default=3e-4)
    p.add_argument("--anneal-lr", action="store_true",
                   help="enable linear learning rate decay.")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--run-name", type=str, default="ppo_triple_pendulum")
    p.add_argument("--healthy-z", type=float, default=None,
                   help="tip height threshold for termination.")
    p.add_argument("--reset-noise-scale", type=float, default=None,
                   help="initial state noise distribution scale.")
    p.add_argument("--target-kl", type=float, default=0.02,
                   help="kl divergence limit for early update termination.")
    p.add_argument("--no-anneal-log-std", action="store_true",
                   help="leave policy log_std as an unconstrained learned parameter.")
    p.add_argument("--log-std-final", type=float, default=-2.0,
                   help="target log_std value at end of training.")
    p.add_argument("--no-lqr-baseline", action="store_true",
                   help="disable lqr baseline and train policy from scratch.")
    p.add_argument("--lqr-residual-scale", type=float, default=0.3,
                   help="target scaling factor for policy action residual.")
    p.add_argument("--lqr-residual-scale-init", type=float, default=0.05,
                   help="initial scaling factor for policy action residual.")
    p.add_argument("--lqr-clip", type=float, default=0.7,
                   help="target saturation limit for lqr baseline output.")
    p.add_argument("--lqr-clip-init", type=float, default=0.95,
                   help="initial saturation limit for lqr baseline output.")
    p.add_argument("--no-adaptive-lr", action="store_true",
                   help="disable adaptive learning rate adjustments.")
    p.add_argument("--no-reward-norm", action="store_true",
                   help="disable running reward variance normalization.")
    p.add_argument("--reward-clip", type=float, default=10.0,
                   help="clipping threshold for normalized reward values.")
    args = p.parse_args()
    return PPOConfig(
        env_id=args.env_id,
        total_steps=args.total_steps,
        num_envs=args.num_envs,
        num_steps=args.num_steps,
        learning_rate=args.learning_rate,
        anneal_lr=args.anneal_lr,
        seed=args.seed,
        run_name=args.run_name,
        healthy_z=args.healthy_z,
        reset_noise_scale=args.reset_noise_scale,
        target_kl=None if args.target_kl is not None and args.target_kl < 0 else args.target_kl,
        anneal_log_std=not args.no_anneal_log_std,
        log_std_final=args.log_std_final,
        use_lqr_baseline=not args.no_lqr_baseline,
        lqr_residual_scale=args.lqr_residual_scale,
        lqr_residual_scale_init=args.lqr_residual_scale_init,
        lqr_clip=args.lqr_clip,
        lqr_clip_init=args.lqr_clip_init,
        adaptive_lr=not args.no_adaptive_lr,
        normalize_rewards=not args.no_reward_norm,
        reward_clip=args.reward_clip,
    )


if __name__ == "__main__":
    main(parse_args())