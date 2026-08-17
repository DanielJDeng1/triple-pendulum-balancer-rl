# Triple Pendulum RL

A reinforcement learning project that trains an agent to balance a triple inverted pendulum on a cart using PPO with a classical LQR baseline controller. Includes a custom MuJoCo environment, a Tkinter dashboard for running and monitoring training, and tools for evaluating and watching trained checkpoints.

This project extends an earlier double pendulum RL project. Gymnasium includes a double inverted pendulum environment, but not a triple one, so I had to build the environment myself: the MuJoCo model, the observation and reward design, termination conditions, all of it. Standard PPO also struggled here in a way it hadn't on the double pendulum. A triple pendulum has more unstable modes and only one actuator to control all three links. A policy trained from scratch spent most of its budget rediscovering basic stabilization instead of actually improving.

What worked was linearizing the system's dynamics, solving for an LQR gain, and having PPO learn a residual correction on top of that baseline rather than learning the entire controller. Before switching to this setup, I tested LQR by itself against the reset distribution. It already reached the max episode length on a large share of resets, so I used it as the baseline for PPO.

I diagnosed the remaining failures the same way: I ran pure LQR on the same seeds where the trained policy was failing. Some of those starting states are unrecoverable no matter how good the controller is. More training wouldn't fix those cases. I also tried loosening the termination height (`healthy_z`), but that only delayed the failure. I ended up tuning the reset distribution instead.

## Setup

Clone the repository and create a virtual environment:

```bash
git clone https://github.com/DanielJDeng1/triple-pendulum-balancer-rl
cd triple-pendulum-balancer-rl

python -m venv venv
.\venv\Scripts\Activate.ps1        # Windows
# source venv/bin/activate         # macOS / Linux

pip install -r requirements.txt
```

Requires `torch`, `gymnasium[mujoco]`, `mujoco`, `scipy`, `numpy`, and `tensorboard`.

## Running the Project

### GUI

```bash
python gui_launcher.py
```

Starts training runs and browses saved checkpoints without the command line.

### Training from the command line

```bash
python train.py --run-name ppo_triple_pendulum --total-steps 15000000 --num-envs 8
```

Checkpoints go to `models/<run-name>.pth`, per-update stats go to `runs/<run-name>/stats.json`, and progress prints live:

```
[update 411/915] step=6733824 sps=6541 avg_return(last50)=6940.2 avg_length=698
policy_loss=0.0136 value_loss=0.0354 approx_kl=0.0219 action_std=0.2308
residual_scale=0.2412 lqr_clip=0.7614
```

### Watching a checkpoint

```bash
python live_view.py --checkpoint models/ppo_triple_pendulum.pth
```

Reloads weights as the checkpoint file updates, so it can watch a training run live.

### Evaluating models

```bash
python evaluate.py --checkpoint models/ppo_triple_pendulum.pth --episodes 50
```

```
episode   1/50 | return= 9949.52 | length=1000
episode   9/50 | return=   68.60 | length=8
...
Evaluation summary
mean length:      725.4
```

## Key Configuration Options

| Flag | Default | What it does |
|---|---|---|
| `--total-steps` | `1,000,000` | Total environment steps for the run |
| `--num-envs` | `8` | Parallel environments |
| `--healthy-z` | env default (`1.5`) | Tip height at or below which an episode terminates |
| `--reset-noise-scale` | env default (`0.06`) | Scale of random initial perturbation. I picked this by sweeping the value and checking how often it produced unrecoverable resets, while keeping enough difficulty for the residual policy to matter |
| `--target-kl` | `0.02` | Per-minibatch KL early-stop threshold; negative disables it |
| `--no-anneal-log-std` | off | Disable the exploration-noise annealing schedule |
| `--no-lqr-baseline` | off | Disable the LQR baseline; policy outputs the full action from scratch |
| `--lqr-residual-scale` / `--lqr-residual-scale-init` | `0.3` / `0.05` | Final and starting weight of the learned residual, ramped over training |
| `--lqr-clip` / `--lqr-clip-init` | `0.7` / `0.95` | Final and starting headroom reserved for the residual against the LQR term |
| `--no-adaptive-lr` | off | Disable the KL-responsive learning rate adjustment |
| `--no-reward-norm` | off | Disable running return normalization |

Run `python train.py --help` for the full list.

## Project Structure

```text
triple_pendulum_rl/
├── agent.py                        # Actor-critic network
├── env_utils.py                    # Environment registration, checkpoint I/O, camera config
├── inverted_triple_pendulum.xml    # MuJoCo model: cart + 3 hinge-chained poles
├── inverted_triple_pendulum_env.py # Custom Gymnasium environment
├── lqr_controller.py               # Dynamics linearization, LQR gain, residual combination
├── train.py                        # PPO training loop
├── evaluate.py                     # Batch evaluation harness
├── live_view.py                    # Live checkpoint viewer (reloads on file change)
├── view_sim.py                     # Standalone MuJoCo viewer (random policy or checkpoint)
└── gui_launcher.py                 # Tkinter training/monitoring dashboard
```

## How It Works

**Observation space** (12-dim): cart position, sin/cos of each of the three hinge angles, cart and hinge angular velocities, cart constraint force.

**Reward**: alive bonus minus a distance penalty and a velocity penalty, with velocity penalties weighted more heavily on the outer links. Rewards are normalized at training time using a running estimate of the discounted return's standard deviation.

**Action**: `clip(lqr_action(state) + residual_scale * policy(obs), -1, 1)`. The LQR gain comes from linearizing the dynamics around the upright equilibrium and solving the discrete algebraic Riccati equation, computed once per run. `lqr_clip` controls how much of the actuator range LQR is allowed to use, and `residual_scale` controls how much weight the learned correction gets. Both ramp over training: LQR has most of the authority early, when the residual is still close to noise, and the residual gets more room later once it has actually learned something.

**PPO details**: I use a fixed annealing schedule for exploration noise (`action_std`) because learning it directly didn't give it a reason to decrease. Each policy update checks its running KL divergence after every minibatch. If it goes over `target_kl`, the update stops early instead of finishing a fixed number of epochs regardless of how far that's already moved the policy. The learning rate adjusts based on how early that check fires. It shrinks after overshoots and grows back when updates keep finishing their full epoch budget without getting close to the limit.

## Known Limitations

A residual policy on top of a local LQR baseline can't recover from starting states that go into a large-angle tumble before the residual has time to act. I confirmed this by running pure LQR on the same seeds where the trained policy fails, and it fails at the same episode lengths. So more training doesn't help here. The problem comes from the reset distribution combined with LQR only being a valid controller locally, near the upright position.

`--reset-noise-scale` is the right knob if this needs to change. I tried loosening `--healthy-z` first and rejected it. It just delays reporting a failure that already happened instead of producing a real recovery.

Actually fixing this would require a policy that can perform a swing-up or other recovery maneuver. That's outside the scope of this project.