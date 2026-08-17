"""
lqr baseline controller for triple pendulum residual RL:
env_action = clip(lqr_action(state) + residual_scale * policy(obs), -1, 1)

solves local equilibrium via classical control so RL only learns recovery
outside the linear regime
"""

from __future__ import annotations

import numpy as np
import mujoco
from scipy.linalg import solve_discrete_are


def linearize_lqr(
    env,
    Q: np.ndarray | None = None,
    R: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    linearizes MuJoCo dynamics at upright equilibrium via central finite differences.
    manual step rollouts bypass RK4 compatibility issues with mujoco.mjd_transitionFD.

    returns LQR gain matrix K (nu x nx) and system matrices (A, B).
    """
    model = env.unwrapped.model
    data = env.unwrapped.data
    frame_skip = env.unwrapped.frame_skip

    nq, nv, nu = model.nq, model.nv, model.nu
    nx = nq + nv

    def step_frameskip(x: np.ndarray, u: np.ndarray) -> np.ndarray:
        data.qpos[:] = x[:nq]
        data.qvel[:] = x[nq:]
        data.ctrl[:] = u
        for _ in range(frame_skip):
            mujoco.mj_step(model, data)
        return np.concatenate([data.qpos.copy(), data.qvel.copy()])

    x0 = np.zeros(nx)
    u0 = np.zeros(nu)
    eps = 1e-6

    A = np.zeros((nx, nx))
    for i in range(nx):
        dx = np.zeros(nx)
        dx[i] = eps
        A[:, i] = (step_frameskip(x0 + dx, u0) - step_frameskip(x0 - dx, u0)) / (2 * eps)

    B = np.zeros((nx, nu))
    for i in range(nu):
        du = np.zeros(nu)
        du[i] = eps
        B[:, i] = (step_frameskip(x0, u0 + du) - step_frameskip(x0, u0 - du)) / (2 * eps)

    if Q is None:
        weights = [1.0] + [20.0] * (nq - 1) + [1.0] + [2.0] * (nv - 1)
        Q = np.diag(weights[:nx])
    if R is None:
        R = np.array([[0.05]])

    P = solve_discrete_are(A, B, Q, R)
    K = np.linalg.inv(R + B.T @ P @ B) @ (B.T @ P @ A)

    # restore internal simulation state after finite difference passes
    mujoco.mj_resetData(model, data)

    return K, A, B


def state_from_obs(raw_obs: np.ndarray, nq: int, nv: int) -> np.ndarray:
    """reconstructs state [qpos, qvel] from model observations"""
    n_links = nq - 1
    cart_pos = raw_obs[..., 0:1]
    sin_a = raw_obs[..., 1:1 + n_links]
    cos_a = raw_obs[..., 1 + n_links:1 + 2 * n_links]
    angles = np.arctan2(sin_a, cos_a)
    qvel = raw_obs[..., 1 + 2 * n_links:1 + 2 * n_links + nv]
    return np.concatenate([cart_pos, angles, qvel], axis=-1)


def lqr_action(K: np.ndarray, raw_obs: np.ndarray, nq: int, nv: int) -> np.ndarray:
    """computes linear state feedback control action"""
    x = state_from_obs(raw_obs, nq, nv)
    return -(x @ K.T)


def combine_from_checkpoint(ckpt: dict, raw_obs: np.ndarray, residual: np.ndarray) -> np.ndarray:
    """
    combines policy residual with checkpointed LQR baseline
    """
    K = ckpt.get("lqr_K")
    if K is None:
        return residual
    nq, nv = ckpt["lqr_nq"], ckpt["lqr_nv"]
    scale = ckpt.get("lqr_residual_scale", 1.0)
    lqr_clip = ckpt.get("lqr_clip", 0.7)
    u_lqr = np.clip(lqr_action(K, raw_obs, nq, nv), -lqr_clip, lqr_clip)
    return u_lqr + scale * residual