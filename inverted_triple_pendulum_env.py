"""
inverted_triple_pendulum_env.py

Custom Gymnasium/MuJoCo environment for a triple inverted pendulum on a cart.

Gymnasium ships single and double inverted pendulum MuJoCo environments but not a
triple pendulum, so this extends the double-pendulum's cart and two poles model
(gymnasium.envs.mujoco.InvertedDoublePendulumEnv) with a third hinge-chained pole.
"""

from __future__ import annotations

import os

import numpy as np
from gymnasium import utils
from gymnasium.envs.mujoco import MujocoEnv
from gymnasium.spaces import Box

ASSET_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_XML = os.path.join(ASSET_DIR, "inverted_triple_pendulum.xml")

# default cutoff follows double pendulum's standing height threshold for 1.8m total chain
DEFAULT_HEALTHY_Z = 1.5

DEFAULT_CAMERA_CONFIG = {
    "trackbodyid": 0,
    "distance": 5.5,
    "lookat": np.array((0.0, 0.0, 0.6)),
}


class InvertedTriplePendulumEnv(MujocoEnv, utils.EzPickle):
    """
    continuous cart and pole environment balancing a 3 link chain via force applied to the cart

    observation vector (12d):
    - cart position (1)
    - sin/cos of hinge angles (6)
    - cart and joint velocities clipped to [-10, 10] (4)
    - cart constraint force clipped to [-10, 10] (1)

    reward:
    alive_bonus - distance_penalty - weighted_velocity_penalty
    """

    metadata = {
        "render_modes": ["human", "rgb_array", "depth_array", "rgbd_tuple"],
    }

    def __init__(
        self,
        xml_file: str = DEFAULT_XML,
        frame_skip: int = 5,
        default_camera_config: dict[str, float | int] | None = None,
        healthy_reward: float = 10.0,
        healthy_z: float = DEFAULT_HEALTHY_Z,
        reset_noise_scale: float = 0.06,
        **kwargs,
    ):
        utils.EzPickle.__init__(
            self, xml_file, frame_skip, healthy_z, reset_noise_scale, **kwargs
        )

        self._healthy_reward = healthy_reward
        self._healthy_z = healthy_z
        self._reset_noise_scale = reset_noise_scale

        observation_space = Box(low=-np.inf, high=np.inf, shape=(12,), dtype=np.float64)

        if default_camera_config is None:
            default_camera_config = DEFAULT_CAMERA_CONFIG

        MujocoEnv.__init__(
            self,
            xml_file,
            frame_skip,
            observation_space=observation_space,
            default_camera_config=default_camera_config,
            **kwargs,
        )

        self.metadata = {
            "render_modes": ["human", "rgb_array", "depth_array", "rgbd_tuple"],
            "render_fps": int(np.round(1.0 / self.dt)),
        }

    def step(self, action):
        self.do_simulation(action, self.frame_skip)

        x, _, y = self.data.site_xpos[0]
        observation = self._get_obs()
        terminated = bool(y <= self._healthy_z)
        reward, reward_info = self._get_rew(x, y, terminated)

        info = reward_info

        if self.render_mode == "human":
            self.render()
        # time limits managed externally by gym TimeLimit wrapper
        return observation, reward, terminated, False, info

    def _get_rew(self, x, y, terminated):
        v1, v2, v3 = self.data.qvel[1:4]
        dist_penalty = 0.01 * x**2 + (y - 2) ** 2
        # penalize outer joint velocities more heavily since tip displacement scales with length
        vel_penalty = 1e-3 * v1**2 + 3e-3 * v2**2 + 5e-3 * v3**2
        alive_bonus = self._healthy_reward * int(not terminated)

        reward = alive_bonus - dist_penalty - vel_penalty

        reward_info = {
            "reward_survive": alive_bonus,
            "distance_penalty": -dist_penalty,
            "velocity_penalty": -vel_penalty,
        }

        return reward, reward_info

    def _get_obs(self):
        return np.concatenate(
            [
                self.data.qpos[:1],
                np.sin(self.data.qpos[1:]),
                np.cos(self.data.qpos[1:]),
                np.clip(self.data.qvel, -10, 10),
                np.clip(self.data.qfrc_constraint, -10, 10)[:1],
            ]
        ).ravel()

    def reset_model(self):
        noise_low = -self._reset_noise_scale
        noise_high = self._reset_noise_scale

        self.set_state(
            self.init_qpos
            + self.np_random.uniform(low=noise_low, high=noise_high, size=self.model.nq),
            self.init_qvel
            + self.np_random.standard_normal(self.model.nv) * self._reset_noise_scale,
        )
        return self._get_obs()