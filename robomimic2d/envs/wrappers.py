"""Gymnasium wrappers for the 2D envs."""

from __future__ import annotations

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from robomimic2d.core.robomimic_io import to_robomimic_obs, to_env_action

class RobomimicIOWrapper(gym.Wrapper):
    """Speak robomimic's units: obs dict in meters + uint8 HWC image, actions as
    [dx, dy] displacement in meters + binary grip (same format as the converted hdf5)."""

    def __init__(self, env: gym.Env):
        super().__init__(env)
        self.px_per_m = env.unwrapped.cfg.px_per_m
        self.action_space = spaces.Box(low=np.array([-np.inf, -np.inf, 0.0], dtype=np.float32),
                                        high=np.array([np.inf, np.inf, 1.0], dtype=np.float32), dtype=np.float32)
        self._info = None

    def _convert(self, obs, info):
        self._info = info
        return to_robomimic_obs(obs, info, self.px_per_m)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        return self._convert(obs, info), info          

    def reset_to(self, state):
        obs, info = self.env.unwrapped.reset_to(state)
        return self._convert(obs, info), info  

    def step(self, action):
        env_action = to_env_action(np.asarray(action), self._info["pos_agent"], self.px_per_m)
        obs, reward, terminated, truncated, info = self.env.step(env_action)
        return self._convert(obs, info), reward, terminated, truncated, info
        
                           