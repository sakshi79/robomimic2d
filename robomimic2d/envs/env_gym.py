"""robomimic EnvBase adapter for the 2D envs (counterpart of robomimic.envs.env_gym.EnvGym).

robomimic's own EnvGym flattens observations to {"flat": ...}; this keeps the dict obs, so
robomimic tooling (RolloutPolicy, FrameStackWrapper, run_rollout) works on it directly:

    env = FrameStackWrapper(EnvGym2D("Lift2D"), num_frames=2)

robomimic creates it from dataset and checkpoint metadata once robomimic2d.benchmark.robomimic_plugin.register()
has run (env type ENVS2D_TYPE).
"""
from __future__ import annotations
from copy import deepcopy
import json

import gymnasium as gym
import numpy as np
import robomimic.envs.env_base as EB

import robomimic2d  # noqa: F401  (registers the envs)
from .wrappers import RobomimicIOWrapper


class EnvGym2D(EB.EnvBase):
    def __init__(self, env_name, render=False, render_offscreen=False, use_image_obs=True,
                 use_depth_obs=False, postprocess_visual_obs=False, lang=None, **kwargs):
        self._env_name = env_name
        self._init_kwargs = deepcopy(kwargs)
        self._render = render
        self.env = RobomimicIOWrapper(gym.make(env_name, **kwargs).unwrapped)
        self.seed = None          # seed for the next reset(); robomimic's reset() takes no arguments
        self._obs = self._info = None
        self._reward = 0.0
        self._terminated = False

    # ---- core API -------------------------------------------------------------

    def step(self, action):
        self._obs, self._reward, self._terminated, truncated, self._info = self.env.step(action)
        if self._render:
            self.render()
        return self._obs, self._reward, self._terminated or truncated, self._info

    def reset(self):
        self._obs, self._info = self.env.reset(seed=self.seed)
        self._reward, self._terminated = 0.0, False
        return self._obs

    def reset_to(self, state):
        """state: {"states": flat sim state} as stored in the hdf5."""
        self._obs, self._info = self.env.reset_to(state["states"])
        self._reward, self._terminated = 0.0, False
        return self._obs

    def render(self, mode="human", height=None, width=None, camera_name=None):
        """mode="rgb_array" returns an image of side `height` (default: the observation size)."""
        env = self.env.unwrapped
        if mode == "human" or not height:
            img = env.render_frame(mode)
        else:
            obs_size, env.cfg.render_size = env.cfg.render_size, int(height)   # e.g. 512 for rollout videos
            try:
                img = env.render_frame(mode)
            finally:
                env.cfg.render_size = obs_size
        return None if mode == "human" else img

    def get_observation(self, obs=None):
        return self._obs if obs is None else obs

    def get_state(self):
        return {"states": self.env.unwrapped.get_state()}

    def get_reward(self):
        return self._reward

    def get_goal(self):
        raise NotImplementedError

    def set_goal(self, **kwargs):
        raise NotImplementedError

    def is_done(self):
        return self._terminated

    def is_success(self):
        return {"task": bool(self._info["success"]) if self._info else False}

    # ---- metadata -------------------------------------------------------------

    @property
    def action_dimension(self):
        return self.env.action_space.shape[0]

    @property
    def name(self):
        return self._env_name

    @property
    def type(self):
        from robomimic2d.benchmark.robomimic_plugin import ENVS2D_TYPE
        return ENVS2D_TYPE

    def serialize(self):
        return dict(env_name=self.name, type=self.type, env_kwargs=deepcopy(self._init_kwargs))

    @classmethod
    def create_for_data_processing(cls, env_name, camera_names=None, camera_height=None, camera_width=None,
                                   reward_shaping=False, render=None, render_offscreen=None,
                                   use_image_obs=None, use_depth_obs=None, **kwargs):
        return cls(env_name=env_name, render=False, **kwargs)

    @property
    def rollout_exceptions(self):
        return ()

    @property
    def base_env(self):
        return self.env.unwrapped

    def __repr__(self):
        return self.name + "\n" + json.dumps(self._init_kwargs, sort_keys=True, indent=4)