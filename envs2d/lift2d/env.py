"""2D parallel-gripper lift task."""
from __future__ import annotations
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from pymunk.vec2d import Vec2d

from .config import Lift2DConfig
from .physics import build_space, add_walls, make_block, ContactCounter
from .gripper import Gripper
from .render import Renderer


class Lift2DEnv(gym.Env):
    """2D parallel-gripper lift task."""

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 10}
    reward_range = (0.0, 1.0)

    def __init__(self, config: Lift2DConfig | None = None, reset_to_state=None, render_mode: str | None = None, **overrides):
        self.cfg = config if config is not None else Lift2DConfig(**overrides)
        self.reset_to_state = reset_to_state
        self.render_mode = render_mode
        self.latest_action = None

        self.renderer = Renderer(self.cfg)

        # Runtime handles (created in reset())
        self.space = None
        self.gripper: Gripper | None = None
        self.block = None
        self.block_shape = None
        self.contacts: ContactCounter | None = None

        ws, rs = self.cfg.window_size, self.cfg.render_size
        self.observation_space = spaces.Dict({
            'image': spaces.Box(low=0, high=1, shape=(3, rs, rs), dtype=np.float32),
            'agent_pos': spaces.Box(low=0, high=ws, shape=(2,), dtype=np.float32),
        })
        self.action_space = spaces.Box(
            low=np.array([0.0, 0.0, -1.0], dtype=np.float32),
            high=np.array([float(ws), float(ws), 1.0], dtype=np.float32),
            shape=(3,), dtype=np.float32,
        )

    # ---- seeding -----------------------------------------------------------

    # def seed(self, seed=None):
    #     """Not needed in Gym 1.3.x"""
    #     if seed is None:
    #         seed = np.random.randint(0, 25536)
    #     self._seed = seed
    #     self.np_random = np.random.default_rng(seed)

    # ---- lifecycle ---------------------------------------------------------

    def _setup(self):
        cfg = self.cfg
        self.space = build_space(cfg)
        add_walls(self.space, size=cfg.window_size, thickness=cfg.wall_thickness)
        self.gripper = Gripper(self.space, cfg, position=(cfg.window_size / 2, cfg.window_size // 3))
        self.block, self.block_shape = make_block(
            self.space, cfg, position=(cfg.window_size / 2, cfg.window_size - 80))
        self.contacts = ContactCounter(self.space)

    def get_state(self) -> np.ndarray:
        b = self.block
        return np.concatenate([self.gripper.get_state(),
                            np.array([*b.position, b.angle, *b.velocity, b.angular_velocity])])


    def reset_to(self, state):
        """Restore a get_state() vector exactly, without stepping physics."""
        if self.space is None:
            self._setup()
        s, k = np.asarray(state, dtype=np.float64), Gripper.STATE_DIM
        b = self.block
        b.position, b.angle = Vec2d(*s[k:k+2]), float(s[k+2])
        b.velocity, b.angular_velocity = Vec2d(*s[k+3:k+5]), float(s[k+5])
        self.space.reindex_shapes_for_body(b)
        self.gripper.set_state(s[:k], b)
        self.contacts.reset()
        self._steps = self._lift_steps = 0
        return self._get_obs(), self._get_info()

    def is_lifted(self) -> bool:
        cfg = self.cfg
        floor_rest_y = cfg.window_size - cfg.wall_thickness - cfg.block_size/2
        return self.block.position.y < floor_rest_y - cfg.lift_threshold
    
    def reset(self, *, seed=None, options=None):
        """ For Gymnasium 1.3 API""" 
        super().reset(seed=seed)
        self._setup()
        self._lift_steps = 0
        self._steps = 0
        state = (options or {}).get("reset_to_state", self.reset_to_state)
        if state is None:
            rs, ws = self.np_random, self.cfg.window_size
            bx = float(rs.integers(100, ws - 100))
            by = float(ws - self.cfg.wall_thickness - self.cfg.block_size / 2)  # on the floor
            gx = float(rs.integers(100, ws - 100))
            gy = float(rs.integers(ws // 4, ws // 2))
            state = np.array([gx, gy, bx, by], dtype=np.float32)
        self._set_state(state)
        return self._get_obs(), self._get_info()

    def _set_state(self, state):
        gx, gy, bx, by = (float(v) for v in state[:4])
        self.gripper.set_pose((gx, gy))
        self.block.position = Vec2d(bx, by)
        self.block.velocity = Vec2d(0, 0)
        self.block.angle = 0.0
        self.space.step(1.0 / self.cfg.sim_hz)

    def step(self, action):
        cfg = self.cfg
        dt = 1.0 / cfg.sim_hz
        n_steps = cfg.sim_hz // cfg.control_hz
        self.contacts.reset()

        if action is not None:
            self.latest_action = np.asarray(action, dtype=np.float32).copy()
            tx, ty = float(action[0]), float(action[1])
            self.gripper.set_grip(np.clip(action[2], -1.0, 1.0))
            self.gripper.drive_base((tx, ty))
            self.gripper.drive_fingers()
            for _ in range(n_steps):
                self.gripper.update_grasp(self.block_shape)
                self.space.step(dt)
            

        # Reward on successful lift: block above floor rest by ≥ lift_threshold pixels.
        lifted = self.is_lifted() 
        reward = 1.0 if lifted else 0.0 # robomimic style
        self._lift_steps = self._lift_steps + 1 if lifted else 0
        self._steps += 1
        truncated = self._steps >= cfg.max_episode_steps
        terminated = self._lift_steps >= cfg.success_hold_steps
        # truncated = False       # wrap with gymnasium.wrappers.TimeLimit if needed
        return self._get_obs(), reward, terminated, truncated, self._get_info()

    # ---- render / obs / info ----------------------------------------------

    def render(self):
        if self.render_mode is None:
            return None
        frame = self.render_frame(self.render_mode)
        return None if self.render_mode == "human" else frame

    def render_frame(self, mode: str):
        return self.renderer.render(self.space, self.gripper, mode)

    def _get_obs(self) -> dict:
        img = self.render_frame("rgb_array")
        return {
            "image": np.moveaxis(img.astype(np.float32) / 255.0, -1, 0),
            "agent_pos": np.array(self.gripper.base.position, dtype=np.float32),
        }

    def _get_info(self) -> dict:
        cfg = self.cfg
        n_steps = cfg.sim_hz // cfg.control_hz
        return {
            "pos_agent": np.array(self.gripper.base.position, dtype=np.float32),
            "vel_agent": np.array(self.gripper.base.velocity, dtype=np.float32),
            "block_pose": np.array(list(self.block.position) + [self.block.angle], dtype=np.float32),
            "grasped": self.gripper.grasped,
            "grip": float(self.gripper.grip_value),
            "gripper_gap": float(self.gripper.right.position.x - self.gripper.left.position.x),
            "n_contacts": int(np.ceil(self.contacts.n / n_steps)),
        }

    def close(self):
        self.renderer.close()