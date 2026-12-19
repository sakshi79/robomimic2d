"""Base class for all 2D manipulation tasks: gripper + arena + objects, Gymnasium API.

A task subclass sets `config_cls` / `caption` and implements three hooks:
    _build_task()          add graspable objects (self.add_object) and any static task geometry
    _sample_init(rng)      initial layout [gx, gy, x0, y0, x1, y1, ...] (gripper, then each object)
    _check_success()       task success predicate, evaluated after every control step

Tasks whose static geometry changes per episode (e.g. a randomly placed slot) also set
TASK_STATE_DIM and implement _get_task_state / _set_task_state (positions in px); that state is
appended to get_state(), to the reset layout, and reported as info["task_state"].
"""

from __future__ import annotations
import numpy as np
import gymnasium as gym
import pymunk
from gymnasium import spaces
from pymunk.vec2d import Vec2d

from robomimic2d.core.config import BaseConfig
from robomimic2d.core.physics import build_space, add_walls, make_block, ContactCounter
from robomimic2d.core.gripper import Gripper
from robomimic2d.core.render import Renderer

OBJ_STATE_DIM = 6    # x, y, angle, vx, vy, angular_velocity

class Env2DBase(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 10}
    reward_range = (0.0, 1.0)
    config_cls = BaseConfig
    caption = "RoboMimic2D"
    TASK_STATE_DIM = 0

    def __init__(self, config: BaseConfig | None = None, reset_to_state=None, render_mode: str | None = None, **overrides):
        self.cfg = config if config is not None else self.config_cls(**overrides)
        self.reset_to_state = reset_to_state
        self.render_mode = render_mode
        self.latest_action = None
        self.renderer = Renderer(self.cfg, self.caption)

        # Runtime handles (created in reset())
        self.space: pymunk.Space | None = None
        self.gripper: Gripper | None = None
        self.objects: list[pymunk.Body] = []
        self.object_shapes: list[pymunk.Shape] = []
        self.contacts: ContactCounter | None = None

        ws, rs = self.cfg.window_size, self.cfg.render_size
        self.observation_space = spaces.Dict({
            'image': spaces.Box(low=0, high=1, shape=(3,rs,rs), dtype=np.float32),
            'agent_pos': spaces.Box(low=0, high=ws, shape=(2,), dtype=np.float32)
        })
        self.action_space = spaces.Box(
            low = np.array([0.0, 0.0, -1.0], dtype=np.float32),
            high = np.array([float(ws), float(ws), 1.0], dtype=np.float32),
            shape=(3,), dtype=np.float32,
        )

    # ---- task hooks ----------------------------------------------------------

    def _build_task(self):
        raise NotImplementedError

    def _sample_init(self, rng: np.random.Generator) -> np.ndarray:
        raise NotImplementedError

    def _check_success(self) -> bool:
        raise NotImplementedError 

    def _get_task_state(self) -> np.ndarray:
        return np.zeros(0)

    def _set_task_state(self, s):
        pass

    def is_success(self) -> bool:
        return self._check_success()


    # ---- helpers for tasks -------------------------------------------------------

    def add_object(self, position=(0.0, 0.0), **block_kwargs):
        """Add a graspable block; its index in self.objects is its id in the state vector."""
        body, shape = make_block(self.space, self.cfg, position, **block_kwargs)
        self.objects.append(body)
        self.object_shapes.append(shape)
        return body, shape

    def floor_rest_y(self, size: float | None = None) -> float:
        """Centre y of a block of this size resting on the floor."""
        cfg = self.cfg
        size = cfg.block_size if size is None else size
        return cfg.window_size - cfg.wall_thickness - size/2

    # ---- lifecycle -----------------------------------------------------------

    def _setup(self):
        cfg = self.cfg
        self.space = build_space(cfg)
        add_walls(self.space, size=cfg.window_size, thickness=cfg.wall_thickness)
        self.gripper = Gripper(self.space, cfg, position=(cfg.window_size/2, cfg.window_size//3))
        self.objects, self.object_shapes = [], []
        self._build_task()
        self.contacts = ContactCounter(self.space)

    def get_state(self) -> np.ndarray:
        obj = [[*b.position, b.angle, *b.velocity, b.angular_velocity] for b in self.objects]
        return np.concatenate([self.gripper.get_state(), np.ravel(obj), self._get_task_state()])

    def reset_to(self, state):
        """ Restore a get_state() vector exactly, without stepping physics."""
        if self.space is None:
            self._setup()
        s, k = np.asarray(state, dtype=np.float64), Gripper.STATE_DIM
        self._set_task_state(s[k + OBJ_STATE_DIM * len(self.objects):])
        for i, b in enumerate(self.objects):
            o = s[k + OBJ_STATE_DIM * i: k + OBJ_STATE_DIM * (i+1)]
            b.position, b.angle = Vec2d(*o[0:2]), float(o[2])
            b.velocity, b.angular_velocity = Vec2d(*o[3:5]), float(o[5])
            self.space.reindex_shapes_for_body(b)
        self.gripper.set_state(s[:k], self.objects)
        self.contacts.reset()
        self._steps = self._success_steps = 0
        return self._get_obs(), self._get_info()

    def set_state_from_poses(self, agent_xy, gripper_gap, object_poses, grip=-1.0):
        """Place the gripper base at agent_xy with fingers gripper_gap apart (centre to centre, as
        info["gripper_gap"]) and objects at object_poses (n, 3: x, y, angle), all in px, at rest and with
        no grasp joint. No physics step: draws a scene that comes from elsewhere (e.g. a 3D sim)."""
        if self.space is None:
            self._setup()
        cfg = self.cfg
        x, y = float(agent_xy[0]), float(agent_xy[1])
        half, fy = float(gripper_gap) / 2, y + cfg.finger_length / 2
        g = np.zeros(Gripper.STATE_DIM)
        g[0:4] = x, y, x, y                     # control target, base position
        g[6:8] = x - half, fy                   # left finger centre
        g[10:12] = x + half, fy                 # right finger centre
        g[14] = grip
        obj = np.zeros((len(self.objects), OBJ_STATE_DIM))
        obj[:, :3] = np.reshape(object_poses, (-1, 3))
        return self.reset_to(np.concatenate([g, obj.ravel(), self._get_task_state()]))

    
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._setup()
        self._steps = self._success_steps = 0
        state = (options or {}).get("reset_to_state", self.reset_to_state)
        if state is None:
            state = self._sample_init(self.np_random)
        self._set_state(state)
        return self._get_obs(), self._get_info()

    def _set_state(self, state):
        """Place gripper, objects and task geometry from a layout [gx, gy, x0, y0, ..., task_state]
        and settle one substep."""
        self._set_task_state(np.asarray(state[2 + 2*len(self.objects):], dtype=np.float64))
        self.gripper.set_pose((float(state[0]), float(state[1])))
        for b, (x,y) in zip(self.objects, np.reshape(state[2:2 + 2*len(self.objects)], (-1,2))):
            b.position = Vec2d(float(x), float(y))
            b.velocity = Vec2d(0,0)
            b.angle = 0.0
        self.space.step(1.0 / self.cfg.sim_hz)

    def step(self, action):
        cfg = self.cfg
        dt = 1.0 / cfg.sim_hz
        n_steps = cfg.sim_hz //cfg.control_hz
        self.contacts.reset()

        if action is not None:
            self.latest_action = np.asarray(action, dtype= np.float32).copy()
            tx, ty = float(action[0]), float(action[1])
            self.gripper.set_grip(np.clip(action[2], -1.0, 1.0))
            self.gripper.drive_base((tx,ty))
            self.gripper.drive_fingers()
            for _ in range(n_steps):
                self.gripper.update_grasp(self.object_shapes)
                self.space.step(dt)

        success = self._check_success()
        reward = 1.0 if success else 0.0    # robomimic style sparse reward
        self._success_steps = self._success_steps + 1 if success else 0
        self._steps += 1
        truncated = self._steps >= cfg.max_episode_steps
        terminated = self._success_steps >= cfg.success_hold_steps
        return self._get_obs(), reward, terminated, truncated, self._get_info()

    # ---- render / obs / info -------------------------------------------------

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
            "object_poses": np.array([[*b.position, b.angle] for b in self.objects], dtype=np.float32),  # (n, 3)
            "grasped": self.gripper.grasped,
            "grasped_idx": self.gripper.grasped_idx,
            "grip": float(self.gripper.grip_value),
            "gripper_gap": float(self.gripper.right.position.x - self.gripper.left.position.x),
            "n_contacts": int(np.ceil(self.contacts.n / n_steps)),
            "task_state": np.asarray(self._get_task_state(), dtype=np.float32),
            "success": self._success_steps > 0,
        }

    def close(self):
        self.renderer.close()