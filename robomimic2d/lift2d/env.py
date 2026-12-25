"""2D parallel-gripper lift task: grasp the block and lift it above the floor"""
from __future__ import annotations
import numpy as np

from robomimic2d.envs.env_base import Env2DBase
from .config import Lift2DConfig


class Lift2DEnv(Env2DBase):
    config_cls = Lift2DConfig
    caption = "2D Lift Env"

    def _build_task(self):
        cfg = self.cfg
        self.block, self.block_shape = self.add_object((cfg.window_size/2, cfg.window_size - 80))

    def _sample_init(self, rng):
        cfg = self.cfg
        draw = lambda r: float(rng.integers(int(round(r[0])), int(round(r[1]))))  # integer px
        bx = draw(cfg.block_x_range)
        by = self.floor_rest_y()   # on the floor 
        gx = draw(cfg.gripper_x_range)
        gy = draw(cfg.gripper_y_range)
        return np.array([gx, gy, bx, by], dtype=np.float32)

    def _check_success(self) -> bool:
        return self.is_lifted()

    def is_lifted(self) -> bool:
        return self.block.position.y < self.floor_rest_y() - self.cfg.lift_threshold
        

    