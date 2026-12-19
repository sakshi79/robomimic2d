"""2D stack task: place both blocks in the slot, one on top of the other (either order)."""
from __future__ import annotations
import numpy as np
import pygame
import pymunk
from pymunk.vec2d import Vec2d

from robomimic2d.envs.env_base import Env2DBase
from .config import Stack2DConfig

class Stack2DEnv(Env2DBase):
    config_cls = Stack2DConfig
    caption = "2D Stack Env"
    TASK_STATE_DIM = 1   # slot centre x (px)

    def _build_task(self):
        cfg = self.cfg
        # Slot walls hang off one static body, moving the slot is a single position update.
        self.slot = pymunk.Body(body_type=pymunk.Body.STATIC)
        self.slot.position = Vec2d(cfg.window_size/2, cfg.window_size - cfg.wall_thickness)
        self.space.add(self.slot)
        for side in (-1, 1):
            x = side * (cfg.slot_width/2 + cfg.wall_radius)
            wall = pymunk.Segment(self.slot, (x,0), (x, -cfg.wall_height), cfg.wall_radius)
            wall.friction = cfg.wall_friction
            wall.color = pygame.Color(cfg.wall_color)
            self.space.add(wall)
        size = (cfg.block_w, cfg.block_h)
        self.block_a, self.block_a_shape = self.add_object(size=size, color=cfg.block_a_color)
        self.block_b, self.block_b_shape = self.add_object(size=size, color=cfg.block_b_color)

    
    def _get_task_state(self):
        return np.array([self.slot.position.x])

    def _set_task_state(self, s):
        self.slot.position = Vec2d(float(s[0]), self.slot.position.y)
        self.space.reindex_shapes_for_body(self.slot)

    def _sample_init(self, rng):
        cfg, ws = self.cfg, self.cfg.window_size
        open_half = cfg.finger_offset_open + cfg.finger_width          # block centre to an open finger's outer face
        slot_half = cfg.slot_width / 2 + 2 * cfg.wall_radius            # slot centre to a wall's outer face
        slot_clear = slot_half + open_half + cfg.layout_margin          # min |block centre - slot centre|
        block_clear = open_half + cfg.block_w / 2 + cfg.layout_margin   # min |block centre - block centre|
        block_lo = int(cfg.wall_thickness + open_half + cfg.layout_margin)   # open fingers clear the arena walls
        slot_lo = int(cfg.wall_thickness + slot_half)                        # slot walls stay inside the arena
        while True:
            sx = float(rng.integers(slot_lo, ws - slot_lo))    # slot walls inside arena
            ax, bx = (float(rng.integers(block_lo, ws - block_lo)) for _ in range(2))   # within gripper reach
            if abs(ax - sx) >= slot_clear and abs(bx - sx) >= slot_clear and abs(ax - bx) >= block_clear:
                break  # ensuring enough space for grasp in the initial layout
            
        gx = float(rng.integers(100, ws-100))
        gy = float(rng.integers(ws//4, ws//2))
        y = self.floor_rest_y(cfg.block_h)
        return np.array([gx, gy, ax, y, bx, y, sx], dtype=np.float32)

    def in_slot(self, body) -> bool:
        return abs(body.position.x - self.slot.position.x) < self.cfg.slot_width/2

    def _touching(self) -> bool:
        hits = []
        self.block_a.each_arbiter(lambda arb: hits.append(self.block_b_shape in arb.shapes))
        return any(hits)

    def _check_success(self) -> bool:
        a, b = self.block_a, self.block_b
        stacked = abs(a.position.y - b.position.y) > self.cfg.stack_tol * self.cfg.block_h   # one above the other
        return (self.in_slot(a) and self.in_slot(b) and stacked and self._touching() and not self.gripper.grasped)
