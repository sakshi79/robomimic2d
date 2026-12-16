"""Tunable parameters for the 2D stack env."""
from __future__ import annotations
from dataclasses import dataclass

from envs2d.core.config import BaseConfig

@dataclass
class Stack2DConfig(BaseConfig):
    # blocks: two identical flat blocks (A red, B green)
    block_w: float = 64.0
    block_h: float = 14.0
    block_a_color: str = "Tomato"                
    block_b_color: str = "MediumSeaGreen"        

    # slot: two static walls on the floor, placed at a random x each episode
    slot_width: float = 80.0    # inner width; a fully open gripper spans 2x(finger_offset_open + finger_width) = 112
    wall_height: float = 40.0
    wall_radius: float = 3.0     # walls are 2x(wall_radius) thick
    wall_friction: float = 0.5
    wall_color: str = "LightGray"

    # initial layout(px unless noted)
    layout_margin: float = 5.0  # min free gap between an open finger and a slot wall, the other block or the arena wall


    # success: both blocks in the slot, stacked and released, for success_hold_steps to be True
    stack_tol: float = 0.8         # stacked if the centres' vertical gap > (stack_tol x block_h)
    max_episode_steps: int = 1000  # two pick-and-place moves; Lift uses 400

