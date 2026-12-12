"""
Tunable parameters for the 2D lift env.
"""

from __future__ import annotations
from dataclasses import dataclass

@dataclass
class Lift2DConfig:
    # display/image
    window_size: int = 512
    render_size: int = 96
    render_action: bool = True
    workspace_m: float = 5.12   # physical workspace size in meters (1 px = 1 cm at 512 px)

    # arena
    wall_thickness: float = 3.0
    gravity: float = 980.0
    damping: float = 0.995
    solver_iterations: int = 25     # stiffer contact solve → less jitter

    # gripper - dynamic bodies that ignore gravity (as if carried by an arm)
    finger_length: float = 60.0
    finger_width: float = 14.0
    finger_offset_open: float = 42.0
    finger_offset_closed: float = 8.0
    # gripper_gap = 2 × offset + finger_width
    # 2 × 42 + 14 = 98 open, 2 × 8 + 14 = 30 closed. 
    gripper_mass: float = 1.0
    finger_mass: float = 0.1  # light, so the jaw motor (max_grip_force) can keep fingers up with the base

    # block
    block_size: float = 36.0
    block_mass: float = 1.0

    # contact friction (pymunk multiplies the two shapes' friction at a contact)
    finger_friction: float = 1.8
    block_friction:  float = 1.5

    # grasp — forces are COMPUTED from physics (see __post_init__), not hand-tuned
    grip_close_threshold: float = 0.3
    grip_safety_factor:   float = 2.5   # margin over the minimum holding force
    grasp_slip_dist: float = 4.0    # grasp breaks when block drifts this far from where it was grasped

    # task success: reward = 1 when block is lifted ≥ lift_threshold above floor rest
    # Matches robomimic Lift (0.04 m); our units are ~cm, so 4.0.
    lift_threshold: float = 4.0  # 50.0 original
    success_hold_steps: int = 30  # consecutive lifted control steps before done (3 s at 10 Hz)
    max_episode_steps: int = 400     # control steps before truncation (40 s at 10 Hz); must exceed success_hold_steps

    # control params
    sim_hz: int = 100
    control_hz: int = 10
   

    # Finger (jaw) motor: speed-limited, force-limited.
    # max_grip_force (COMPUTED in __post_init__) = per-jaw normal force N = S·m·g/(2μ).
    jaw_speed: float = 200.0   # commanded open/close speed (px/s); impact knob — keep modest
    

    # base motion: a joint pulls the base toward the target, capped in speed and force
    # max_drive_force (COMPUTED) = S·m·g — also the most the gripper can press on anything.
    max_base_speed: float = 200.0 # a speed cap ensures solver gets enough time to solve constraints
    
    # prevents issues like tunneling effect
    drive_safety_factor: float = 5.0 # drive force in block weights; above ~5.5 a fast carry outruns the grasp and the fingers
    base_correction: float = 0.2 # fraction of the base's position error corrected per substep


    def __post_init__(self):
        # Hold the block by friction on BOTH faces: 2·μ·F ≥ m·g
        #   → F = S · m·g / (2μ),  μ = μ_finger · μ_block (pymunk product rule)
        mu = self.finger_friction * self.block_friction
        self.max_grip_force = self.grip_safety_factor * self.block_mass * self.gravity / (2.0 * mu)
        # Grasp joint may transmit at most the friction budget 2·μ·F before block slips.
        self.max_grasp_force = 2.0 * mu * self.max_grip_force
        self.max_drive_force = self.drive_safety_factor * self.block_mass * self.gravity
        self.px_per_m = self.window_size / self.workspace_m  # 100 px/m at defaults


