"""
Parallel-jaw gripper: force-limited dynamic base + dynamic fingers.
- The action target moves an invisible kinematic control body.
    A PivotJoint pulls the dynmaic base toward it at up max_base_speed with at most max_drive_force,
    so the gripper can never press on anything harder than max_drive_force.
- Each finger drives a GrooveJoint rail on the base (open/close axis only) 
    and is driven by a jaw motor: a PivotJoint toward the command open/close stop,
    capped at jaw_speed and max_grip_force. Contact with the block stop a closing finger.
- Grasp is detected from contacts: grip closed AND both fingers press the block side-on
    and have stalled short of their closed stop. A grasp joint (Pivot + gear) then holds
    the block, capped at the friction budget max_grasp_force = 2·μ·N.
    Grasp breaks on grip release OR friction slip (block drifts by grasp_slip_dist from grasp point).
"""

from __future__ import annotations
from .config import BaseConfig
import numpy as np
import pygame 
import pymunk 
from pymunk.vec2d import Vec2d


def _no_gravity(body, gravity, damping, dt):
    """Dynamic bodies that ignore gravity (as if carried by an arm)."""
    pymunk.Body.update_velocity(body, (0.0, 0.0), damping, dt)

class Gripper:
    def __init__(self, space: pymunk.Space, cfg: BaseConfig, position):
        self.space = space
        self.cfg = cfg
        self.grip_value: float = -1.0

        # Grasp state
        self.grasped: bool = False
        self.grasped_idx: int = -1      # index (into the env's object list) of the held object
        self._grasp_joints: list[pymunk.Constraint] = []
        self._contact_left: bool = False
        self._contact_right: bool = False
        
        # Kinematic control point at the commanded target (no shape, never drawn)
        self.control = pymunk.Body(body_type = pymunk.Body.KINEMATIC)
        self.control.position = Vec2d(*position)

        # Dynamic base (no rotation) with a sensor dot marker
        self.base = pymunk.Body(cfg.gripper_mass, float("inf"))
        self.base.position = Vec2d(*position)
        self.base.velocity_func = _no_gravity
        dot = pymunk.Circle(self.base, 7)
        dot.sensor = True
        dot.color = pygame.Color("DimGray")
    
        # Drive: pulls base toward control point, capped in speed and force
        self.drive = pymunk.PivotJoint(self.control, self.base, (0, 0), (0, 0))
        self.drive.max_bias = cfg.max_base_speed
        self.drive.max_force = cfg.max_drive_force
        self.drive.error_bias = self._error_bias(cfg.base_correction)
        space.add(self.control, self.base, dot, self.drive)

        # Dynamic fingers on rails
        self.left, self.left_shape, self.left_motor = self._make_finger("left")
        self.right, self.right_shape, self.right_motor = self._make_finger("right")

    def _error_bias(self, frac: float) -> float:
        """pymunk error bias that corrects 'frac' of a joint's error per substep."""
        return (1.0 - frac) ** self.cfg.sim_hz

    def _finger_anchor(self, sign: float, slide: float) -> Vec2d:
        """Finger centre in the base frame for a given slide (inner-face offset from base)."""
        cfg = self.cfg
        return Vec2d(sign * (slide + cfg.finger_width/2), cfg.finger_length/2) # base at top

    def _make_finger(self, side: str):
        cfg = self.cfg
        sign = -1.0 if side=="left" else 1.0
        body = pymunk.Body(cfg.finger_mass, float("inf"))
        body.position = self.base.position + self._finger_anchor(sign, cfg.finger_offset_open)
        body.velocity_func = _no_gravity
        shape = pymunk.Poly.create_box(body, (cfg.finger_width, cfg.finger_length))
        shape.friction = cfg.finger_friction
        shape.elasticity = 0.0
        shape.filter = pymunk.ShapeFilter(group=1)  # fingers never collide with each other
        shape.color = (pygame.Color("SteelBlue") if side=="left" else pygame.Color("CornflowerBlue"))
        # Rail: finger slides only along open/close axis, b/w open and close stops
        rail = pymunk.GrooveJoint(self.base, body,
                                self._finger_anchor(sign, cfg.finger_offset_closed),
                                self._finger_anchor(sign, cfg.finger_offset_open), (0,0))

        # Jaw motor: pulls finger toward the commanded stop, spped and force capped
        motor = pymunk.PivotJoint(self.base, body, self._finger_anchor(sign, cfg.finger_offset_open), (0,0))
        motor.max_bias = cfg.jaw_speed
        motor.max_force = cfg.max_grip_force
        motor.error_bias = 0.0  # full correction: closes at jaw speed right up to stop
        self.space.add(body, shape, rail, motor)
        return body, shape, motor
   

    # ----------------------  state ---------------------
    def set_grip(self, value: float):
        self.grip_value = float(value)

    # control (2) base pos/vel (4) fingers pos/vel (8) grip(1) grasped(1) grasp joint(5)
    # grasped slot: 0 = nothing held, 1 + i = object i held
    STATE_DIM = 21

    def get_state(self) -> np.ndarray:
        s = [*self.control.position, *self.base.position, *self.base.velocity,
                *self.left.position, *self.left.velocity,
                *self.right.position, *self.right.velocity,
                self.grip_value, float(self.grasped_idx + 1 if self.grasped else 0)]

        if self.grasped:
            pivot, gear = self._grasp_joints
            s += [*pivot.anchor_a, *pivot.anchor_b, gear.phase]
        else:
            s += [0.0] * 5
        return np.array(s, dtype=np.float64)

    def set_state(self, s, bodies: list[pymunk.Body]):
        if self.grasped:
            self._detach()
        self.control.position = Vec2d(*s[0:2])
        self.base.position, self.base.velocity = Vec2d(*s[2:4]), Vec2d(*s[4:6])
        self.left.position, self.left.velocity = Vec2d(*s[6:8]), Vec2d(*s[8:10])
        self.right.position, self.right.velocity = Vec2d(*s[10:12]), Vec2d(*s[12:14])
        self.grip_value = float(s[14])
        if s[15] > 0.5:
            idx = int(round(s[15])) - 1
            self._attach(bodies[idx], anchors=(tuple(s[16:18]), tuple(s[18:20])), phase=float(s[20]))
            self.grasped_idx = idx
        self.drive_fingers()
        for body in (self.base, self.left, self.right):
            self.space.reindex_shapes_for_body(body)

    
    @property
    def grip_closed(self) -> bool:
        return self.grip_value > self.cfg.grip_close_threshold

   

    # ------------ per step/substep updates ------------
    def drive_fingers(self):
        cfg = self.cfg
        slide = cfg.finger_offset_closed if self.grip_closed else cfg.finger_offset_open
        # closed: squeeze with the physics-derived grip force; open: hold the fingers firmly with max (available motor) force
        force = cfg.max_grip_force if self.grip_closed else cfg.max_drive_force
        for motor, sign in ((self.left_motor, -1.0), (self.right_motor, 1.0)):
            motor.anchor_a = self._finger_anchor(sign, slide)
            motor.max_force = force
          

    def _is_squeezing(self, finger: pymunk.Body, block_shape: pymunk.Shape, inward: Vec2d) -> bool:
        """Finger presses the block side-on and has stalled short of its closed stop."""
        cfg = self.cfg
        slide = abs(finger.position.x - self.base.position.x) - cfg.finger_width/2
        if slide < cfg.finger_offset_closed + 0.5:
            return False  # resting on its closed stop, not on the block
        if abs(finger.velocity.x - self.base.velocity.x) > 5.0:
            return False     # still sliding
        pushing = False

        def check(arb):
            nonlocal pushing
            if block_shape not in arb.shapes:
                return
            n = arb.contact_point_set.normal  # points shapes[0] -> shapes[1]
            if arb.shapes[0] is block_shape:
                n = -n                        # now finger -> block
            pushing |= n.dot(inward) > 0.85   # within ~30° of the closing direction
        finger.each_arbiter(check)
        return pushing

    def _attach(self, block: pymunk.Body, anchors=None, phase=None):
        cfg = self.cfg
        if anchors is None:
            pivot = pymunk.PivotJoint(self.base, block, block.position)
            phase = block.angle - self.base.angle
        else:
            pivot = pymunk.PivotJoint(self.base, block, *anchors)
        pivot.max_force = cfg.max_grasp_force
        gear = pymunk.GearJoint(self.base, block, phase, 1.0)
        half_width = max(abs(v.x) for sh in block.shapes for v in sh.get_vertices())
        gear.max_force = cfg.max_grasp_force * half_width 
        self._grasp_joints = [pivot, gear]
        self.space.add(pivot, gear)
        self.grasped = True

    def _detach(self):
        self.space.remove(*self._grasp_joints)
        self._grasp_joints = []
        self.grasped = False
        self.grasped_idx = -1

    def _slipped(self) -> bool:
        pivot = self._grasp_joints[0]
        drift = self.base.local_to_world(pivot.anchor_a) - pivot.b.local_to_world(pivot.anchor_b)
        return drift.length > self.cfg.grasp_slip_dist

    def update_grasp(self, shapes: list[pymunk.Shape]):
        """Grasp state machine. Call each substep BEFORE space.step."""
        if self.grasped:
            if not self.grip_closed or self._slipped():
                self._detach()
            return
        if not self.grip_closed:
            return 
        for i, shape in enumerate(shapes):
            self._contact_left = self._is_squeezing(self.left, shape, Vec2d(1,0))
            self._contact_right = self._is_squeezing(self.right, shape, Vec2d(-1,0))
            if self._contact_left and self._contact_right:
                self._attach(shape.body)
                self.grasped_idx = i
                return 


    def drive_base(self, target):
        cfg = self.cfg
        ws = cfg.window_size
        wt = cfg.wall_thickness
        # Base at TOP of fingers → finger bottom = base.y + finger_length.
        # Fingers extend base.x ± (finger_offset_open + finger_width/2) at full open.
        reach = cfg.finger_offset_open + cfg.finger_width / 2
        x_min, x_max = wt + reach, ws - wt - reach
        y_min, y_max = wt, ws - wt - cfg.finger_length
    
        self.control.position = Vec2d(float(np.clip(target[0], x_min, x_max)),
                                    float(np.clip(target[1], y_min, y_max)))
        

    def set_pose(self, position):
        cfg = self.cfg
        if self.grasped:
            self._detach()
        self.grip_value = -1.0
        self.control.position = Vec2d(*position)
        self.base.position = Vec2d(*position)
        self.base.velocity = Vec2d(0,0)
        for finger, sign in ((self.left, -1.0), (self.right, 1.0)):
            finger.position = self.base.position + self._finger_anchor(sign, cfg.finger_offset_open)
            finger.velocity = Vec2d(0, 0)
        self.drive_fingers()
        self._contact_left = False
        self._contact_right = False
