"""
Tunable parameters for the 2D lift env.
"""

from __future__ import annotations
from dataclasses import dataclass

from robomimic2d.core.config import BaseConfig

@dataclass
class Lift2DConfig(BaseConfig):
    # task success: reward = 1 when block is lifted ≥ lift_threshold above floor rest
    # Matches robomimic Lift (0.04 m); our units are ~cm, so 4.0.
    lift_threshold: float = 4.0
