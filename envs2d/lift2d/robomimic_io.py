"""Conversions between Lift2D's env units (pixels, absolute targets) and robomimic's (meters, Cartesian deltas)."""
import numpy as np


def to_robomimic_obs(obs, info, px_per_m):
    return {
        "agent_pos":   info["pos_agent"].astype(np.float32) / px_per_m,
        "block_pose":  info["block_pose"][:2].astype(np.float32) / px_per_m,
        "block_angle": info["block_pose"][2:3].astype(np.float32),
        "gripper":     np.float32([info["gripper_gap"]]) / px_per_m,
        "image":       np.round(np.moveaxis(obs["image"], 0, -1) * 255).astype(np.uint8),
    }


def to_policy_action(env_action, agent_px, px_per_m):
    """Absolute pixel target + grip in [-1, 1] -> displacement in meters + binary grip."""
    delta = (np.asarray(env_action[:2], dtype=np.float32) - agent_px) / px_per_m
    return np.array([*delta, float(env_action[2] > 0)], dtype=np.float32)


def to_env_action(policy_action, agent_px, px_per_m):
    """Displacement in meters + binary grip -> absolute pixel target + grip in {-1, 1}."""
    target = np.asarray(agent_px, dtype=np.float32) + policy_action[:2] * px_per_m
    return np.array([*target, 1.0 if policy_action[2] > 0.5 else -1.0], dtype=np.float32)