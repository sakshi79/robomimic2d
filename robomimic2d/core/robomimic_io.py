"""Conversions between env units (pixels, absolute targets) and robomimic's (meters, Cartesian deltas)."""
import numpy as np


def to_robomimic_obs(obs, info, px_per_m):
    poses = np.asarray(info["object_poses"], dtype=np.float32).reshape(-1,3)
    obj = np.concatenate([poses[:, :2] / px_per_m, poses[:, 2:]], axis=1)   # (n, 3): x, y [m], angle [rad]
    out = {
        "agent_pos":   info["pos_agent"].astype(np.float32) / px_per_m,
        "object":      obj.ravel(),       # robomimic-standard key, all objects
        "block_pose":  obj[0, :2],
        "block_angle": obj[0, 2:3],
        "gripper":     np.float32([info["gripper_gap"]]) / px_per_m,
        "image":       np.round(np.moveaxis(obs["image"], 0, -1) * 255).astype(np.uint8),
    }
    task = np.asarray(info.get("task_state", ()), dtype=np.float32)
    if task.size:              # per-episode task geometry, e.g. slot position
        out["task"] = task / px_per_m
    return out


def to_policy_action(env_action, agent_px, px_per_m):
    """Absolute pixel target + grip in [-1, 1] -> displacement in meters + binary grip."""
    delta = (np.asarray(env_action[:2], dtype=np.float32) - agent_px) / px_per_m
    return np.array([*delta, float(env_action[2] > 0)], dtype=np.float32)


def to_env_action(policy_action, agent_px, px_per_m):
    """Displacement in meters + binary grip -> absolute pixel target + grip in {-1, 1}."""
    target = np.asarray(agent_px, dtype=np.float32) + policy_action[:2] * px_per_m
    return np.array([*target, 1.0 if policy_action[2] > 0.5 else -1.0], dtype=np.float32)

def make_env_from_meta(env_meta, exclude=()):
    """Gymnasium env for robomimic env metadata (a dataset's env_args or a checkpoint's env_metadata): the recorded
    task and config. Keys robomimic adds to env_kwargs that aren't config fields (it adds env_name when it creates
    an env) are ignored, and so are the fields in `exclude`, which then take the current config's defaults."""
    import dataclasses
    import gymnasium as gym
    from gymnasium.envs.registration import load_env_creator
    env_cls = load_env_creator(gym.spec(env_meta["env_name"]).entry_point)
    fields = {f.name for f in dataclasses.fields(env_cls.config_cls)}
    kwargs = {k: v for k, v in env_meta["env_kwargs"].items() if k in fields and k not in exclude}
    return gym.make(env_meta["env_name"], **kwargs)
