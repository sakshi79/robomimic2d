"""Convert a zarr replay buffer (any robomimic2d task) into a robomimic-format hdf5 dataset.

Usage:
    robomimic2d-convert -i data/lift2.zarr -o data/lift2d.hdf5
    python -m robomimic.scripts.split_train_val --dataset data/lift2d.hdf5 --ratio 0.1
"""
import json
import click
import h5py
import numpy as np
import dataclasses
import gymnasium as gym

import robomimic2d  # noqa: F401  (registers the envs)
from robomimic2d.replay_buffer import ReplayBuffer
from robomimic2d.core.gripper import Gripper
from robomimic2d.envs.env_base import OBJ_STATE_DIM
from robomimic2d.core.robomimic_io import to_robomimic_obs, to_policy_action
from robomimic2d.benchmark.robomimic_plugin import ENVS2D_TYPE


def replay_tol(state_dim, task_state_dim=0):
    """Replay tolerance per state value (layout: Gripper.get_state, 6 values per object, task state).
    Pymunk can't restore its contact cache, so while a block is squeezed a replayed step differs from
    the recording by up to ~0.01 px, ~0.04 px/s and ~5e-4 rad; a 3-5% physics change shows up as 0.1+ px."""
    k = Gripper.STATE_DIM
    n_objects = (state_dim - k - task_state_dim) // OBJ_STATE_DIM
    tol = np.full(state_dim, 0.1)             # positions and grasp anchors (px)
    tol[[4, 5, 8, 9, 12, 13]] = 1.0           # gripper velocities (px/s)
    tol[20] = 0.01                            # gear phase (rad)
    tol[[14, 15]] = 0.0                       # grip command, grasped slot: must match exactly
    for i in range(n_objects):
        o = k + OBJ_STATE_DIM * i
        tol[[o+3, o+4]] = 1.0                 # object velocity (px/s)
        tol[o+2] = 0.01                       # object angle (rad)
        tol[o+5] = 0.1                        # object angular velocity (rad/s)
    tol[state_dim - task_state_dim:] = 0.0    # static task geometry: must match exactly
    return tol


@click.command()
@click.option("-i", "--input", "zarr_path", required=True)
@click.option("-o", "--output", "hdf5_path", required=True)
def main(zarr_path, hdf5_path):
    min_steps = 80
    buf = ReplayBuffer.create_from_path(zarr_path, mode="r")
    attrs = buf.root["meta"].attrs
    env_name = attrs.get("env_name", "Lift2D")   # buffers recorded before env_name was saved are Lift2D
    cfg_kwargs = json.loads(attrs["env_config"])    # the recording's physics
    env = gym.make(env_name, **cfg_kwargs).unwrapped  # unwrapped: reset_to() then step(), no wrappers
    cfg, p = env.cfg, env.cfg.px_per_m

    with h5py.File(hdf5_path, "w") as f:
        data = f.create_group("data")
        total, kept, skipped = 0, 0, []
        for i in range(buf.n_episodes):
            ep = buf.get_episode(i)
            states, env_actions = ep["states"][:], ep["action"][:].astype(np.float32)
            T = len(states)
            if T < min_steps:
                skipped.append((i, T))
                continue
            tol = replay_tol(states.shape[1], env.TASK_STATE_DIM)
            obs_seq, success_seq, actions = [], [], []
            for t in range(T):
                o, info = env.reset_to(states[t])
                obs_seq.append(to_robomimic_obs(o, info, p))
                success_seq.append(env.is_success())
                actions.append(to_policy_action(env_actions[t], info["pos_agent"], p))
                o_next, _, _, _, info_next = env.step(env_actions[t])
                if t < T-1:
                    err = np.abs(env.get_state() - states[t + 1])
                    bad = np.flatnonzero(err > tol)
                    if bad.size:
                        k = bad[0]
                        raise RuntimeError(f"demo {i} step {t}: replay diverged from the recording at "
                                           f"state[{k}] by {err[k]:.2e} (tolerance {tol[k]:g})")
            
            final_obs = to_robomimic_obs(o_next, info_next, p)   # real next obs for the last step
            obs, next_obs = stack(obs_seq), stack(obs_seq[1:] + [final_obs])

            rewards = np.float32(success_seq[1:] + [env.is_success()])   # success after each action
            dones = np.zeros(T, dtype=np.int64)
            dones[-1] = 1

            g = data.create_group(f"demo_{kept}")
            g.attrs["num_samples"] = T
            g.attrs["source_episode"] = i                       # episode index in the zarr
            g.create_dataset("actions", data=np.stack(actions))
            g.create_dataset("rewards", data=rewards)
            g.create_dataset("dones", data=dones)
            g.create_dataset("states", data=states)
            for name, group in (("obs", obs), ("next_obs", next_obs)):
                for k, v in group.items():
                    g.create_dataset(f"{name}/{k}", data=v,
                                     compression="gzip" if k == "image" else None)
            total += T
            kept += 1

        data.attrs["total"] = total
        data.attrs["env_args"] = json.dumps({
            "env_name": env_name,
            "type": ENVS2D_TYPE,  # robomimic env type for RoboMimic2D, see benchmark/robomimic_plugin.py
            "env_kwargs": dataclasses.asdict(cfg),
        })
    env.close()
    for i, T in skipped:
        print(f"Skipped episode {i}: {T} steps < min-steps {min_steps}")
    print(f"Wrote {kept} demos ({total} steps) to {hdf5_path}")


def stack(seq):
    """List of per-step obs dicts -> dict of (T, ...) arrays."""
    return {k: np.stack([d[k] for d in seq]) for k in seq[0]}


if __name__ == "__main__":
    main()
