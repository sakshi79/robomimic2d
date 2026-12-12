"""Convert a Lift2D zarr replay buffer into a robomimic-format hdf5 dataset.

Usage:
    python -m scripts.zarr_to_robomimic -i data/lift2.zarr -o data/lift2d.hdf5
    python -m robomimic.scripts.split_train_val --dataset data/lift2d.hdf5 --ratio 0.1
"""
import json
import click
import h5py
import numpy as np
import dataclasses

from envs2d.replay_buffer import ReplayBuffer
from envs2d.lift2d.env import Lift2DEnv
from envs2d.lift2d.config import Lift2DConfig
from envs2d.lift2d.robomimic_io import to_robomimic_obs, to_policy_action


# Replay tolerance per state value (layout: Gripper.get_state, then the block). Pymunk can't restore its
# contact cache, so while the block is squeezed a replayed step differs from the recording by up to
# ~0.01 px, ~0.04 px/s and ~5e-4 rad; a 3-5% physics change shows up as 0.1+ px.
REPLAY_TOL = np.full(27, 0.1)                      # positions and grasp anchors (px)
REPLAY_TOL[[4, 5, 8, 9, 12, 13, 24, 25]] = 1.0     # velocities (px/s)
REPLAY_TOL[[20, 23]] = 0.01                        # gear phase, block angle (rad)
REPLAY_TOL[26] = 0.1                               # block angular velocity (rad/s)
REPLAY_TOL[[14, 15]] = 0.0                         # grip command, grasped flag: must match exactly

@click.command()
@click.option("-i", "--input", "zarr_path", required=True)
@click.option("-o", "--output", "hdf5_path", required=True)
def main(zarr_path, hdf5_path):
    buf = ReplayBuffer.create_from_path(zarr_path, mode="r")
    cfg = Lift2DConfig(**json.loads(buf.root["meta"].attrs["env_config"]))   # the recording's physics
    env, p = Lift2DEnv(cfg), cfg.px_per_m

    with h5py.File(hdf5_path, "w") as f:
        data = f.create_group("data")
        total = 0
        for i in range(buf.n_episodes):
            ep = buf.get_episode(i)
            states, env_actions = ep["states"][:], ep["action"][:].astype(np.float32)
            T = len(states)
            obs_seq, lifted_seq, actions = [], [], []
            for t in range(T):
                o, info = env.reset_to(states[t])
                obs_seq.append(to_robomimic_obs(o, info, p))
                lifted_seq.append(env.is_lifted())
                actions.append(to_policy_action(env_actions[t], info["pos_agent"], p))
                o_next, _, _, _, info_next = env.step(env_actions[t])
                if t < T-1:
                    err = np.abs(env.get_state() - states[t + 1])
                    bad = np.flatnonzero(err > REPLAY_TOL)
                    if bad.size:
                        k = bad[0]
                        raise RuntimeError(f"demo {i} step {t}: replay diverged from the recording at "
                                           f"state[{k}] by {err[k]:.2e} (tolerance {REPLAY_TOL[k]:g})")
            
            final_obs = to_robomimic_obs(o_next, info_next, p)   # real next obs for the last step
            obs, next_obs = stack(obs_seq), stack(obs_seq[1:] + [final_obs])

            rewards = np.float32(lifted_seq[1:] + [env.is_lifted()])   # lifted after each action
            dones = np.zeros(T, dtype=np.int64)
            dones[-1] = 1

            g = data.create_group(f"demo_{i}")
            g.attrs["num_samples"] = T
            g.create_dataset("actions", data=np.stack(actions))
            g.create_dataset("rewards", data=rewards)
            g.create_dataset("dones", data=dones)
            g.create_dataset("states", data=states)
            for name, group in (("obs", obs), ("next_obs", next_obs)):
                for k, v in group.items():
                    g.create_dataset(f"{name}/{k}", data=v,
                                     compression="gzip" if k == "image" else None)
            total += T

        data.attrs["total"] = total
        data.attrs["env_args"] = json.dumps({
            "env_name": "Lift2D-v0",
            "type": 2,  # robomimic EnvType.GYM_TYPE; only read if rollouts are enabled (we disable them)
            "env_kwargs": dataclasses.asdict(cfg),
        })
    env.close()
    print(f"Wrote {buf.n_episodes} demos ({total} steps) to {hdf5_path}")


def stack(seq):
    """List of per-step obs dicts -> dict of (T, ...) arrays."""
    return {k: np.stack([d[k] for d in seq]) for k in seq[0]}


if __name__ == "__main__":
    main()
