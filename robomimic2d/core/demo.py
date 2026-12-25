"""Interactive teleop demo (optionally recording to a zarr replay buffer)."""
from __future__ import annotations
import click
import numpy as np
import gymnasium as gym
import pygame

import robomimic2d   # noqa: F401  (registers the envs)
from robomimic2d.replay_buffer import ReplayBuffer
from .teleop import TeleopController
import dataclasses
import json


def _print_help(env_id):
    print("=" * 58)
    print(f" {env_id} — Teleop Demo")
    print("  Left-click drag   : move gripper toward cursor")
    print("  Right click       : toggle gripper open / closed")
    print("  ↑ ↓ ← → (additive): also move gripper")
    print("  SPACE (toggle)    : also open / close gripper")
    print("  S / Enter         : save episode, start next")
    print("  R                 : reset env")
    print("  Q / Escape        : quit")
    print("=" * 58)



def main(env_id="Lift2D"):
    """Entry point for `python -m robomimic2d.<task>`; CLI options as in _cli."""
    _cli(default_map={"env_id": env_id})
    
    
@click.command()
@click.option("--env-id", default="Lift2D", show_default=True, help="registered Gymnasium id")
@click.option("-o", "--output", default=None, required=False, help="Path to zarr replay buffer. Omit to run without recording.")
@click.option("--render-size", default=96, type=int, show_default=True)
@click.option("--window", default=512, type=int, show_default=True)
@click.option("--config", "config_path", default=None,
              help="JSON of config overrides (e.g. a generated config); its values take precedence over --render-size / --window")
def _cli(env_id, output, render_size, window, config_path):
    kwargs = dict(render_size=render_size, window_size=window, render_action=True)
    if config_path is not None:
        with open(config_path) as f:
            kwargs.update(json.load(f))
    env = gym.make(env_id, **kwargs).unwrapped
    clock = pygame.time.Clock()
    _print_help(env_id)

    try:
        while True:                       # one iteration == one episode
            if output is not None:
                replay_buffer = ReplayBuffer.create_from_path(output, mode='a')
                attrs = replay_buffer.root["meta"].attrs
                cfg = dataclasses.asdict(env.cfg)
                saved_cfg = attrs.get("env_config")
                saved_id = attrs.get("env_name", "Lift2D" if saved_cfg else None)  # pre-env_name buffers are Lift2D
                if saved_id is not None and saved_id != env_id:
                    raise click.ClickException(f"{output} was recorded with {saved_id}, not {env_id}")
                if saved_cfg is not None and json.loads(saved_cfg) != cfg:    # dict compare: field order may differ
                    raise click.ClickException(f"{output} was recorded with a different {type(env.cfg).__name__}")
                attrs["env_name"] = env_id
                attrs["env_config"] = json.dumps(cfg)   
                seed = replay_buffer.n_episodes
                print(f"Episode count: {seed}")
            else:
                replay_buffer, seed = None, None
            obs, info = env.reset(seed=seed)                   # rebuilds the scene, same window
            img = env.render_frame("human")

            controller = TeleopController(env.cfg, env.gripper.base.position)
            episode, retry, done = [], False, False
            caption = f"{env_id}  episode:{seed}" if replay_buffer is not None else env_id
            pygame.display.set_caption(caption)

            while not done:
                cmd, act = controller.poll()
                if cmd == "quit":
                    return                 # finally: env.close()
                if cmd == "retry":
                    retry = True
                    break                  # falls through to reset, no window teardown
                if cmd == "save":
                    break

                # Save into buffer before next step
                if replay_buffer is not None:
                    state_vec = np.concatenate([info["pos_agent"], info["object_poses"].ravel(), info["task_state"]])
                    episode.append({"img": img,
                                    "state": np.float32(state_vec),
                                    "gripper": np.float32([info["gripper_gap"]]),
                                    "action": np.float32(act),
                                    "states": env.get_state()})   # float64, full sim state

                obs, reward, terminated, truncated, info = env.step(act)
                done = terminated or truncated
                # if truncated and not terminated:
                #     retry = True  # timed out without success -> discard
                img = env.render_frame("human")
                g = env.gripper

                print(f"\r reward={reward:.0f} "
                      f"grip_val={g.grip_value:+.2f} gap={info['gripper_gap']:5.1f}",
                      end="", flush=True)

                clock.tick(env.cfg.control_hz)

            print()
            if not retry and replay_buffer is not None and len(episode) > 0:
                data_dict = {k: np.stack([x[k] for x in episode]) for k in episode[0]}
                replay_buffer.add_episode(data_dict, compressors="disk")
                print(f"Saved episode {seed}  ({len(episode)} steps)")
            elif retry:
                print("Retrying episode...")
    finally:
        env.close()


if __name__ == "__main__":
    _cli()