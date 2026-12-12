"""Interactive teleop demo (optionally recording to a zarr replay buffer)."""
from __future__ import annotations
import click
import numpy as np
import pygame

from envs2d.replay_buffer import ReplayBuffer
from .env import Lift2DEnv
from .teleop import TeleopController
import dataclasses
import json


def _print_help():
    print("=" * 58)
    print("  2D Lift Env — Teleop Demo")
    print("  Left-click drag   : move gripper toward cursor")
    print("  Right click       : toggle gripper open / closed")
    print("  ↑ ↓ ← → (additive): also move gripper")
    print("  SPACE (toggle)    : also open / close gripper")
    print("  S / Enter         : save episode, start next")
    print("  R                 : reset env")
    print("  Q / Escape        : quit")
    print("=" * 58)


@click.command()
@click.option("-o", "--output", default=None, required=False,
              help="Path to zarr replay buffer. Omit to run without recording.")
@click.option("--render-size", default=96, type=int, show_default=True)
@click.option("--window", default=512, type=int, show_default=True)
def main(output, render_size, window):
    env = Lift2DEnv(render_size=render_size, window_size=window, render_action=True)
    clock = pygame.time.Clock()
    # plan_idx = 0  # not needed anymore
    _print_help()

    try:
        while True:                       # one iteration == one episode
            if output is not None:
                replay_buffer = ReplayBuffer.create_from_path(output, mode='a')
                cfg_json = json.dumps(dataclasses.asdict(env.cfg))
                saved = replay_buffer.root["meta"].attrs.get("env_config")
                if saved is not None and saved != cfg_json:
                    raise click.ClickException(f"{output} was recorded with a different Lift2DConfig")
                replay_buffer.root["meta"].attrs["env_config"] = cfg_json
                seed = replay_buffer.n_episodes
                print(f"Episode count: {seed}")
            else:
                replay_buffer, seed = None, None
            obs, info = env.reset(seed=seed)                   # rebuilds the scene, same window
            img = env.render_frame("human")

            controller = TeleopController(env.cfg, env.gripper.base.position)
            episode, retry, done = [], False, False
            caption = f"Lift2D  episode:{seed}" if replay_buffer is not None else "Lift2D"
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
                    state_vec = np.concatenate([info["pos_agent"], info["block_pose"]])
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

                # grasped_str = "GRASPED ●" if info["grasped"] else "         "
                g = env.gripper

                print(f"\r reward={reward:.0f} "
                      f"grip_val={g.grip_value:+.2f} gap={info['gripper_gap']:5.1f}",
                      end="", flush=True)

                clock.tick(env.cfg.control_hz)

            print()
            if not retry and replay_buffer is not None and len(episode) > 0:
                data_dict = {k: np.stack([x[k] for x in episode]) for k in episode[0]}
                replay_buffer.add_episode(data_dict, compressors="disk")
                # plan_idx += 1
                print(f"Saved episode {seed}  ({len(episode)} steps)")
            elif retry:
                print("Retrying episode...")
    finally:
        env.close()