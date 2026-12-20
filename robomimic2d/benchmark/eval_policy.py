"""Evaluate robomimic checkpoints with held-out seeds.

Usage:
    robomimic2d-eval --run runs/lift2d/lift2d_diffusion_policy_image/<timestamp>
    robomimic2d-eval --run runs/lift2d --summary        # every *_seed* run under runs/lift2d

Results go to eval.json, logs.json.txt, videos/ and the run's wandb run (see scripts/sync_wandb.py); --render writes nothing.
"""
import glob
import json
import os
from collections import deque

import click
import imageio
import numpy as np
import torch
import wandb
import gymnasium as gym

import robomimic.utils.file_utils as FileUtils
import robomimic2d  # noqa: F401  (registers the envs)
from robomimic2d.core.robomimic_io import to_robomimic_obs, to_env_action, make_env_from_meta

from robomimic2d.benchmark.sync_wandb import epoch_of, init_wandb, log_test_summary, test_metrics, test_prefix, write_json_log

EVAL_SEED_OFFSET = 100_000   # demos use seeds 0..N-1; never evaluate on those layouts


def frame_of(obs):
    return np.round(np.moveaxis(obs["image"], 0, -1) * 255).astype(np.uint8)  # HWC uint8


def make_obs(obs, info, keys, px_per_m):
    """robomimic raw obs dict (same keys/format as the converted hdf5), limited to the policy's keys."""
    full = to_robomimic_obs(obs, info, px_per_m)
    return {k: full[k] for k in keys}


def rollout(policy, env, seed, frame_stack, obs_keys, render, video_path=None):
    torch.manual_seed(seed)   # GMM / diffusion sampling is stochastic; fix it per episode
    np.random.seed(seed)
    obs, info = env.reset(seed=seed)
    policy.start_episode()
    history = deque([make_obs(obs, info, obs_keys, env.unwrapped.cfg.px_per_m)] * frame_stack, maxlen=frame_stack)
    frames = [frame_of(obs)]
    while True:
        ob = history[0] if frame_stack == 1 else {k: np.stack([h[k] for h in history]) for k in history[0]}
        act = policy(ob=ob)
        px_per_m = env.unwrapped.cfg.px_per_m    
        env_action = to_env_action(act, info["pos_agent"], px_per_m)
        obs, reward, terminated, truncated, info = env.step(env_action)
        if render:
            env.unwrapped.render_frame("human")
        if video_path:
            frames.append(frame_of(obs))
        history.append(make_obs(obs, info, obs_keys, env.unwrapped.cfg.px_per_m))
        if terminated or truncated:
            if video_path:
                imageio.mimwrite(video_path, frames, fps=env.metadata["render_fps"])
            return bool(terminated), env.unwrapped._steps


def load_policy(ckpt, device, ddim_steps=None):
    """Load a checkpoint; for Diffusion Policy, optionally swap the DDPM sampler for DDIM with fewer steps."""
    ckpt_dict = FileUtils.maybe_dict_from_checkpoint(ckpt_path=ckpt)
    if ddim_steps:
        cfg = json.loads(ckpt_dict["config"])
        assert cfg["algo_name"] == "diffusion_policy", "--ddim-steps only applies to Diffusion Policy checkpoints"
        cfg["algo"]["ddpm"]["enabled"] = False
        cfg["algo"]["ddim"].update(enabled=True, num_train_timesteps=cfg["algo"]["ddpm"]["num_train_timesteps"],
                                   num_inference_timesteps=ddim_steps)
        ckpt_dict["config"] = json.dumps(cfg)
    return FileUtils.policy_from_checkpoint(ckpt_dict=ckpt_dict, device=device, verbose=False)


def eval_checkpoint(ckpt, n_episodes, render, device, ddim_steps=None, video_dir=None, n_videos=0):
    """Success rate over the eval seeds; the first n_videos episodes are saved as mp4 in video_dir."""
    policy, ckpt_dict = load_policy(ckpt, device, ddim_steps)
    frame_stack = json.loads(ckpt_dict["config"])["train"]["frame_stack"]
    obs_keys = ckpt_dict["shape_metadata"]["all_obs_keys"]
    seeds = [EVAL_SEED_OFFSET + i for i in range(n_episodes)]
    name = os.path.splitext(os.path.basename(ckpt))[0]
    videos = {s: os.path.join(video_dir, f"{name}_seed{s}.mp4") for s in seeds[:n_videos]} if video_dir else {}
    env_meta = ckpt_dict["env_metadata"]    # env_args of the training hdf5
    env = make_env_from_meta(env_meta, exclude=("success_hold_steps",))   # success criterion: current config
    try:
        results = [rollout(policy, env, s, frame_stack, obs_keys, render, videos.get(s)) for s in seeds]
    finally:
        env.close()
    successes = [s for s, _ in results]
    return {"success_rate": float(np.mean(successes)),
            "mean_steps": float(np.mean([t for _, t in results]))}, videos


def eval_run(run_dir, n_episodes, render, device, ddim_steps=None, log_wandb=True, n_videos=4):
    """Evaluate every checkpoint in run_dir. With render, rollouts are only shown and printed: nothing is written or logged."""
    ckpts = sorted(glob.glob(os.path.join(run_dir, "models", "*.pth")), key=epoch_of)
    if not ckpts:
        ckpts = [os.path.join(run_dir, "last.pth")]
    prefix = test_prefix(ddim_steps)
    video_dir = None if render else os.path.join(run_dir, "videos", prefix)
    if video_dir:
        os.makedirs(video_dir, exist_ok=True)
    run = init_wandb(run_dir) if log_wandb and not render else None
    per_ckpt = {}
    for ckpt in ckpts:
        r, videos = eval_checkpoint(ckpt, n_episodes, render, device, ddim_steps, video_dir, n_videos)
        per_ckpt[os.path.basename(ckpt)] = r
        print(f"  {os.path.basename(ckpt):28s} success={r['success_rate']:.2f}  steps={r['mean_steps']:.0f}")
        if run:
            run.log({"epoch": epoch_of(ckpt), **test_metrics(prefix, r),
                     **{f"{prefix}/sim_video_{s}": wandb.Video(p) for s, p in videos.items()}})
    rates = [r["success_rate"] for r in per_ckpt.values()]
    summary = {"run": run_dir, "n_episodes": n_episodes, "ddim_steps": ddim_steps, "max": max(rates), "last": rates[-1], "per_ckpt": per_ckpt}
    if render:
        return summary
    with open(os.path.join(run_dir, f"eval_ddim{ddim_steps}.json" if ddim_steps else "eval.json"), "w") as f:
        json.dump(summary, f, indent=2)
    write_json_log(run_dir)
    if run:
        log_test_summary(run, prefix, summary)
        run.finish()
    return summary


@click.command()
@click.option("--run", "run_path", required=True, help="a run dir (contains models/), or a parent dir with --summary")
@click.option("--episodes", "n_episodes", default=300, type=int, show_default=True)
@click.option("--summary", is_flag=True, help="evaluate every run under --run and print a table")
@click.option("--render", is_flag=True, help="show rollouts in a window; nothing is written or logged")
@click.option("--ddim-steps", default=None, type=int, help="Diffusion Policy only: sample with DDIM using this many steps")
@click.option("--videos", "n_videos", default=4, type=int, show_default=True, help="episodes per checkpoint saved as mp4")
@click.option("--no-wandb", is_flag=True, help="don't log to wandb (eval.json, logs.json.txt and videos are still written)")
def main(run_path, n_episodes, summary, render, ddim_steps, n_videos, no_wandb):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not summary:
        eval_run(run_path, n_episodes, render, device, ddim_steps, not no_wandb, n_videos)
        return
    rows = []
    for run_dir in sorted(glob.glob(os.path.join(run_path, "*_seed*", "*"))):   # skip pre-seed runs
        if not os.path.isdir(os.path.join(run_dir, "models")):
            continue
        print(run_dir)
        s = eval_run(run_dir, n_episodes, render, device, ddim_steps, not no_wandb, n_videos)
        rows.append((os.path.basename(os.path.dirname(run_dir)), s["max"], s["last"]))
    print(f"\n{'experiment':40s} {'max':>6s} {'last':>6s}")
    for name, best, last in rows:
        print(f"{name:40s} {best:6.2f} {last:6.2f}")


if __name__ == "__main__":
    main()
