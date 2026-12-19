"""Export benchmark results and assets for the RoboMimic2D project site.

Writes one results file per task, data/results_<task>.json, with the task read from the dataset.

Usage:
    robomimic2d-export-site --dataset data/lift2d.hdf5 --site ../robomimic2d-site      # runs/lift2d
    robomimic2d-export-site --dataset data/stack2d.hdf5 --site ../robomimic2d-site     # runs/stack2d
    robomimic2d-export-site ... --rollouts      # also record policy rollout videos (needs GPU)
"""
import glob
import json
import os
import re
from collections import deque

import click
import h5py
import numpy as np
from PIL import Image

import robomimic2d  # noqa: F401  (registers the envs)
from robomimic2d.core.robomimic_io import to_env_action, make_env_from_meta
from robomimic2d.benchmark.eval_policy import make_obs
from robomimic2d.benchmark.make_configs import task_of

ALGO_NAMES = {
    "diffusion_policy": "Diffusion Policy (U-Net)",
    "bc_rnn": "BC-RNN (GMM)",
    "bc_transformer": "BC-Transformer (GMM)",
    "bc_gmm": "BC-GMM",
    "bc_vae": "BC-VAE",
    "bc": "BC (MLP)",
}


def epoch_of(name):
    m = re.search(r"epoch_(\d+)", name)
    return int(m.group(1)) if m else -1


def parse_experiment(name):
    """<task>_<algo>_<modality>_seed<N> (e.g. lift2d_bc_rnn_image_seed1) -> (algo, modality)"""
    body = re.sub(r"_seed\d+$", "", name.split("_", 1)[1])
    for modality in ("low_dim", "image"):
        if body.endswith("_" + modality):
            return body[: -len(modality) - 1], modality
    return body, "unknown"


def export_results(runs_root, max_epoch=None):
    runs = []
    for path in sorted(glob.glob(os.path.join(runs_root, "*_seed*", "*", "eval.json"))):   # skip pre-seed runs
        run_dir = os.path.dirname(path)
        experiment = os.path.basename(os.path.dirname(run_dir))
        algo, modality = parse_experiment(experiment)
        ev = json.load(open(path))
        cfg = json.load(open(os.path.join(run_dir, "config.json")))
        ckpts = sorted(ev["per_ckpt"].items(), key=lambda kv: epoch_of(kv[0]))
        if max_epoch is not None:
            ckpts = [kv for kv in ckpts if epoch_of(kv[0]) <= max_epoch]
        runs.append({
            "experiment": experiment,
            "algo": algo,
            "name": ALGO_NAMES.get(algo, algo),
            "modality": modality,
            "timestamp": os.path.basename(run_dir),
            "train_seed": cfg["train"]["seed"],
            "num_epochs": cfg["train"]["num_epochs"] if max_epoch is None else min(max_epoch, cfg["train"]["num_epochs"]),
            "steps_per_epoch": cfg["experiment"]["epoch_every_n_steps"],
            "n_episodes": ev["n_episodes"],
            "epochs": [epoch_of(k) for k, _ in ckpts],
            "success": [v["success_rate"] for _, v in ckpts],
            "mean_steps": [v["mean_steps"] for _, v in ckpts],
        })
    return runs


def obs_picks(task, grip):
    """Steps of the first demo to show in the observation strip. grip: (T,) bool, True while closed."""
    T = len(grip)
    close = int(np.argmax(grip)) if grip.any() else T // 2
    if task == "stack2d":       # start, first block grasped, first block released in the slot, final stack
        reopen = close + int(np.argmax(~grip[close:])) if (~grip[close:]).any() else (close + T) // 2
        return {"start": 0, "grasp": close, "place": reopen, "stacked": T - 1}
    return {"start": 0, "approach": close // 2, "grasp": close, "lift": T - 1}


def export_dataset(dataset, assets_dir, task):
    with h5py.File(dataset, "r") as f:
        demos = sorted(f["data"].keys(), key=lambda k: int(k.split("_")[1]))
        lengths = [int(f["data"][k].attrs["num_samples"]) for k in demos]
        masks = {k: len(v) for k, v in f["mask"].items()} if "mask" in f else {}

        # observation strip from the first demo
        g = f["data"][demos[0]]
        imgs, act = g["obs/image"][:], g["actions"][:]
        frames = []
        for label, t in obs_picks(task, act[:, 2] > 0.5).items():
            fname = f"obs_{task}_{label}.png"
            Image.fromarray(imgs[t]).save(os.path.join(assets_dir, fname))
            frames.append({"label": label, "step": t, "src": f"assets/{fname}"})

    return {
        "path": os.path.basename(dataset),
        "n_demos": len(demos),
        "n_steps": int(sum(lengths)),
        "mean_length": float(np.mean(lengths)),
        "min_length": int(min(lengths)),
        "max_length": int(max(lengths)),
        "splits": masks,
        "obs_frames": frames,
    }


def record_rollout(ckpt, seed, out_path, fps=10):
    """Roll out one checkpoint on one eval seed and save a full-resolution mp4."""
    import gymnasium as gym
    import imageio
    import torch
    import robomimic.utils.file_utils as FileUtils

    policy, cd = FileUtils.policy_from_checkpoint(ckpt_path=ckpt, device=torch.device("cuda"), verbose=False)
    frame_stack = json.loads(cd["config"])["train"]["frame_stack"]
    keys = cd["shape_metadata"]["all_obs_keys"]
    env_meta = cd["env_metadata"]                      # task and config of the training dataset
    env = make_env_from_meta(env_meta, exclude=("success_hold_steps",)).unwrapped   # success criterion: current config
    obs_size, px_per_m = env.cfg.render_size, env.cfg.px_per_m

    def full_frame():
        env.cfg.render_size = env.cfg.window_size      # render at window resolution for the video only
        img = env.render_frame("rgb_array")
        env.cfg.render_size = obs_size
        return img

    torch.manual_seed(seed)                            # GMM / diffusion sampling is stochastic; fix it per video
    np.random.seed(seed)
    obs, info = env.reset(seed=seed)
    policy.start_episode()
    hist = deque([make_obs(obs, info, keys, px_per_m)] * frame_stack, maxlen=frame_stack)
    frames = [full_frame()]
    while True:
        ob = hist[0] if frame_stack == 1 else {k: np.stack([h[k] for h in hist]) for k in hist[0]}
        obs, _, terminated, truncated, info = env.step(to_env_action(policy(ob=ob), info["pos_agent"], px_per_m))
        hist.append(make_obs(obs, info, keys, px_per_m))
        frames.append(full_frame())
        if terminated or truncated:
            break
    steps = env._steps
    env.close()
    imageio.mimwrite(out_path, frames, fps=fps, codec="libx264", quality=7, macro_block_size=16,
                     ffmpeg_params=["-pix_fmt", "yuv420p", "-movflags", "+faststart"])
    return {"success": bool(terminated), "steps": int(steps)}


@click.command()
@click.option("--dataset", required=True, help="the task's robomimic hdf5; sets the task")
@click.option("--runs", "runs_root", default=None, help="parent of the experiment dirs [default: runs/<task>]")
@click.option("--site", "site_dir", required=True, help="site repo root (writes data/ and assets/)")
@click.option("--rollouts", is_flag=True, help="record rollout videos for each image run's last checkpoint")
@click.option("--seed", "seeds", default=[100_000], type=int, multiple=True, show_default=True,
              help="eval seed(s) for rollout videos; repeat the flag for several")
@click.option("--rollout-train-seed", default=1, type=int, show_default=True, help="training seed whose runs get rollout videos")
@click.option("--max-epoch", default=None, type=int, help="only report checkpoints up to this epoch")
def main(runs_root, dataset, site_dir, rollouts, seeds, rollout_train_seed, max_epoch):
    env_name, task = task_of(dataset)
    with h5py.File(dataset, "r") as f:
        env_kwargs = json.loads(f["data"].attrs["env_args"])["env_kwargs"]
    runs_root = runs_root or os.path.join("runs", task)
    data_dir, assets_dir = os.path.join(site_dir, "data"), os.path.join(site_dir, "assets")
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(assets_dir, exist_ok=True)
    for old in glob.glob(os.path.join(assets_dir, f"rollout_{task}_*.mp4")):
        os.remove(old)                                 # drop this task's videos from earlier exports

    results = {"task": task, "env_name": env_name, "max_episode_steps": env_kwargs["max_episode_steps"],
               "runs": export_results(runs_root, max_epoch), "dataset": export_dataset(dataset, assets_dir, task),
               "max_epoch": max_epoch, "rollouts": []}

    if rollouts:
        for run in results["runs"]:
            if run["modality"] != "image" or run["train_seed"] != rollout_train_seed:
                continue
            run_dir = os.path.join(runs_root, run["experiment"], run["timestamp"])
            ckpt = os.path.join(run_dir, "models", f"model_epoch_{run['epochs'][-1]}.pth")
            for seed in seeds:
                fname = f"rollout_{run['experiment']}_seed{seed}.mp4"
                r = record_rollout(ckpt, seed, os.path.join(assets_dir, fname))
                results["rollouts"].append({"experiment": run["experiment"], "name": run["name"], "modality": run["modality"],
                                            "train_seed": run["train_seed"], "epoch": run["epochs"][-1], "seed": seed,
                                            "src": f"assets/{fname}", **r})
                print(f"{fname}: success={r['success']} steps={r['steps']}")

    out = os.path.join(data_dir, f"results_{task}.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=1)
    print(f"wrote {out} ({len(results['runs'])} runs)")


if __name__ == "__main__":
    main()
