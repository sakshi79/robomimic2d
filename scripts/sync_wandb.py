"""Log robomimic runs to wandb and an offline logs.json.txt, following Diffusion Policy (Chi et al.).

Each run dir maps to one wandb run in project robomimic2d, grouped across seeds by experiment name
(lift2d_bc_image_seed1 -> group lift2d_bc_image). Training curves come from robomimic itself (log_wandb in
make_configs.py) or are backfilled here from its TensorBoard log; eval_policy.py adds test/* per checkpoint.
logs.json.txt holds the same metrics offline, one JSON object per epoch.

Usage:
    python -m scripts.sync_wandb --run runs/lift2d      # backfill every *_seed* run that is not on wandb yet
"""
import glob
import json
import os
import re
from collections import defaultdict

import click
import wandb
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

PROJECT = "robomimic2d"


def epoch_of(path):
    m = re.search(r"epoch_(\d+)", os.path.basename(path))
    return int(m.group(1)) if m else -1


def test_prefix(ddim_steps):
    return f"test_ddim{ddim_steps}" if ddim_steps else "test"


def test_metrics(prefix, r):
    """Diffusion Policy's names: test/mean_score is the success rate over the eval seeds."""
    return {f"{prefix}/mean_score": r["success_rate"], f"{prefix}/mean_steps": r["mean_steps"]}


def wandb_id(run_dir):
    """id of the run's wandb run (robomimic and init_wandb both keep wandb files under logs/), or None."""
    latest = os.path.join(run_dir, "logs", "wandb", "latest-run")
    return os.path.realpath(latest).rsplit("-", 1)[1] if os.path.exists(latest) else None


def init_wandb(run_dir):
    """Resume the run's wandb run (or start one), grouped across seeds, with test/* plotted against epoch."""
    experiment = os.path.basename(os.path.dirname(os.path.normpath(run_dir)))
    run = wandb.init(project=PROJECT, id=wandb_id(run_dir), resume="allow", name=experiment,
                     group=re.sub(r"_seed\d+$", "", experiment), dir=os.path.join(run_dir, "logs"))
    with open(os.path.join(run_dir, "config.json")) as f:
        run.config.update(json.load(f), allow_val_change=True)   # robomimic only logs config.meta and the algo name
    run.define_metric("test*", step_metric="epoch")
    return run


def log_test_summary(run, prefix, summary):
    run.summary[f"{prefix}/max_score"] = summary["max"]       # wandb's default summary is the last value


def train_rows(run_dir):
    """{epoch: {tag: value}} from robomimic's TensorBoard log."""
    acc = EventAccumulator(os.path.join(run_dir, "logs", "tb"))
    acc.Reload()
    rows = defaultdict(dict)
    for tag in acc.Tags()["scalars"]:
        for ev in acc.Scalars(tag):
            rows[ev.step][tag] = ev.value
    return rows


def eval_summaries(run_dir):
    """eval.json and eval_ddim*.json written by eval_policy.py."""
    for path in sorted(glob.glob(os.path.join(run_dir, "eval*.json"))):
        with open(path) as f:
            yield json.load(f)


def all_rows(run_dir):
    """{epoch: metrics}: training scalars merged with test metrics at each evaluated checkpoint."""
    rows = train_rows(run_dir)
    for s in eval_summaries(run_dir):
        for ckpt, r in s["per_ckpt"].items():
            rows[epoch_of(ckpt)].update(test_metrics(test_prefix(s.get("ddim_steps")), r))
    return rows


def write_json_log(run_dir):
    """logs.json.txt in the run dir, like Diffusion Policy's JsonLogger (one JSON object per line)."""
    with open(os.path.join(run_dir, "config.json")) as f:
        steps_per_epoch = json.load(f)["experiment"]["epoch_every_n_steps"]
    rows = all_rows(run_dir)
    with open(os.path.join(run_dir, "logs.json.txt"), "w") as f:
        for epoch in sorted(rows):
            f.write(json.dumps({"epoch": epoch, "global_step": epoch * steps_per_epoch, **rows[epoch]}) + "\n")


def backfill(run_dir):
    run = init_wandb(run_dir)
    for epoch, metrics in sorted(all_rows(run_dir).items()):
        run.log({"epoch": epoch, **metrics}, step=epoch)
    for s in eval_summaries(run_dir):
        log_test_summary(run, test_prefix(s.get("ddim_steps")), s)
    run.finish()
    write_json_log(run_dir)


@click.command()
@click.option("--run", "run_path", required=True, help="parent of the experiment dirs, e.g. runs/lift2d")
def main(run_path):
    for run_dir in sorted(glob.glob(os.path.join(run_path, "*_seed*", "*"))):
        if not os.path.isdir(os.path.join(run_dir, "models")):
            continue
        if wandb_id(run_dir):
            print("already on wandb:", run_dir)
            continue
        print(run_dir)
        backfill(run_dir)


if __name__ == "__main__":
    main()
