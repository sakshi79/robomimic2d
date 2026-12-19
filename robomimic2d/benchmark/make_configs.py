"""Generate robomimic training configs for an robomimic2d task (read from the dataset's env_args).

Usage:
    robomimic2d-configs --dataset data/lift2d.hdf5            # -> configs/lift2d, runs/lift2d
    robomimic2d-configs --dataset data/stack2d.hdf5           # -> configs/stack2d, runs/stack2d
    robomimic2d-train --config configs/lift2d/bc_rnn_image.json
"""
import json
import os
import click
import h5py
from robomimic.config import config_factory

from robomimic2d.benchmark.sync_wandb import PROJECT

ALGOS = ["bc", "bc_gmm", "bc_vae", "bc_rnn", "bc_transformer", "diffusion_policy"]
MODALITIES = ["low_dim", "image"]

# robomimic paper image settings (ResNet-18 + spatial softmax); crop 96 -> 84 (~88%, paper uses 84 -> 76)
RGB_CORE_KWARGS = {
    "feature_dimension": 64,
    "backbone_class": "ResNet18Conv",
    "backbone_kwargs": {"pretrained": False, "input_coord_conv": False},
    "pool_class": "SpatialSoftmax",
    "pool_kwargs": {"num_kp": 32, "learnable_temperature": False, "temperature": 1.0, "noise_std": 0.0},
}
CROP = 84
# Low-dim observation keys per task (all in meters, see robomimic2d/core/robomimic_io.py). Image policies use
# agent_pos + gripper + image for every task.
LOW_DIM_KEYS = {
    "lift2d":  ["agent_pos", "block_pose", "block_angle", "gripper"],
    "stack2d": ["agent_pos", "object", "task", "gripper"],      # object: both blocks; task: slot x
}


def task_of(dataset):
    """env_name stored by zarr_to_robomimic, e.g. 'Stack2D' and its task, e.g. 'stack2d'."""
    with h5py.File(dataset, "r") as f:
        env_name = json.loads(f["data"].attrs["env_args"])["env_name"]
    return env_name, env_name.split("-")[0].lower()


def make_config(algo, modality, dataset, output_dir, num_epochs, seed, batch_size, rollout_every=0):
    env_name, prefix = task_of(dataset)
    config = config_factory("diffusion_policy" if algo == "diffusion_policy" else "bc")
    with config.values_unlocked():
        config.experiment.name = f"{prefix}_{algo}_{modality}_seed{seed}"
        config.train.seed = seed
        config.experiment.validate = False             # val loss is unused (checkpoints are picked by eval success),
                                                       # and robomimic can't validate with obs normalization
        # robomimic's own rollouts during training (robomimic2d-train): off by default, since eval_policy.py runs the
        # benchmark protocol (held-out seeds, every checkpoint) separately
        config.experiment.rollout.enabled = rollout_every > 0
        if rollout_every > 0:
            with h5py.File(dataset, "r") as f:
                config.experiment.rollout.horizon = json.loads(f["data"].attrs["env_args"])["env_kwargs"]["max_episode_steps"]
            config.experiment.rollout.rate = rollout_every
            config.experiment.rollout.n = 10
        config.experiment.save.enabled = True
        config.experiment.save.every_n_epochs = 25
        config.experiment.save.on_best_rollout_success_rate = False
        config.experiment.logging.log_wandb = True     # training curves; eval_policy.py adds test/* to the same run
        config.experiment.logging.wandb_proj_name = PROJECT

        config.train.data = [{"path": os.path.abspath(dataset)}]
        config.train.output_dir = os.path.abspath(output_dir)
        config.train.hdf5_filter_key = "train"
        config.train.action_config = {"actions": {"normalization": "min_max"}}   # Cartesian deltas (m) + binary grip -> [-1, 1]
        config.train.num_epochs = num_epochs           # 1 epoch = experiment.epoch_every_n_steps (100) grad steps
        config.train.batch_size = batch_size

        obs = config.observation.modalities.obs
        if modality == "low_dim":
            obs.low_dim = LOW_DIM_KEYS[prefix]
            obs.rgb = []
            config.train.hdf5_normalize_obs = True     # positions in meters -> zero mean, unit std (stats saved in ckpt)
        else:
            obs.low_dim = ["agent_pos", "gripper"]
            obs.rgb = ["image"]
            config.observation.encoder.rgb.core_kwargs = RGB_CORE_KWARGS
            config.observation.encoder.rgb.obs_randomizer_class = "CropRandomizer"
            config.observation.encoder.rgb.obs_randomizer_kwargs = {
                "crop_height": CROP, "crop_width": CROP, "num_crops": 1, "pos_enc": False}
            config.train.num_data_workers = 2

        if algo == "bc_gmm":
            config.algo.gmm.enabled = True             # MLP actor with a 5-mode Gaussian mixture head
        elif algo == "bc_vae":
            config.algo.vae.enabled = True             # conditional VAE over actions (robomimic defaults, latent 14)
        elif algo == "bc_rnn":
            config.algo.rnn.enabled = True
            config.algo.rnn.horizon = 10
            config.algo.rnn.hidden_dim = 400 if modality == "low_dim" else 1000
            config.algo.gmm.enabled = True
            config.algo.actor_layer_dims = []
            config.train.seq_length = 10
        elif algo == "bc_transformer":
            config.algo.transformer.enabled = True
            config.algo.transformer.context_length = 10
            config.algo.gmm.enabled = True
            config.algo.actor_layer_dims = []
            config.train.frame_stack = 10
            config.train.seq_length = 1
        elif algo == "diffusion_policy":
            config.train.frame_stack = config.algo.horizon.observation_horizon   # 2
            config.train.seq_length = config.algo.horizon.prediction_horizon     # 16
    return config


@click.command()
@click.option("--dataset", required=True, help="robomimic hdf5 with mask/train and mask/valid")
@click.option("--out", "out_dir", default=None, help="config dir [default: configs/<task>]")
@click.option("--output-dir", default=None, help="where robomimic writes logs/checkpoints [default: runs/<task>]")
@click.option("--num-epochs", default=300, type=int, show_default=True)
@click.option("--batch-size", default=100, type=int, show_default=True, help="samples per gradient step")
@click.option("--rollout-every", default=0, type=int, show_default=True,
              help="robomimic's own rollouts every N epochs during training (0 = off)")
@click.option("--algos", default=",".join(ALGOS), show_default=True, help="comma-separated subset of policies")
@click.option("--seeds", default="1,2,3", show_default=True, help="comma-separated training seeds")
def main(dataset, out_dir, output_dir, num_epochs, batch_size, rollout_every, algos, seeds):
    _, prefix = task_of(dataset)
    out_dir = out_dir or os.path.join("configs", prefix)
    output_dir = output_dir or os.path.join("runs", prefix)
    os.makedirs(out_dir, exist_ok=True)
    for seed in [int(s) for s in seeds.split(",")]:
        for algo in algos.split(","):
            assert algo in ALGOS, f"unknown policy {algo}; choose from {ALGOS}"
            for modality in MODALITIES:
                path = os.path.join(out_dir, f"{algo}_{modality}_seed{seed}.json")
                make_config(algo, modality, dataset, output_dir, num_epochs, seed, batch_size, rollout_every).dump(path)
                print("wrote", path)


if __name__ == "__main__":
    main()
