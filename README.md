# RoboMimic2D

A lightweight 2D simulation benchmark for robot manipulation research, built on [Gymnasium](https://gymnasium.farama.org/).

RoboMimic2D provides fast-iteration 2D environments that mirror the task structure of [RoboMimic](https://robomimic.github.io/) — without the overhead of full 3D physics simulators. Built with **Pymunk** for rigid-body physics and **Pygame** for rendering, it enables rapid prototyping and evaluation of manipulation policy architectures (imitation learning, diffusion policies, reinforcement learning) in seconds rather than hours.

> **Status:** Active development. Lift2D (with policy baselines) and Stack2D are released; more tasks and a pip-installable package coming soon.

<p align="center">
  <img src="assets/lift2d.gif" width="360" alt="Lift2D: grasp and lift a block"/>
  <img src="assets/stack2d.gif" width="360" alt="Stack2D: stack two blocks inside a slot"/>
</p>

---

## Why 2D?

Training and evaluating manipulation policies in 3D simulators (MuJoCo, Isaac Sim) is slow — environment resets, rendering, and physics all add up. RoboMimic2D strips the problem to its core: **can your policy architecture learn contact-rich manipulation from demonstrations?**

This makes it ideal for:
- **Rapid architecture search** — test a new visual encoder or policy head in minutes, not hours
- **Debugging policy learning** — 2D state is easy to visualize end-to-end
- **Ablation studies** — isolate whether failures stem from perception, planning, or control
- **Benchmarking generalization** — lightweight domain randomization over object size, mass, and friction

## Environments

| Environment | Task | Observation Space | Action Space |
|---|---|---|---|
| **Lift2D** | Reach, grasp, and lift a block above a height threshold | `image` (3×96×96 float), `agent_pos` (2,) | Target x, target y, grip ∈ [-1, 1] |
| **Stack2D** | Pick up two blocks and stack them inside a randomly placed slot (either order) | `image` (3×96×96 float), `agent_pos` (2,) | Target x, target y, grip ∈ [-1, 1] |

*More environments (Push2D, PickPlace2D) in development.*

### Lift2D Details

The reward structure matches [RoboMimic's Lift task](https://robomimic.github.io/docs/datasets/robomimic_v0.1.html#lift): reward = 1.0 when the block is lifted above threshold, 0.0 otherwise.

**Physics:**
- Rigid-body dynamics via [Pymunk](http://www.pymunk.org/) (Chipmunk2D) with tuned solver iterations for stiff contact
- Parallel-jaw gripper: dynamic base pulled toward the target by a force-limited joint, dynamic fingers on rails driven by a jaw motor. Closing squeezes with the computed grip force; while open, the fingers are held firmly at the open stop, so pushing a block sideways doesn't close them.
- Contact-based grasp: Both fingers pressing the block side-on and stalled → a grasp joint capped at the friction budget (2μF) holds it. Grasp breaks on release or slip
- **Grip force is computed as:** `F = safety_factor × m×g / (2μ)`, where μ = finger_friction × block_friction (Pymunk's product rule). The gripper can only hold the block if friction forces balance gravity
- Grasp state machine: both fingers must stall against the block with grip closed → `grasped=True`. Grasp breaks on release
- Coefficients, solver parameters and constraints tuned for realistic contact behavior

Shared physics parameters (arena, gripper, block, control) live in `BaseConfig`; each task subclasses it with its own success parameters (e.g. `Lift2DConfig.lift_threshold`). You can change gravity, friction, block mass, gripper geometry, control frequency and more to suit your experiment.

### Stack2D Details

Two identical blocks (A red, B green) and a slot, two static walls on the floor, start at random x positions on every reset; both blocks may start on the same side of the slot. The task is to place both blocks in the slot, one on top of the other, in either order.

- **Slot:** its inner width is `block_w + 2·finger_width + 2·slot_clearance`, so the gripper fits inside while holding a block. Blocks are lowered in rather than dropped, and the fingers keep each block centred. The walls have low friction (`wall_friction`) so fingers and blocks slide past them instead of jamming.
- **Layout:** every block starts at least an open gripper's half-width (plus `layout_margin`) from the slot walls, the other block and the arena walls, so it can always be grasped.
- **Success:** both blocks inside the slot, one above the other (centres more than `stack_tol · block_h` apart vertically), touching, and the gripper holding neither. The episode terminates once this holds for `success_hold_steps`; `max_episode_steps` is 1000.
- **Slot position:** the slot's x is part of the simulator state and is available to policies as the low-dim `task` observation (meters).

All parameters are in `Stack2DConfig`.

## Quick Start

```bash
git clone https://github.com/sakshi79/robomimic2d.git
cd robomimic2d
pip install -e .                  # the environments
pip install -e ".[benchmark]"     # also policy learning with robomimic v0.5.0

# Interactive teleoperation
python -m robomimic2d.lift2d
python -m robomimic2d.stack2d
```

**Controls:**
| Input | Action |
|---|---|
| Left-click drag | Move gripper toward cursor |
| Right-click / Space | Toggle gripper open/closed |
| Arrow keys | Move gripper (additive) |
| `S` / Enter | End episode (saved when recording) and start the next |
| `R` | Discard current episode and restart |
| `Q` / Escape | Quit (current episode is not saved) |

### Record Demonstrations

```bash
python -m robomimic2d.lift2d -o data/lift.zarr
# any registered task:
python -m robomimic2d.core.demo --env-id Lift2D -o data/lift.zarr
```

An episode ends automatically once the task's success condition has held for `success_hold_steps` consecutive control steps, or when you press `S` / Enter. Ended episodes are appended to the zarr replay buffer; `R` discards the current episode and `Q` quits without saving it. Recording resumes from the existing episode count, and episode *i* is seeded with `i` so its initial layout is reproducible. Each step stores `img` (render, without the HUD), `state` (gripper xy, x, y, θ of each object, then any task state such as the slot's x), `gripper` (finger gap), `action` (target x, target y, grip), and `states`, the full simulator state: 21 gripper values (positions, velocities, grip, grasp joint), 6 per object, then the task state (27 values for Lift2D, 34 for Stack2D). The buffer also saves the env id and its config, and refuses to append episodes recorded with a different task or config. Options: `--render-size` (default 96), `--window` (default 512).

See the [docs](https://sakshi79.github.io/robomimic2d-site/docs/demonstrations/) for more details.


### Gymnasium API

```python
import gymnasium as gym
import robomimic2d    # registers all env

env = gym.make("Lift2D")   # or gym.make("Lift2D", render_size=84, block_mass=2.0)
obs, info = env.reset(seed=0) # obs['image']: (3,96,96), obs['agent_pos']: (2,)

for step in range(1000):
    action = policy(obs)      # [target_x, target_y, grip]
    obs, reward, terminated, truncated, info = env.step(action)
    # info: pos_agent, vel_agent, object_poses (n,3), grasped, grasped_idx, grip, gripper_gap, n_contacts, success
    if terminated or truncated:
        obs, info = env.reset()
```
`terminated` is True once the task's success condition has held for `success_hold_steps`; `truncated` is True after `max_episode_steps`. Actions are in pixel coordinates; for RL, wrap with `gymnasium.wrappers.RescaleAction(env, -1.0, 1.0)`.

### robomimic Interface

`EnvGym2D` implements robomimic's `EnvBase`, so robomimic tooling (`RolloutPolicy`, `FrameStackWrapper`) works directly. Observations and actions use the dataset's units (meters, displacement actions, binary grip).

robomimic's own scripts create environments from dataset and checkpoint metadata. `robomimic2d.benchmark.robomimic_plugin.register()` adds RoboMimic2D as an env type there, and these commands run robomimic's scripts with it registered:

| Command | robomimic script |
|---|---|
| `robomimic2d-train` | `train.py`, including rollouts during training |
| `robomimic2d-run-agent` | `run_trained_agent.py` |
| `robomimic2d-playback` | `playback_dataset.py` |
| `robomimic2d-states-to-obs` | `dataset_states_to_obs.py` |

They take the same arguments as the robomimic scripts.

```python
from robomimic.envs.wrappers import FrameStackWrapper
from robomimic2d.envs.env_gym import EnvGym2D

env = FrameStackWrapper(EnvGym2D("Lift2D"), num_frames=2)
env.env.seed = 0            # robomimic's reset() takes no arguments
obs = env.reset()
```

### Adding a Task

Every task subclasses `Env2DBase` (`robomimic2d/envs/env_base.py`), which handles the gripper, arena, stepping, state save/restore and rendering. A task implements three hooks:

```python
class MyTaskEnv(Env2DBase):
    config_cls = MyTaskConfig            # subclass of BaseConfig
    caption = "My Task"

    def _build_task(self):               # add objects (self.add_object) and static geometry
        ...
    def _sample_init(self, rng):         # initial layout [gx, gy, x0, y0, x1, y1, ...]
        ...
    def _check_success(self) -> bool:    # success predicate, checked every control step
        ...
```
If the task's static geometry changes per episode (like Stack2D's slot), also set `TASK_STATE_DIM` and implement `_get_task_state()` / `_set_task_state()`. That state is saved in `get_state()`, restored by `reset_to()`, returned as `info["task_state"]`, and exposed to robomimic as the `task` observation.
Then register it in `robomimic2d/__init__.py` and add a `__main__.py` that calls `robomimic2d.core.demo.main(env_id="MyTask")`.

### Replay Buffer

Demonstrations are stored in a zarr-backed `ReplayBuffer` supporting episodic storage, chunked compression, and efficient random access — compatible with standard imitation learning data pipelines (e.g., Diffusion Policy).

```python
from robomimic2d.replay_buffer import ReplayBuffer

buffer = ReplayBuffer.create_from_path("data/lift.zarr", mode="r")
print(f"{buffer.n_episodes} episodes, {buffer.n_steps} total steps")
episode = buffer.get_episode(0)  # dict of numpy arrays
```

## Policy Benchmarking

Policies are trained with [robomimic](https://robomimic.github.io/) v0.5.0 and evaluated in Lift2D on held-out seeds.

| Policy | Low-dim | Image |
|---|---|---|
| BC (MLP) | ✓ | ✓ |
| BC-RNN (GMM) | ✓ | ✓ |
| BC-Transformer (GMM) | ✓ | ✓ |
| BC-GMM | ✓ | ✓ |
| BC-VAE | ✓ | ✓ |
| Diffusion Policy (U-Net) | ✓ | ✓ |

**Observations** (all positions in meters): low-dim policies use `agent_pos` (2), `gripper` (1, finger gap) and the task's object state: `block_pose` (2) + `block_angle` (1) for Lift2D, and `object` (6: x, y, θ of both blocks) + `task` (1: slot x) for Stack2D. Image policies use `image` (96×96 RGB, random-cropped to 84×84, ResNet-18 + spatial softmax), `agent_pos` and `gripper`.
Datasets also include `object` (x, y, θ of every object), the robomimic-standard key for multi-object tasks.

**Actions:** Cartesian displacements in meters from the gripper's current position, plus a binary grip; min-max normalized to [-1, 1] by robomimic. At rollout, eval_policy.py converts them back to absolute pixel targets.

### Setup

```bash
pip install -e ".[benchmark]"     # robomimic v0.5.0 from GitHub (PyPI only has 0.3.0), wandb, h5py
wandb login
python -m robomimic.scripts.setup_macros   # then set WANDB_ENTITY in robomimic/macros_private.py
```

### Pipeline

```bash
TASK=lift2d                  # lift2d or stack2d
POLICY=diffusion_policy      # bc, bc_gmm, bc_vae, bc_rnn, bc_transformer, diffusion_policy
OBS=image                    # image or low_dim
SEED=1

# 1. Convert demos to robomimic hdf5 (episodes shorter than 70 steps are skipped) and split train/valid
robomimic2d-convert -i data/${TASK}.zarr -o data/${TASK}.hdf5
python -m robomimic.scripts.split_train_val --dataset data/${TASK}.hdf5 --ratio 0.1

# 2. Generate the config
robomimic2d-configs --dataset data/${TASK}.hdf5 --algos ${POLICY} --seeds ${SEED}

# 3. Train
robomimic2d-train --config configs/${TASK}/${POLICY}_${OBS}_seed${SEED}.json

# 4. Evaluate every checkpoint on 50 held-out seeds
robomimic2d-eval --run $(ls -d runs/${TASK}/${TASK}_${POLICY}_${OBS}_seed${SEED}/* | tail -1) --episodes 50
```

To train and evaluate several policies at once on GPUs 0 and 1, generate their configs (e.g. `--algos diffusion_policy,bc_rnn --seeds 1,2,3`) and run:

```bash
mkdir -p logs/train
nohup robomimic2d-queue configs/${TASK} 0,1 > logs/train/${TASK}.queue.log 2>&1 &
```

Training runs `--num-epochs` × 100 gradient steps (default 300 → 30k steps). `robomimic2d-eval` evaluates checkpoints with the protocol below. robomimic's own rollouts during training are off by default; `robomimic2d-configs --rollout-every N` turns them on.

**Evaluation protocol:** evaluation seeds start at 100000, so they never overlap the demo layouts (seeds 0…N−1). An episode succeeds when `terminated` is True, meaning the task's success condition held for `success_hold_steps`; it fails when truncated at `max_episode_steps`. We report the best success rate across checkpoints and the success rate at the final checkpoint. Per-checkpoint results are saved to `eval.json` in each run directory. 
To watch rollouts in a window without saving any results, add `--render`:

```bash
robomimic2d-eval --run $(ls -d runs/${TASK}/${TASK}_${POLICY}_${OBS}_seed${SEED}/* | tail -1) --render --episodes 5
```

**Logging:** as in Diffusion Policy, each run logs to one wandb run (project `robomimic2d`, grouped across seeds): robomimic logs training curves, and `eval_policy.py` adds `test/mean_score` per checkpoint plus rollout videos. The same metrics go offline to `logs.json.txt` (one JSON object per epoch) and `videos/` in the run directory. Runs trained without wandb can be backfilled from their TensorBoard logs with `robomimic2d-sync-wandb --run runs/lift2d`.

`zarr_to_robomimic.py` reads the task and config from the buffer, and `eval_policy.py` rebuilds the env from the checkpoint's metadata, so the same pipeline works for every task.

### Results

Success rate (%) on 50 held-out seeds, mean ± std over training seeds 1, 2 and 3. Policies are trained on 39 teleoperated demos (32 train, 7 validation) and predict the gripper's displacement in meters plus a binary grip. An episode succeeds when the block stays lifted for 30 consecutive steps within 400 steps. Each run trains for 300 epochs (30k gradient steps) and is evaluated every 25 epochs. *Best* is each seed's best checkpoint; *last* is epoch 300.

| Policy | Low-dim best | Low-dim last | Image best | Image last |
|---|---|---|---|---|
| Diffusion Policy (U-Net) | 82 ± 0 | 78 ± 2 | 100 ± 0 | 100 ± 0 |
| BC-RNN (GMM) | 33 ± 9 | 31 ± 8 | 20 ± 4 | 8 ± 11 |
| BC-Transformer (GMM) | 96 ± 3 | 83 ± 3 | 95 ± 3 | 75 ± 12 |
| BC-GMM | 65 ± 20 | 13 ± 6 | 17 ± 25 | 0 ± 0 |
| BC-VAE | 0 ± 0 | 0 ± 0 | 1 ± 2 | 0 ± 0 |
| BC (MLP) | 1 ± 1 | 0 ± 0 | 0 ± 0 | 0 ± 0 |


Learning curves, per-checkpoint numbers and rollout videos are on the [project site](https://sakshi79.github.io/robomimic2d-site/).


## Architecture

```
robomimic2d/
├── __init__.py           # Gymnasium registration of all tasks
├── envs/
│   ├── env_base.py       # Env2DBase (gymnasium.Env): shared step/reset/state/render; tasks implement 3 hooks
│   ├── env_gym.py        # EnvGym2D: robomimic EnvBase adapter
│   └── wrappers.py       # RobomimicIOWrapper: env units ↔ robomimic units
├── core/
│   ├── config.py         # BaseConfig: shared physics/rendering/control params
│   ├── physics.py        # Pymunk space, walls, blocks, contact counting
│   ├── gripper.py        # Parallel-jaw gripper: force-limited base, jaw motors, contact-based grasp
│   ├── render.py         # Pygame renderer (human + rgb_array modes)
│   ├── teleop.py         # Mouse/keyboard teleoperation controller
│   ├── demo.py           # Teleop + recording CLI (--env-id)
│   └── robomimic_io.py   # obs/action conversions (pixels ↔ meters, absolute ↔ delta)
├── lift2d/
│   ├── config.py         # Lift2DConfig(BaseConfig)
│   └── env.py            # Lift2DEnv(Env2DBase)
├── stack2d/
│   ├── config.py         # Stack2DConfig(BaseConfig): blocks, slot, layout, success
│   └── env.py            # Stack2DEnv(Env2DBase): random slot as task state
├── benchmark/            # policy learning with robomimic (command names in brackets)
│   ├── zarr_to_robomimic.py  # zarr replay buffer → robomimic hdf5 (robomimic2d-convert)
│   ├── make_configs.py       # robomimic configs per policy × observation type (robomimic2d-configs)
│   ├── robomimic_plugin.py   # RoboMimic2D as a robomimic env type (robomimic2d-train, -run-agent, -playback, -states-to-obs)
│   ├── train_queue.sh        # train and evaluate every config on one or more GPUs (robomimic2d-queue)
│   ├── eval_policy.py        # rollouts on held-out seeds, success rates (robomimic2d-eval)
│   ├── export_site.py        # results, frames and rollout videos for the project site (robomimic2d-export-site)
│   └── sync_wandb.py         # backfill wandb from TensorBoard logs (robomimic2d-sync-wandb)
├── replay_buffer.py      # Zarr-backed episodic replay buffer with chunking/compression
└── pymunk_override.py    # Pymunk rendering utilities
```

## Roadmap

- [x] Lift2D environment with Pymunk rigid-body physics
- [x] Physics-based grip force computation (no cheating)
- [x] Gripper state machine with contact-based grasp detection
- [x] Interactive teleoperation with mouse/keyboard
- [x] Zarr replay buffer for demonstration recording
- [x] Gymnasium-compatible API
- [x] Policy benchmark pipeline via robomimic (BC, BC-RNN, BC-Transformer, Diffusion Policy)
- [x] Benchmark results
- [x] Stack2D environment (random slot, two-block stacking)
- [ ] PickPlace2D environment
- [x] pip-installable package (`pip install -e .`)
- [x] robomimic integration: robomimic's own training rollouts, `run_trained_agent`, `playback_dataset` and `dataset_states_to_obs`
- [x] Gymnasium `register()` integration
- [x] Modular task API (`Env2DBase`) and robomimic `EnvBase` adapter

## Tech Stack

**Physics:** Pymunk 6.2.1 (Chipmunk2D)  
**Rendering:** Pygame  
**Data:** NumPy, zarr (chunked, compressed episodic replay)  
**API:** Gymnasium 1.3.0  
**Policy learning:** robomimic 0.5.0 (BC, BC-RNN, BC-Transformer, Diffusion Policy), PyTorch


## Related Work

This project is part of ongoing research on visual generalization for manipulation policies in the [Helping Hands Lab](https://www2.ccs.neu.edu/research/helpinghands/) at Northeastern University, advised by Dr. Robert Platt.

- [RoboMimic](https://robomimic.github.io/) — the 3D benchmark this project mirrors
- [Diffusion Policy](https://diffusion-policy.cs.columbia.edu/) — a key policy architecture we evaluate on these environments

## License

MIT

## Citation

```bibtex
@software{bhatia2026robomimic2d,
  author = {Bhatia, Sakshi},
  title = {RoboMimic2D: Lightweight 2D Manipulation Benchmarks for Policy Learning},
  year = {2026},
  url = {https://github.com/sakshi79/robomimic2d}
}
```