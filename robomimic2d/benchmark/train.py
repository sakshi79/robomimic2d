"""`python -m robomimic2d.benchmark.train --config ...`: robomimic's train.py with RoboMimic2D registered,
so training-time rollouts work. Same as the `robomimic2d-train` command."""
from robomimic2d.benchmark.robomimic_plugin import train

if __name__ == "__main__":
    train()
