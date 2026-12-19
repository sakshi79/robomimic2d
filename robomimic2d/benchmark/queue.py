"""`robomimic2d-queue <config dir> [gpus]`: run train_queue.sh, which ships with the package."""
import os
import sys
from pathlib import Path


def main():
    script = Path(__file__).with_name("train_queue.sh")
    os.environ.setdefault("PYTHON", sys.executable)   # the queue runs jobs with this interpreter
    os.execvp("bash", ["bash", str(script), *sys.argv[1:]])
