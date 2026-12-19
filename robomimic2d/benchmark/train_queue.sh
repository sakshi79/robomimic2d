#!/bin/bash
# Train every config in a directory, spread over one or more GPUs, and evaluate each run as soon as its
# training finishes. Each GPU runs one image run and one low-dim run at a time, plus one eval; workers take
# the next item from a shared list, so a GPU that finishes early picks up more. Seed 1 goes first, so one
# full set of results is ready early.
#
# Resource limits (to keep the machine responsive and avoid out-of-memory crashes):
#   GPU memory  a job starts only when the GPU's used memory plus the job's expected need stays within
#               MAX_FRAC of the total, and each process is hard-capped (torch per-process memory fraction),
#               so a job that grows too much fails on its own instead of taking down its neighbours
#   CPU         all jobs are pinned to the first MAX_FRAC of the cores, with thread counts capped
#   RAM         a job starts only when at least 1 - MAX_FRAC of system RAM stays free
#
# Usage: robomimic2d-queue configs/lift2d [gpus, default 0; e.g. 0,1]
#        EVAL_EPISODES=50 by default (episodes per checkpoint); EVAL_EPISODES=0 trains without evaluating
# Logs:  logs/train/<config dir>/<run>.log for training, eval_<run>.log for evaluation
set -u
CFG_DIR=$1
GPUS=${2:-0}
EVAL_EPISODES=${EVAL_EPISODES:-50}
PY=${PYTHON:-python}                                                  # set by robomimic2d-queue
MAX_FRAC=0.8
LOG_DIR=logs/train/$(basename "$CFG_DIR")
mkdir -p "$LOG_DIR"

NCORES=$(nproc)
CORES="0-$(( $("$PY" -c "print(int($NCORES * $MAX_FRAC))") - 1 ))"   # e.g. 0-18 of 24 cores
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3                            # ~3 cores per job, measured

# expected peak GPU memory per job (MiB: measured at batch 100 on this machine, plus ~15% headroom) and RAM (MiB)
gpu_need() { case $1 in
  eval_*) echo 2600;;
  *bc_transformer_image*) echo 7300;;  *bc_rnn_image*) echo 6600;;  *diffusion_policy_image*) echo 3400;;
  *bc_vae_image*) echo 1700;;  *_image*) echo 1200;;
  *diffusion_policy_low_dim*) echo 2200;;  *bc_transformer_low_dim*) echo 1000;;  *) echo 500;; esac; }
ram_need() { case $1 in eval_*) echo 3000;; *_image*) echo 5200;; *) echo 3700;; esac; }

# pending work, one path per line
: > "$LOG_DIR/image.todo"; : > "$LOG_DIR/low_dim.todo"; : > "$LOG_DIR/eval.todo"; rm -f "$LOG_DIR/training.done"
for s in 1 2 3; do
  ls "$CFG_DIR"/*_image_seed$s.json 2>/dev/null >> "$LOG_DIR/image.todo"
  ls "$CFG_DIR"/*_low_dim_seed$s.json 2>/dev/null >> "$LOG_DIR/low_dim.todo"
done

next_job() {   # remove and print the first line of a todo list, safely across workers
  flock "$1.lock" bash -c 'head -n 1 "$0"; sed -i 1d "$0"' "$1"
}

add_job() {    # add_job TODO LINE: append a line to a todo list, safely across workers
  flock "$1.lock" bash -c 'echo "$1" >> "$0"' "$1" "$2"
}

run_dir_of() { # run_dir_of CONFIG: the run directory robomimic created for this config (newest if several)
  "$PY" - "$1" <<'PY'
import glob, json, os, sys
c = json.load(open(sys.argv[1]))
runs = glob.glob(os.path.join(c["train"]["output_dir"], c["experiment"]["name"], "*"))
print(max(runs, key=os.path.getmtime) if runs else "")
PY
}

has_room() {   # has_room GPU GPU_NEED_MIB RAM_NEED_MIB: true if both fit within MAX_FRAC
  local used total avail ramtot
  read -r used total < <(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits -i "$1" | tr -d ',')
  avail=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo)
  ramtot=$(awk '/MemTotal/ {print int($2/1024)}' /proc/meminfo)
  "$PY" -c "import sys; sys.exit(not ($used + $2 <= $MAX_FRAC * $total and $avail - $3 >= (1 - $MAX_FRAC) * $ramtot))"
}

run_capped() { # run_capped GPU JOB MODULE ARGS...: wait for room, then run `python -m MODULE ARGS` capped; its exit code
  local gpu=$1 job=$2 need total cap pid; shift 2
  need=$(gpu_need "$job")
  total=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i "$gpu")
  cap=$("$PY" -c "print(round($need / $total, 3))")
  exec 9> "$LOG_DIR/gpu$gpu.lock"; flock 9          # one admission at a time per GPU
  until has_room "$gpu" "$need" "$(ram_need "$job")"; do sleep 30; done
  echo "$(date '+%F %T') gpu$gpu start $job (GPU cap ${need} MiB)"
  CUDA_VISIBLE_DEVICES=$gpu taskset -c "$CORES" "$PY" -c "
import runpy, sys, torch
torch.cuda.set_per_process_memory_fraction($cap)
sys.argv = sys.argv[1:]
runpy.run_module(sys.argv[0], run_name='__main__')" "$@" > "$LOG_DIR/$job.log" 2>&1 9>&- &   # child must not hold the lock
  pid=$!
  sleep 90; exec 9>&-                               # let it allocate before the next admission check
  wait $pid
}

train_worker() {  # train_worker GPU TODO: train configs from TODO on GPU until the list is empty
  local gpu=$1 todo=$2 cfg name
  while cfg=$(next_job "$todo") && [ -n "$cfg" ]; do
    name=$(basename "$cfg" .json)
    if run_capped "$gpu" "$name" robomimic2d.benchmark.train --config "$cfg"; then
      echo "$(date '+%F %T') gpu$gpu done  $name"
      [ "$EVAL_EPISODES" -gt 0 ] && add_job "$LOG_DIR/eval.todo" "$(run_dir_of "$cfg")"
    else
      echo "$(date '+%F %T') gpu$gpu FAIL  $name (see $LOG_DIR/$name.log)"
    fi
  done
}

eval_worker() {   # eval_worker GPU: evaluate trained runs from eval.todo until training is over and the list is empty
  local gpu=$1 dir name
  while true; do
    dir=$(next_job "$LOG_DIR/eval.todo")
    if [ -z "$dir" ]; then
      [ -e "$LOG_DIR/training.done" ] && [ ! -s "$LOG_DIR/eval.todo" ] && break
      sleep 60; continue
    fi
    name=eval_$(basename "$(dirname "$dir")")
    if run_capped "$gpu" "$name" robomimic2d.benchmark.eval_policy --run "$dir" --episodes "$EVAL_EPISODES"; then
      echo "$(date '+%F %T') gpu$gpu done  $name"
    else
      echo "$(date '+%F %T') gpu$gpu FAIL  $name (see $LOG_DIR/$name.log)"
    fi
  done
}

train_pids=(); eval_pids=()
for gpu in ${GPUS//,/ }; do
  train_worker "$gpu" "$LOG_DIR/image.todo" & train_pids+=($!)
  train_worker "$gpu" "$LOG_DIR/low_dim.todo" & train_pids+=($!)
  [ "$EVAL_EPISODES" -gt 0 ] && { eval_worker "$gpu" & eval_pids+=($!); }
done
wait "${train_pids[@]}"
touch "$LOG_DIR/training.done"
echo "$(date '+%F %T') training done"
[ ${#eval_pids[@]} -gt 0 ] && wait "${eval_pids[@]}"
echo "$(date '+%F %T') all done"
