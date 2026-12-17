#!/bin/bash
# Train every config in a directory, spread over one or more GPUs. Each GPU runs one image run and one
# low-dim run at a time; workers take the next config from a shared list, so a GPU that finishes early
# picks up more. Seed 1 goes first, so one full set of results is ready early.
#
# Resource limits (to keep the machine responsive and avoid out-of-memory crashes):
#   GPU memory  a job starts only when the GPU's used memory plus the job's expected need stays within
#               MAX_FRAC of the total, and each process is hard-capped (torch per-process memory fraction),
#               so a run that grows too much fails on its own instead of taking down its neighbour
#   CPU         all runs are pinned to the first MAX_FRAC of the cores, with thread counts capped
#   RAM         a job starts only when at least 1 - MAX_FRAC of system RAM stays free
#
# Usage: bash scripts/train_queue.sh configs/lift2d_v0.5 [gpus, default 0; e.g. 0,1]
set -u
CFG_DIR=$1
GPUS=${2:-0}
MAX_FRAC=0.8
LOG_DIR=logs/train/$(basename "$CFG_DIR")
mkdir -p "$LOG_DIR"

NCORES=$(nproc)
CORES="0-$(( $(python -c "print(int($NCORES * $MAX_FRAC))") - 1 ))"   # e.g. 0-18 of 24 cores
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3                            # ~3 cores per run, measured

# expected peak GPU memory per run (MiB: measured at batch 100 on this machine, plus ~15% headroom) and RAM (MiB)
gpu_need() { case $1 in
  *bc_transformer_image*) echo 7300;;  *bc_rnn_image*) echo 6600;;  *diffusion_policy_image*) echo 3400;;
  *bc_vae_image*) echo 1700;;  *_image*) echo 1200;;
  *diffusion_policy_low_dim*) echo 2200;;  *bc_transformer_low_dim*) echo 1000;;  *) echo 500;; esac; }
ram_need() { case $1 in *_image*) echo 5200;; *) echo 3700;; esac; }

# pending configs, one path per line
: > "$LOG_DIR/image.todo"; : > "$LOG_DIR/low_dim.todo"
for s in 1 2 3; do
  ls "$CFG_DIR"/*_image_seed$s.json 2>/dev/null >> "$LOG_DIR/image.todo"
  ls "$CFG_DIR"/*_low_dim_seed$s.json 2>/dev/null >> "$LOG_DIR/low_dim.todo"
done

next_job() {   # remove and print the first line of a todo list, safely across workers
  flock "$1.lock" bash -c 'head -n 1 "$0"; sed -i 1d "$0"' "$1"
}

has_room() {   # has_room GPU GPU_NEED_MIB RAM_NEED_MIB: true if both fit within MAX_FRAC
  local used total avail ramtot
  read -r used total < <(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits -i "$1" | tr -d ',')
  avail=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo)
  ramtot=$(awk '/MemTotal/ {print int($2/1024)}' /proc/meminfo)
  python -c "import sys; sys.exit(not ($used + $2 <= $MAX_FRAC * $total and $avail - $3 >= (1 - $MAX_FRAC) * $ramtot))"
}

worker() {     # worker GPU TODO: run configs from TODO on GPU until the list is empty
  local gpu=$1 todo=$2 cfg name need total cap
  total=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i "$gpu")
  while cfg=$(next_job "$todo") && [ -n "$cfg" ]; do
    name=$(basename "$cfg" .json); need=$(gpu_need "$name")
    cap=$(python -c "print(round($need / $total, 3))")
    exec 9> "$LOG_DIR/gpu$gpu.lock"; flock 9          # one admission at a time per GPU
    until has_room "$gpu" "$need" "$(ram_need "$name")"; do sleep 30; done
    echo "$(date '+%F %T') gpu$gpu start $name (GPU cap ${need} MiB)"
    ( CUDA_VISIBLE_DEVICES=$gpu taskset -c "$CORES" python -c "
import runpy, sys, torch
torch.cuda.set_per_process_memory_fraction($cap)
sys.argv = ['train', '--config', '$cfg']
runpy.run_module('robomimic.scripts.train', run_name='__main__')" > "$LOG_DIR/$name.log" 2>&1
      [ $? -eq 0 ] && echo "$(date '+%F %T') gpu$gpu done  $name" \
                   || echo "$(date '+%F %T') gpu$gpu FAIL  $name (see $LOG_DIR/$name.log)" ) 9>&- &   # child must not hold the lock
    local pid=$!
    sleep 90; exec 9>&-                               # let it allocate before the next admission check
    wait $pid
  done
}

for gpu in ${GPUS//,/ }; do
  worker "$gpu" "$LOG_DIR/image.todo" &
  worker "$gpu" "$LOG_DIR/low_dim.todo" &
done
wait
echo "$(date '+%F %T') all done"
