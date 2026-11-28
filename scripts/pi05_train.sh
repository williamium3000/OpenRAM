#!/usr/bin/env bash
# Train π0.5 with recipes/pi05_libero.py on <n> GPUs (CUDA_VISIBLE_DEVICES set by the caller, e.g. scripts/wait_gpu.sh)
# in envs/pi05; further arguments are recipe overrides (key=value):
#   scripts/run.sh <host> pi05_time2 scripts/wait_gpu.sh 2 1000 bash scripts/pi05_train.sh 2 ~/openram/runs/pi05_time2 \
#       max_steps=8 log_every=1 micro_batches=2
set -euo pipefail
n=$1; out=$2; shift 2
unset LD_LIBRARY_PATH
export CUDA_CACHE_PATH=$HOME/openram/cache/nv PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$HOME/openram/repo"
"$HOME/openram/envs/pi05/bin/torchrun" --standalone --nproc-per-node "$n" -m openram.trainer recipes/pi05_libero.py \
  output_dir="$out" "$@"
