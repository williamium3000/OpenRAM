#!/usr/bin/env bash
# π0.5 on <n> GPUs (CUDA_VISIBLE_DEVICES set by the caller, e.g. scripts/wait_gpu.sh): the step-1 parity against
# openpi's DDP setup (scripts/parity/pi05_train_multi.py, envs/pi05_ref), then <steps> steps of our trainer with the
# full recipe (scripts/pi05_train.sh, envs/pi05; global batch 256, passes of 64) for its step time, into <out>:
#   scripts/run.sh <host> pi05_multi2 scripts/wait_gpu.sh 2 1000 bash scripts/parity/pi05_train_multi.sh 2 8 ../runs/pi05_time2
set -euo pipefail
OPENRAM=$HOME/openram
cd "$OPENRAM/third_party/openpi"
unset LD_LIBRARY_PATH
export XLA_PYTHON_CLIENT_PREALLOCATE=false HF_LEROBOT_HOME=$OPENRAM/data/lerobot HF_DATASETS_CACHE=$OPENRAM/cache/hf_datasets
export HF_HUB_DISABLE_XET=1 HF_HUB_OFFLINE=1 OPENPI_DATA_HOME=$OPENRAM/models CUDA_CACHE_PATH=$OPENRAM/cache/nv
"$OPENRAM/envs/pi05_ref/bin/torchrun" --standalone --nproc-per-node "$1" "$OPENRAM/repo/scripts/parity/pi05_train_multi.py" "${@:4}"
[ "$2" = 0 ] && exit 0  # parity only
cd "$OPENRAM/repo"
bash scripts/pi05_train.sh "$1" "$3" max_steps="$2" log_every=1 micro_batches=$((256 / $1 / 64))
