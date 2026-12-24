#!/usr/bin/env bash
# VLA-0 multi-GPU training parity on <n> GPUs ([<global batch> <lr>]: e.g. 64 4e-5, the checkpoint's recipe)
# (CUDA_VISIBLE_DEVICES set by the caller, e.g. scripts/wait_gpu.sh): the reference's DDP side (envs/vla0_ref, its
# loader with the LeRobot cache in ~/openram/cache/hf_datasets), then ours (FSDP2, the openram env), into <out>; the
# report is <out>/ours_rank0.txt (scripts/parity/vla0_train_multi.py).
#   scripts/run.sh <host> vla0_train_multi4 scripts/wait_gpu.sh 4 1000 bash scripts/parity/vla0_train_multi.sh 4 \
#     ~/openram/runs/vla0_train_multi4
set -euo pipefail
n=$1
out=$2
OPENRAM=$HOME/openram
mkdir -p "$out"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
(cd "$OPENRAM/third_party/vla0" && HF_LEROBOT_HOME=$OPENRAM/data/lerobot HF_DATASETS_CACHE=$OPENRAM/cache/hf_datasets HF_HUB_OFFLINE=1 \
  "$OPENRAM/envs/vla0_ref/bin/torchrun" --standalone --nproc-per-node "$n" "$OPENRAM/repo/scripts/parity/vla0_train_multi.py" ref "$out" "${@:3}")
cd "$OPENRAM/repo"
torchrun --standalone --nproc-per-node "$n" scripts/parity/vla0_train_multi.py ours "$out" "${@:3}"
