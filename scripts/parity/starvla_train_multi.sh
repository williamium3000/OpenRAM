#!/usr/bin/env bash
# StarVLA multi-GPU training gate on <n> GPUs (scripts/parity/starvla_train_multi.py; CUDA_VISIBLE_DEVICES set by the
# caller): the reference's step (accelerate + DeepSpeed ZeRO-2, envs/starvla_ref), then ours (FSDP2, envs/starvla_parity),
# from the cut base VLM of scripts/parity/starvla_train.sh (<train_dir>/Qwen3-VL-4B-Instruct-L4). Deterministic kernels.
#   CUDA_VISIBLE_DEVICES=1,3,5,7 bash scripts/parity/starvla_train_multi.sh 4 ~/openram/runs/starvla_train_parity \
#     ~/openram/runs/starvla_train_multi4
set -euo pipefail
n=$1; cut=$(cd "$2" && pwd)/Qwen3-VL-4B-Instruct-L4; mkdir -p "$3"; dir=$(cd "$3" && pwd)
OPENRAM=$HOME/openram
PY=$OPENRAM/repo/scripts/parity/starvla_train_multi.py
export HF_HUB_OFFLINE=1 HF_HOME=$dir/hf_home FLASH_ATTENTION_DETERMINISTIC=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONPATH=$OPENRAM/repo
[ -f "$dir/ref_rank$((n - 1)).pt" ] || (cd "$OPENRAM/third_party/starVLA/f18fbc2" && "$OPENRAM/envs/starvla_ref/bin/accelerate" launch --config_file \
  starVLA/config/deepseeds/deepspeed_zero2.yaml --num_processes "$n" --main_process_port 29651 "$PY" ref "$cut" "$dir")
rm -rf "$dir/ours"
cd "$OPENRAM/repo" && "$OPENRAM/envs/starvla_parity/bin/torchrun" --nproc-per-node "$n" --master-port 29652 "$PY" ours "$cut" "$dir"
