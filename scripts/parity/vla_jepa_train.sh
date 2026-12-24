#!/usr/bin/env bash
# VLA-JEPA training-step parity on one GPU (scripts/parity/vla_jepa_train.py): the reference's steps from the real
# Pretrain checkpoint (accelerate + DeepSpeed ZeRO-2, envs/vlajepa_ref), ours (envs/starvla_parity), compare.
# Deterministic kernels.
#   CUDA_VISIBLE_DEVICES=1 bash scripts/parity/vla_jepa_train.sh ~/openram/runs/vlajepa_train_parity
set -euo pipefail
mkdir -p "$1"; dir=$(cd "$1" && pwd)
OPENRAM=$HOME/openram
PY=$OPENRAM/repo/scripts/parity/vla_jepa_train.py
REF=$OPENRAM/third_party/jepa/VLA-JEPA
PORT=${PORT:-29645}
export HF_HUB_OFFLINE=1 HF_HOME=$dir/hf_home FLASH_ATTENTION_DETERMINISTIC=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
if [ ! -f "$dir/ref.pt" ]; then
  (cd "$REF" && PYTHONPATH=$REF "$OPENRAM/envs/vlajepa_ref/bin/accelerate" launch --config_file \
    starVLA/config/deepseeds/deepspeed_zero2.yaml --num_processes 1 --main_process_port "$PORT" "$PY" ref "$dir/ref.pt")
fi
rm -rf "$dir/ours"
(cd "$OPENRAM/repo" && PYTHONPATH=. "$OPENRAM/envs/starvla_parity/bin/torchrun" --nproc-per-node 1 --master-port $((PORT + 1)) \
  "$PY" ours "$dir/ref.pt" "$dir/ours")
cd "$OPENRAM/repo" && PYTHONPATH=. "$OPENRAM/envs/starvla_parity/bin/python" "$PY" compare "$dir/ref.pt" "$dir/ours"
