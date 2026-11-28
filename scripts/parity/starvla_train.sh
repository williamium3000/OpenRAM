#!/usr/bin/env bash
# StarVLA training-step parity on one GPU (scripts/parity/starvla_train.py): cut base VLM, the reference's steps
# (accelerate + DeepSpeed ZeRO-2, envs/starvla_ref), ours (envs/starvla_parity), compare. Deterministic kernels.
#   CUDA_VISIBLE_DEVICES=1 bash scripts/parity/starvla_train.sh ~/openram/runs/starvla_train_parity
set -euo pipefail
mkdir -p "$1"; dir=$(cd "$1" && pwd)
OPENRAM=$HOME/openram
PY=$OPENRAM/repo/scripts/parity/starvla_train.py
export HF_HUB_OFFLINE=1 HF_HOME=$dir/hf_home FLASH_ATTENTION_DETERMINISTIC=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
for d in "$OPENRAM"/data/lerobot/IPEC-COMMUNITY/libero_*_lerobot; do  # examples/LIBERO/data_preparation.sh's step
  cp -n "$OPENRAM/third_party/starVLA/f18fbc2/examples/LIBERO/train_files/modality.json" "$d/meta/"
done
[ -f "$dir/Qwen3-VL-4B-Instruct-L4/model.safetensors" ] || "$OPENRAM/envs/starvla_parity/bin/python" "$PY" trunc "$dir/Qwen3-VL-4B-Instruct-L4"
if [ ! -f "$dir/ref.pt" ]; then
  (cd "$OPENRAM/third_party/starVLA/f18fbc2" && "$OPENRAM/envs/starvla_ref/bin/accelerate" launch --config_file \
    starVLA/config/deepseeds/deepspeed_zero2.yaml --num_processes 1 --main_process_port 29641 "$PY" ref "$dir/Qwen3-VL-4B-Instruct-L4" "$dir/ref.pt")
fi
rm -rf "$dir/ours"
(cd "$OPENRAM/repo" && PYTHONPATH=. "$OPENRAM/envs/starvla_parity/bin/torchrun" --nproc-per-node 1 --master-port 29642 \
  "$PY" ours "$dir/Qwen3-VL-4B-Instruct-L4" "$dir/ref.pt" "$dir/ours")
cd "$OPENRAM/repo" && PYTHONPATH=. "$OPENRAM/envs/starvla_parity/bin/python" "$PY" compare "$dir/ref.pt" "$dir/ours"
