#!/usr/bin/env bash
# StarVLA CosmoPredict2GR00T training-step parity on one GPU (scripts/parity/starvla_cosmos_train.py): cut base folder, the
# reference's steps (accelerate + DeepSpeed ZeRO-2, envs/starvla_ref + diffusers 0.37.1), ours (envs/starvla_parity),
# compare. Deterministic kernels.
#   CUDA_VISIBLE_DEVICES=1 bash scripts/parity/starvla_cosmos_train.sh ~/openram/runs/cosmos_gr00t_train
set -euo pipefail
mkdir -p "$1"; dir=$(cd "$1" && pwd)
OPENRAM=$HOME/openram
PY=$OPENRAM/repo/scripts/parity/starvla_cosmos_train.py
REF=$OPENRAM/third_party/starVLA/36f7c19
CUT=$dir/Cosmos-Predict2-2B-Video2World-L4
PORT=${PORT:-29661}
export HF_HUB_OFFLINE=1 HF_HOME=$dir/hf_home FLASH_ATTENTION_DETERMINISTIC=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONPATH=$OPENRAM/repo/scripts/parity
for d in "$OPENRAM"/data/lerobot/IPEC-COMMUNITY/libero_*_lerobot; do  # examples/LIBERO/data_preparation.sh's step
  cp -n "$REF/examples/LIBERO/train_files/modality.json" "$d/meta/"
done
[ -f "$CUT/transformer/diffusion_pytorch_model.safetensors" ] || "$OPENRAM/envs/starvla_parity/bin/python" "$PY" trunc "$CUT"
if [ ! -f "$dir/ref.pt" ]; then
  (cd "$REF" && "$OPENRAM/envs/starvla_ref/bin/accelerate" launch --config_file \
    starVLA/config/deepseeds/deepspeed_zero2.yaml --num_processes 1 --main_process_port "$PORT" "$PY" ref "$CUT" "$dir/ref.pt")
fi
rm -rf "$dir/ours"
(cd "$OPENRAM/repo" && PYTHONPATH=.:$PYTHONPATH "$OPENRAM/envs/starvla_parity/bin/torchrun" --nproc-per-node 1 \
  --master-port $((PORT + 1)) "$PY" ours "$CUT" "$dir/ref.pt" "$dir/ours")
cd "$OPENRAM/repo" && PYTHONPATH=.:$PYTHONPATH "$OPENRAM/envs/starvla_parity/bin/python" "$PY" compare "$dir/ref.pt" "$dir/ours"
