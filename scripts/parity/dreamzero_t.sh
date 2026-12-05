#!/usr/bin/env bash
# DreamZero training-step parity (docs/models/dreamzero.md). Usage, from ~/openram/repo on the server:
#   bash scripts/parity/dreamzero_t.sh <gpu> <run dir> [extra args of dreamzero_train.py]
set -euo pipefail
gpu=$1; run=$2; shift 2
source "$HOME/openram/env.sh" dreamzero_ref
export CUDA_VISIBLE_DEVICES=$gpu HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false ATTENTION_BACKEND=TE CUBLAS_WORKSPACE_CONFIG=:4096:8
M=$OPENRAM_ROOT/models
PYTHONPATH=.:$OPENRAM_ROOT/third_party/dreamzero/ab790c1 python scripts/parity/dreamzero_train.py \
  --model "$M/GEAR-Dreams/DreamZero-DROID" --data "$OPENRAM_ROOT/data/GEAR-Dreams/DreamZero-DROID-Data" \
  --tokenizer "$M/Wan-AI/Wan2.1-I2V-14B-480P/google/umt5-xxl" --out "$run/report.json" "$@"
