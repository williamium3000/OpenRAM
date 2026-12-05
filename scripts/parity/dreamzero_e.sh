#!/usr/bin/env bash
# DreamZero open-loop inference parity (docs/models/dreamzero.md). Usage, from ~/openram/repo on the server:
#   bash scripts/parity/dreamzero_e.sh <gpu> <run dir> <episodes...>
# 1) the reference server's policy on DROID episodes -> <run dir>/ref.pt; 2) our port on the same calls, compared.
set -euo pipefail
gpu=$1; run=$2; shift 2
source "$HOME/openram/env.sh" dreamzero_ref
export CUDA_VISIBLE_DEVICES=$gpu HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
M=$OPENRAM_ROOT/models; D=$OPENRAM_ROOT/data/GEAR-Dreams/DreamZero-DROID-Data
TOK=$M/Wan-AI/Wan2.1-I2V-14B-480P/google/umt5-xxl
mkdir -p "$run"
[ -f "$run/ref.pt" ] || PYTHONPATH=$OPENRAM_ROOT/third_party/dreamzero/ab790c1 python scripts/parity/dreamzero_ref.py \
  --model "$M/GEAR-Dreams/DreamZero-DROID" --data "$D" --tokenizer "$TOK" --episodes "$@" --out "$run/ref.pt" ${REF_ARGS:-}
[ -f "$OPENRAM_ROOT/runs/dreamzero_convert/droid/model.safetensors" ] || PYTHONPATH=. python -m \
  openram.models.dreamzero.convert_dreamzero_checkpoint --src "$M/GEAR-Dreams/DreamZero-DROID" \
  --tokenizer "$TOK/tokenizer.json" --dst "$OPENRAM_ROOT/runs/dreamzero_convert/droid"
PYTHONPATH=. python scripts/parity/dreamzero.py --ckpt "$OPENRAM_ROOT/runs/dreamzero_convert/droid" --ref "$run/ref.pt" ${OURS_ARGS:-}
