#!/usr/bin/env bash
# DreamZero training parity through both trainers on N GPUs (scripts/parity/dreamzero_train_multi.py): samples, the
# reference's steps, ours, the comparison (<dir>/compare.txt). From ~/openram/repo, CUDA_VISIBLE_DEVICES set to N GPUs:
#   bash scripts/parity/dreamzero_train_multi.sh <dir> <N>
set -uo pipefail
dir=$1; n=$2
source "$HOME/openram/env.sh" dreamzero_ref
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false ATTENTION_BACKEND=TE CUBLAS_WORKSPACE_CONFIG=:4096:8 DETERMINISTIC=1
export PYTHONPATH=.:$OPENRAM_ROOT/third_party/dreamzero/ab790c1
M=$OPENRAM_ROOT/models/GEAR-Dreams/DreamZero-DROID
s=scripts/parity/dreamzero_train_multi.py
run() { torchrun --nproc-per-node "$n" --master-port $((29700 + RANDOM % 200)) $s "$@" --model "$M"; }
mkdir -p "$dir/ref" "$dir/ours"
[ -s "$dir/samples.pt" ] || python $s data "$dir/samples.pt" - --n $((4 * n)) --data "$OPENRAM_ROOT/data/GEAR-Dreams/DreamZero-DROID-Data" \
  --tokenizer "$OPENRAM_ROOT/models/Wan-AI/Wan2.1-I2V-14B-480P/google/umt5-xxl" || exit 1
[ -s "$dir/ref/ref_rank0.pt" ] || run ref "$dir/samples.pt" "$dir/ref" > "$dir/ref.log" 2>&1 || exit 1
[ -s "$dir/ours/ours_rank0.pt" ] || run ours "$dir/samples.pt" "$dir/ours" > "$dir/ours.log" 2>&1 || exit 1
python $s compare "$dir/ref" "$dir/ours" | tee "$dir/compare.txt"
rm -rf "$dir/ours/ckpt" "$dir/ours/policy"  # (the run's exports: not needed)
