#!/usr/bin/env bash
# GR00T N1.7 training-step parity on N GPUs (scripts/parity/gr00t_train.py): samples, the reference's steps, ours, the
# comparison (<dir>/compare.txt). From ~/openram/repo, with CUDA_VISIBLE_DEVICES set to N GPUs:
#   bash scripts/parity/gr00t_train.sh <dir> <N>
set -uo pipefail
dir=$1; n=$2
export PYTHONPATH=.:scripts/parity HF_HUB_OFFLINE=1 FLASH_ATTENTION_DETERMINISTIC=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
s=scripts/parity/gr00t_train.py
run() { torchrun --nproc-per-node "$n" --master-port $((29700 + RANDOM % 200)) $s "$@"; }
mkdir -p "$dir/ref" "$dir/ours"
[ -s "$dir/samples.pt" ] || (source ~/openram/env.sh openram && python $s samples "$dir/samples.pt") || exit 1
source ~/openram/env.sh gr00t_ref
[ -s "$dir/ref/ref_rank0.pt" ] || run ref "$dir/samples.pt" "$dir/ref" > "$dir/ref.log" 2>&1 || exit 1
[ -s "$dir/ours/ours_rank0.pt" ] || run ours "$dir/samples.pt" "$dir/ours" > "$dir/ours.log" 2>&1 || exit 1
python $s compare "$dir/ref" "$dir/ours" | tee "$dir/compare.txt"
