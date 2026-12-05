#!/usr/bin/env bash
# LingBot-VA training-step parity on 2 GPUs (scripts/parity/lingbot_va_train.py): samples, the reference's steps, ours,
# the comparison (<dir>/compare.txt). From ~/openram/repo, with CUDA_VISIBLE_DEVICES set to two GPUs:
#   bash scripts/parity/lingbot_va_train.sh ~/openram/runs/lingbot_train [steps]
set -uo pipefail
dir=$1; steps=${2:-3}
source ~/openram/env.sh lingbot_ref  # (HF / torch caches inside ~/openram)
export PYTHONPATH=. HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
s=scripts/parity/lingbot_va_train.py
run() { torchrun --nproc-per-node 2 --master-port $((29700 + RANDOM % 200)) $s "$@"; }
mkdir -p "$dir"
[ -s "$dir/samples.pt" ] || python $s data --out "$dir/samples.pt" --steps "$steps" --world 2 || exit 1
[ -s "$dir/ref/rank1.jsonl" ] || run ref --samples "$dir/samples.pt" --out "$dir/ref" --steps "$steps" > "$dir/ref.log" 2>&1
[ -s "$dir/ours/rank1.jsonl" ] || run ours --samples "$dir/samples.pt" --out "$dir/ours" --steps "$steps" > "$dir/ours.log" 2>&1
python $s compare "$dir/ref" "$dir/ours" | tee "$dir/compare.txt"
