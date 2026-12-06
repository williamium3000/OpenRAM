#!/usr/bin/env bash
# LingBot-VA on LIBERO-Long: train recipes/lingbot_va_libero.py (the released post-training recipe: 5000 steps of a
# global 80 episode segments from lingbot-va-base), then evaluate the final policy on LIBERO-Long with the reference's
# protocol (`--preset lingbot`: 10 tasks x 50 episodes, ~15 A100-hours). From the repository root, in the LingBot-VA
# env (envs/lingbot_ref: its torch build; openram from this checkout); outputs in $RUNS/<exp> (default runs/):
#   NGPU=8 bash run/lingbot_va_libero.sh [exp [key=value ...]]
# key=value: recipe arguments (e.g. data_dir=... max_steps=300 layers=10 for a smoke run).
set -euo pipefail
EXP=${1:-lingbot_va_libero}
OUT=${RUNS:-runs}/$EXP
export PYTHONPATH=.
torchrun --standalone --nproc-per-node "${NGPU:-8}" -m openram.trainer recipes/lingbot_va_libero.py output_dir="$OUT" \
  "${@:2}"
POLICY=$(ls -d "$OUT"/policy/step_* | tail -1)
python scripts/eval_libero.py --model lingbot_va --preset lingbot --suites libero_10 --ckpt "$POLICY" \
  --run-dir "$OUT/eval/$(basename "$POLICY")"
