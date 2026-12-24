#!/usr/bin/env bash
# StarVLA QwenOFT on LIBERO: train recipes/starvla_libero.py (the released Qwen3-VL-OFT-LIBERO-4in1 run's recipe, 80k
# steps, a policy export every 10k), then evaluate the step-50,000 export (the release's step) and the final one on the
# four LIBERO suites with StarVLA's protocol (openpi's env side, replan 8; 2000 episodes each). From the repository
# root, in the StarVLA env (its torch 2.6 stack; openram from this checkout); outputs in $RUNS/<exp> (default runs/):
#   NGPU=8 bash run/starvla_libero.sh [exp [key=value ...]]
# key=value: recipe arguments (e.g. data_dir=... save_every=1000).
set -euo pipefail
EXP=${1:-starvla_libero}
OUT=${RUNS:-runs}/$EXP
export PYTHONPATH=.
torchrun --standalone --nproc-per-node "${NGPU:-8}" -m openram.trainer recipes/starvla_libero.py output_dir="$OUT" "${@:2}"
LAST=$(ls -d "$OUT"/policy/step_* | tail -1)
for POLICY in $(ls -d "$OUT/policy/step_050000" 2>/dev/null | grep -vx "$LAST") "$LAST"; do
  python scripts/eval_libero.py --model starvla --preset openpi --ckpt "$POLICY" \
    --run-dir "$OUT/eval/$(basename "$POLICY")"
done
