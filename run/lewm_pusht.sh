#!/usr/bin/env bash
# LeWM on PushT: train recipes/lewm.py from scratch on one GPU (le-wm's recipe, the paper's 10 epochs), then plan with
# every epoch's export under le-wm's protocol (50 episodes, goal 25 steps ahead, budget 50). From the repository root,
# with data/lewm prepared (README, "LeWM"):
#   SIM_PYTHON=<LeWM env>/bin/python bash run/lewm_pusht.sh [exp [key=value ...]]
# key=value: recipe arguments (e.g. epochs=100 num_workers=6).
set -euo pipefail
EXP=${1:-lewm_pusht}
torchrun --standalone --nproc-per-node 1 -m openram.trainer recipes/lewm.py output_dir="runs/$EXP" env=pusht \
  epochs=10 num_workers=16 "${@:2}"
for POLICY in "runs/$EXP"/policy/step_*; do
  STABLEWM_HOME=data/lewm PYTHONPATH=. "$SIM_PYTHON" scripts/eval_lewm.py "$POLICY" pusht \
    "runs/$EXP/eval/$(basename "$POLICY")"
done
