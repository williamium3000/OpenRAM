#!/usr/bin/env bash
# LeWM on PushT: train recipes/lewm.py on one GPU (le-wm's recipe), then plan with every epoch's export on le-wm's
# protocol (50 episodes, goal 25 steps ahead, budget 50; openram.eval.lewm in the reference env). From the repository
# root, in the openram env; outputs in $RUNS/<exp> (default runs/):
#   CUDA_VISIBLE_DEVICES=0 bash run/lewm_pusht.sh [exp [key=value ...]]
# key=value: recipe arguments (e.g. epochs=10 num_workers=16).
set -euo pipefail
EXP=${1:-lewm_pusht}
OUT=${RUNS:-runs}/$EXP
torchrun --standalone --nproc-per-node 1 -m openram.trainer recipes/lewm.py output_dir="$OUT" env=pusht "${@:2}"
for policy in "$OUT"/policy/step_*; do
  STABLEWM_HOME=${STABLEWM_HOME:-$HOME/openram/data/lewm} PYTHONPATH=$PWD "$HOME/openram/envs/lewm_ref/bin/python" \
    scripts/eval_lewm.py "$policy" pusht "$OUT/eval/$(basename "$policy")"
done
