#!/usr/bin/env bash
# SimVLA on LIBERO: train recipes/simvla_libero.py (SimVLA's large recipe: 4 GPUs x 64, 200,000 steps, on the 4 suites
# + libero_90), then evaluate the step-150,000 export (the released checkpoint's step) and the final one with SimVLA's
# LIBERO protocol (`--preset simvla`, 2000 episodes each). From the repository root, with data/ and models/ prepared
# (README, "SimVLA"):
#   NGPU=4 SIM_PYTHON=<openpi LIBERO env>/bin/python bash run/simvla_libero.sh [exp [key=value ...]]
# key=value: recipe arguments (e.g. data_dir=... save_every=1000).
set -euo pipefail
EXP=${1:-simvla_libero}
torchrun --standalone --nproc-per-node "${NGPU:-4}" -m openram.trainer recipes/simvla_libero.py output_dir="runs/$EXP" \
  "${@:2}"
LAST=$(ls -d "runs/$EXP"/policy/step_* | tail -1)
for POLICY in $(ls -d "runs/$EXP/policy/step_150000" 2>/dev/null | grep -vx "$LAST") "$LAST"; do
  python scripts/eval_libero.py --model simvla --preset simvla --ckpt "$POLICY" \
    --run-dir "runs/$EXP/eval/$(basename "$POLICY")"
done
