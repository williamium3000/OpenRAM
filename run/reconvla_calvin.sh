#!/usr/bin/env bash
# ReconVLA on CALVIN ABC->D: fine-tune the released pretrain checkpoint with recipes/reconvla_calvin.py (2 epochs),
# then evaluate the final policy on env D with ReconVLA's protocol (500 chains, 500 steps per subtask). From the
# repository root, with data/, models/ and third_party/ReconVLA prepared (README, "ReconVLA"):
#   NGPU=8 SIM_PYTHON=<CALVIN env>/bin/python bash run/reconvla_calvin.sh [exp [key=value ...]]
# key=value: recipe arguments (e.g. data_dir=... save_every=1000).
set -euo pipefail
EXP=${1:-reconvla_calvin}
torchrun --nproc-per-node "${NGPU:-8}" -m openram.trainer recipes/reconvla_calvin.py output_dir="runs/$EXP" "${@:2}"
POLICY=$(ls -d "runs/$EXP"/policy/step_* | tail -1)
python scripts/eval_calvin.py --policy "$POLICY" --run-dir "runs/$EXP/eval"
