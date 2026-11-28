#!/usr/bin/env bash
# π0.5 on LIBERO: fine-tune openpi's pi05_base with recipes/pi05_libero.py (openpi's pi05_libero config, 30k steps),
# then evaluate the exported EMA policy on the four LIBERO suites with openpi's protocol (2000 episodes). From the
# repository root, with data/ and models/ prepared (README, "π0.5"):
#   NGPU=8 SIM_PYTHON=<LIBERO env>/bin/python bash run/pi05_libero.sh [exp [key=value ...]]
# key=value: recipe arguments (e.g. data_dir=... save_every=1000).
set -euo pipefail
EXP=${1:-pi05_libero}
torchrun --nproc-per-node "${NGPU:-8}" -m openram.trainer recipes/pi05_libero.py output_dir="runs/$EXP" "${@:2}"
POLICY=$(ls -d "runs/$EXP"/policy/step_* | tail -1)
python scripts/eval_libero.py --model pi05 --preset openpi --ckpt "$POLICY" --run-dir "runs/$EXP/eval"
