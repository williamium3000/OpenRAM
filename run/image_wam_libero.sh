#!/usr/bin/env bash
# ImageWAM (FLUX.2 [klein] 4B) on LIBERO: train recipes/image_wam_libero.py, then evaluate the final policy on the four
# LIBERO suites with ImageWAM's documented protocol (replan 12, 2000 episodes). From the repository root, with data/
# and models/ prepared (README, "FastWAM / ImageWAM"):
#   NGPU=8 SIM_PYTHON=<LIBERO env>/bin/python bash run/image_wam_libero.sh [exp [key=value ...]]
# key=value: recipe arguments (e.g. data_dir=... save_every=1000).
set -euo pipefail
EXP=${1:-image_wam_libero}
torchrun --nproc-per-node "${NGPU:-8}" -m openram.trainer recipes/image_wam_libero.py output_dir="runs/$EXP" "${@:2}"
POLICY=$(ls -d "runs/$EXP"/policy/step_* | tail -1)
python scripts/eval_libero.py --model image_wam --replan-steps 12 --ckpt "$POLICY" --run-dir "runs/$EXP/eval"
