#!/usr/bin/env bash
# FastWAM (optional IDM) on LIBERO: train recipes/fast_wam_libero.py from Wan2.2-TI2V-5B, then evaluate the final
# policy on the four LIBERO suites (2000 episodes; first-frame mode, sigma_shift 1.0). From the repository root, with
# data/ and models/ prepared (README, "FastWAM / ImageWAM"):
#   NGPU=8 SIM_PYTHON=<LIBERO env>/bin/python bash run/fast_wam_libero.sh [exp [key=value ...]]
# key=value: recipe arguments (e.g. data_dir=... save_every=1000).
set -euo pipefail
EXP=${1:-fast_wam_libero}
torchrun --nproc-per-node "${NGPU:-8}" -m openram.trainer recipes/fast_wam_libero.py output_dir="runs/$EXP" "${@:2}"
POLICY=$(ls -d "runs/$EXP"/policy/step_* | tail -1)
python scripts/eval_libero.py --model fast_wam --sigma-shift 1.0 --ckpt "$POLICY" --run-dir "runs/$EXP/eval"
