#!/usr/bin/env bash
# SmolVLA on LIBERO (4 suites jointly): train recipes/smolvla_libero.py on one GPU (LeRobot v0.4.0's SmolVLA config,
# 100,000 x 64: LeRobot's LIBERO example; the release's own steps and batch are not published), then evaluate the final
# policy with LeRobot v0.4.0's LIBERO protocol (`--preset lerobot`, 10 trials per task). The eval runs entirely in the
# LeRobot env (policy and simulator, openram from the repository root), as LeRobot's own eval. From the repository root,
# with data/ and models/ prepared (README, "SmolVLA"):
#   SIM_PYTHON=<LeRobot env>/bin/python bash run/smolvla_libero.sh [exp [key=value ...]]
# key=value: recipe arguments (e.g. data_dir=... save_every=1000).
set -euo pipefail
EXP=${1:-smolvla_libero}
torchrun --standalone --nproc-per-node 1 -m openram.trainer recipes/smolvla_libero.py output_dir="runs/$EXP" "${@:2}"
POLICY=$(ls -d "runs/$EXP"/policy/step_* | tail -1)
PYTHONPATH=. "$SIM_PYTHON" scripts/eval_libero.py --model smolvla --preset lerobot --ckpt "$POLICY" --num-trials 10 \
  --run-dir "runs/$EXP/eval"
