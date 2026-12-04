#!/usr/bin/env bash
# SmolVLA on LIBERO (4 suites jointly): train recipes/smolvla_libero.py (lerobot v0.4.0's SmolVLA config; 100,000 x 64
# on one GPU: lerobot's LIBERO example, the release's own steps and batch are not published), then evaluate the final
# policy with LeRobot v0.4.0's LIBERO eval (`--preset lerobot`, 10 trials per task as docs/models/smolvla.md, the 4
# suites on the same GPU; its `results.json` has the average); the policy side in envs/smolvla_ref. From the repository root, in the openram env; outputs in
# $RUNS/<exp> (default runs/):
#   bash run/smolvla_libero.sh [exp [key=value ...]]
# key=value: recipe arguments (e.g. data_dir=... save_every=1000).
set -euo pipefail
EXP=${1:-smolvla_libero}
OUT=${RUNS:-runs}/$EXP
export PYTHONPATH=.  # (the eval runs in a reference env without openram installed)
torchrun --standalone --nproc-per-node 1 -m openram.trainer recipes/smolvla_libero.py output_dir="$OUT" "${@:2}"
POLICY=$(ls -d "$OUT"/policy/step_* | tail -1)
"$HOME/openram/envs/smolvla_ref/bin/python" scripts/eval_libero.py --model smolvla --preset lerobot --ckpt "$POLICY" \
  --num-trials 10 --run-dir "$OUT/eval/$(basename "$POLICY")"
