#!/usr/bin/env bash
# GR00T N1.7 on one LIBERO suite: train recipes/gr00t_libero.py (Isaac-GR00T's README fine-tune: 20,000 steps x 640
# from nvidia/GR00T-N1.7-3B; NGPU GPUs, default 8 as theirs), then evaluate the final policy with GR00T's own eval
# (`scripts/eval_libero.py --model gr00t`: 5 batched envs, 20 episodes per task as their README's /200 tables; in
# envs/gr00t_ref). Both in envs/gr00t_ref (flash-attn, the kernels of the parity runs; torchcodec needs FFmpeg's shared
# libraries, here the openram env's). From the repository root; outputs in $RUNS/<exp> (default runs/):
#   NGPU=8 bash run/gr00t_libero.sh <suite> [exp [key=value ...]]
# key=value: recipe arguments (e.g. global_batch=64 total_steps=300 save_every=0).
set -euo pipefail
SUITE=$1
EXP=${2:-gr00t_$SUITE}
OUT=${RUNS:-runs}/$EXP
ENV=$HOME/openram/envs/gr00t_ref
export PYTHONPATH=. LD_LIBRARY_PATH=$HOME/openram/envs/openram/lib HF_HUB_OFFLINE=1
"$ENV/bin/torchrun" --standalone --nproc-per-node "${NGPU:-8}" -m openram.trainer recipes/gr00t_libero.py \
  output_dir="$OUT" suite="$SUITE" "${@:3}"
POLICY=$(ls -d "$OUT"/policy/step_* | tail -1)
"$ENV/bin/sim-python" scripts/eval_libero.py --model gr00t --ckpt "$POLICY" \
  --suites "$SUITE" --num-trials 20 --run-dir "$OUT/eval/$(basename "$POLICY")"
