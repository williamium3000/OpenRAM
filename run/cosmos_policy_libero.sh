#!/usr/bin/env bash
# Cosmos Policy on LIBERO: train recipes/cosmos_policy_libero.py (cosmos_predict2_2b_480p_libero: 40,000 steps of a
# global 1,920 from the base Cosmos-Predict2-2B DiT), then evaluate the final policy on the four suites with the
# reference's protocol (`--preset cosmos`, 50 trials per task) for each of its LIBERO.md seeds 195 / 196 / 197.
# Training and policy in envs/cosmos_parity (the reference's torch / torchvision / Pillow; TE's Adam update is JIT-built
# with nvcc), the simulator in envs/cosmos_ref. From the repository root; outputs in $RUNS/<exp> (default runs/):
#   NGPU=8 bash run/cosmos_policy_libero.sh [exp [key=value ...]]
# key=value: recipe arguments (e.g. init=.../cosmos_convert/policy global_batch=16 micro_batch=2 total_steps=50 for a
# smoke run from the release).
set -euo pipefail
EXP=${1:-cosmos_policy_libero}
OUT=${RUNS:-runs}/$EXP
ENV=$HOME/openram/envs/cosmos_parity
export PYTHONPATH=. HF_HUB_OFFLINE=1 OPENRAM_ROOT=${OPENRAM_ROOT:-$HOME/openram} TORCH_CUDA_ARCH_LIST=8.0
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-12.8} TORCH_EXTENSIONS_DIR=$HOME/openram/cache/torch_extensions
export PATH=$ENV/bin:$CUDA_HOME/bin:$PATH
torchrun --standalone --nproc-per-node "${NGPU:-8}" -m openram.trainer recipes/cosmos_policy_libero.py \
  output_dir="$OUT" "${@:2}"
POLICY=$(ls -d "$OUT"/policy/step_* | tail -1)
for SEED in 195 196 197; do
  python scripts/eval_libero.py --model cosmos_policy --preset cosmos --seed "$SEED" --ckpt "$POLICY" \
    --run-dir "$OUT/eval/$(basename "$POLICY")/seed$SEED"
done
