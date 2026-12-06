#!/usr/bin/env bash
# Cosmos Policy training parity through our trainer on N GPUs (scripts/parity/cosmos_policy_train_multi.py): batches,
# the reference's steps (envs/cosmos_ref), ours (envs/cosmos_parity), compare (<dir>/compare.txt). Needs nvcc
# (CUDA_HOME) and ninja for `te_adam`. From ~/openram/repo, CUDA_VISIBLE_DEVICES set to N GPUs:
#   bash scripts/parity/cosmos_policy_train_multi.sh <dir> <N>
set -uo pipefail
dir=$(mkdir -p "$1" && cd "$1" && pwd); n=$2
O=$HOME/openram
REF=$O/third_party/cosmos-policy/18a2acc
S=$O/repo/scripts/parity/cosmos_policy_train_multi.py
export HF_HUB_OFFLINE=1 OPENRAM_ROOT=$O CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-12.8} TORCH_CUDA_ARCH_LIST=8.0
export PATH=$CUDA_HOME/bin:$PATH TORCH_EXTENSIONS_DIR=$O/cache/torch_extensions XDG_CACHE_HOME=$O/cache
run() { PATH=$O/envs/$1/bin:$PATH "$O/envs/$1/bin/torchrun" --nproc-per-node "$n" --master-port $((29700 + RANDOM % 200)) "$S" "${@:2}"; }
mkdir -p "$dir/ref" "$dir/ours"
[ -s "$dir/batches.pt" ] || (cd "$REF" && "$O/envs/cosmos_ref/bin/python" "$S" data "$dir/batches.pt" $((3 * n))) || exit 1
[ -s "$dir/ref/ref_rank0.pt" ] || (cd "$REF" && run cosmos_ref ref "$dir/batches.pt" "$dir/ref") > "$dir/ref.log" 2>&1 || exit 1
[ -s "$dir/ours/ours_rank0.pt" ] || (cd "$O/repo" && PYTHONPATH=. run cosmos_parity ours "$dir/batches.pt" "$dir/ours" \
  "$O/runs/cosmos_convert/policy") > "$dir/ours.log" 2>&1 || exit 1
rm -rf "$dir/ours/ckpt" "$dir/ours/policy"  # (the run's exports: not needed)
cd "$O/repo" && PYTHONPATH=. "$O/envs/cosmos_parity/bin/python" "$S" compare "$dir/ref" "$dir/ours" | tee "$dir/compare.txt"
