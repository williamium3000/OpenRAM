#!/usr/bin/env bash
# Multi-GPU training parity (scripts/parity/reconvla_train_multi.py) on N GPUs: ref, ours, ours again, ref again (the
# repeats measure each side's run-to-run noise), then the comparisons. <data> = a reconvla_ref_data.sh output dir.
#   scripts/run.sh <host> reconvla_multi CUDA_VISIBLE_DEVICES=1,2 bash scripts/parity/reconvla_train_multi.sh <data> 2 [layers]
set -euxo pipefail
D=$1
N=$2
L=${3:-28}
S=scripts/parity/reconvla_train_multi.py
# DeepSpeed's import-time nvcc check without a CUDA toolkit (scripts/setup_reconvla_ref.sh)
[ -d /usr/local/cuda ] || export CUDA_HOME=$HOME/openram/cache/cuda_nvcc_12.1
ref() { PYTHONPATH=$HOME/openram/third_party/ReconVLA/reconvla \
  "$HOME/openram/envs/reconvla_ref/bin/torchrun" --nproc-per-node "$N" --master-port 29541 $S ref "$D" "$1" "$L"; }
ours() { torchrun --nproc-per-node "$N" --master-port 29542 $S ours "$D" "$1" "$L"; }
ref "ref${L}l${N}g_a"
ours "ours${L}l${N}g_a"
ours "ours${L}l${N}g_b"
ref "ref${L}l${N}g_b"
for pair in "ref${L}l${N}g_a ours${L}l${N}g_a" "ref${L}l${N}g_a ref${L}l${N}g_b" "ours${L}l${N}g_a ours${L}l${N}g_b" "ref${L}l${N}g_b ours${L}l${N}g_b"; do
  echo "== $pair"
  python $S compare "$D" $pair
done
echo MULTI_DONE
