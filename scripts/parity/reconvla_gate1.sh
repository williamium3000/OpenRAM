#!/usr/bin/env bash
# Gate 1 of the fine-tune queue (scripts/reconvla_queue.sh), on 2 GPUs of any server with the parity setup
# (scripts/copy_reconvla_parity.sh): the reference and ours (seed_per_rank=False) once more, 10 steps each, then
# `reconvla_train_multi.py gate` against the step records of the runs in docs/models/reconvla.md (ours28l2g_a,
# ref28l2g_a). Prints GATE_PASS / GATE_FAIL.
#   scripts/run.sh <host> reconvla_gate1 bash scripts/wait_gpu.sh 2 1000 bash scripts/parity/reconvla_gate1.sh
set -euxo pipefail
D=$HOME/openram/runs/reconvla_data_parity/ref
S=scripts/parity/reconvla_train_multi.py
[ -d /usr/local/cuda ] || export CUDA_HOME=$HOME/openram/cache/cuda_nvcc_12.1  # DeepSpeed's import check
PYTHONPATH=$HOME/openram/third_party/ReconVLA/reconvla \
  "$HOME/openram/envs/reconvla_ref/bin/torchrun" --nproc-per-node 2 --master-port 29541 $S ref "$D" ref28l2g_g
torchrun --nproc-per-node 2 --master-port 29542 $S ours "$D" ours28l2g_g
python $S gate "$D" ours28l2g_g ref28l2g_g ours28l2g_a ref28l2g_a
