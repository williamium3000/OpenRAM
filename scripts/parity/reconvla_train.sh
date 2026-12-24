#!/usr/bin/env bash
# Step-1 training parity (scripts/parity/reconvla_train.py): the reference, then ours in the reconvla_parity env (same
# kernels as the reference) and in the openram env. <dir> = a scripts/parity/reconvla_ref_data.sh output dir.
#   scripts/run.sh <host> reconvla_train_step1 CUDA_VISIBLE_DEVICES=2 bash scripts/parity/reconvla_train.sh <dir>
set -euxo pipefail
D=$1
P=$HOME/openram/envs/reconvla_parity/bin/python
REF=$HOME/openram/third_party/ReconVLA/reconvla
PYTHONPATH=$REF:$PWD $P scripts/parity/reconvla_train.py ref --dir "$D/step1" --items "$D/ref/ref_items.pt"
PYTHONPATH=$PWD $P scripts/parity/reconvla_train.py ours --dir "$D/step1" --items "$D/ref/ref_items.pt"
PYTHONPATH=$PWD python scripts/parity/reconvla_train.py ours --dir "$D/step1" --items "$D/ref/ref_items.pt"
