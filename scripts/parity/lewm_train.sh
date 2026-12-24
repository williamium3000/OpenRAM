#!/usr/bin/env bash
# LeWM training-step parity on one GPU (docs/models/lewm.md "Parity"), from ~/openram/repo:
#   bash scripts/parity/lewm_train.sh <gpu> <out_dir> <model_dir (a converted checkpoint: config + stats)> \
#     [steps=5] [deterministic=1] [data=pusht (le-wm's config/train/data: pusht | tworoom | dmc | ogb)]
# le-wm's train.py twice (run b from run a's init and RNG state: is it reproducible?) for <steps> optimizer steps, recorded by lewm_ref.py; our
# trainer on run a's init / batches / RNG state; compare.
set -euxo pipefail
GPU=$1 OUT=$2 MODEL=$3 STEPS=${4:-5} DET=${5:-1} DATA=${6:-pusht}
declare -A H5=([pusht]=pusht_expert_train [tworoom]=tworoom [dmc]=reacher [ogb]=ogbench/cube_single_expert)
export CUDA_VISIBLE_DEVICES=$GPU STABLEWM_HOME=$HOME/openram/data/lewm HF_HUB_OFFLINE=1 PYTHONPATH=$PWD
export DETERMINISTIC=$DET CUBLAS_WORKSPACE_CONFIG=:4096:8 MASTER_PORT=$((29533 + ${GPU%%,*}))  # one per GPU: parallel runs
PY=$HOME/openram/envs/lewm_ref/bin/python
rm -rf "$OUT/ref_a" "$OUT/ref_b" "$OUT/ours"  # fresh: a stale record would pass, our trainer would resume
mkdir -p "$OUT/ref_a" "$OUT/ref_b" "$OUT/ours"
# the reference run stops by raising SystemExit once the steps are recorded (its exit status is not meaningful)
$PY scripts/parity/lewm_ref.py train "$DATA" "$STEPS" "$OUT/ref_a" || test -f "$OUT/ref_a/ref_train.pt"
REF_INIT=$OUT/ref_a/ref_train.pt $PY scripts/parity/lewm_ref.py train "$DATA" "$STEPS" "$OUT/ref_b" \
  || test -f "$OUT/ref_b/ref_train.pt"
$PY scripts/parity/lewm_train.py ours "$OUT/ref_a/ref_train.pt" "$MODEL" "$STABLEWM_HOME/${H5[$DATA]}.h5" "$OUT/ours"
$PY scripts/parity/lewm_train.py compare "$OUT/ref_a/ref_train.pt" "$OUT/ref_b/ref_train.pt" | tee "$OUT/ref_a_vs_b.jsonl"
$PY scripts/parity/lewm_train.py compare "$OUT/ref_a/ref_train.pt" "$OUT/ours/ours_train.pt" | tee "$OUT/ours_vs_ref.jsonl"
echo PARITY_DONE
