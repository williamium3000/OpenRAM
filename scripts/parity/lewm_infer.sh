#!/usr/bin/env bash
# LeWM inference parity on one GPU (docs/models/lewm.md "Parity"), from ~/openram/repo:
#   bash scripts/parity/lewm_infer.sh <gpu> <out_dir> [env=pusht [eval_dataset]]
# eval_dataset: le-wm's `eval.dataset_name` override (reacher: `reacher`, its training set: the HF release lacks
# `dmc/reacher_random`; user decision 2026-11-30).
# 1. both checkpoints from the HF release (the reference's README conversion; ours via convert_lewm_checkpoint);
# 2. the reference's own eval.py twice (runs a, b: is it reproducible?), recorded by lewm_ref.py;
# 3. our network / CEM on the reference's recorded plans, in the reference env and in the openram env;
# 4. our closed-loop eval (openram.eval.lewm, the same World / envs / episodes), compared step by step with run a.
# MuJoCo (Reacher's dm_control, Cube's ogbench) renders without MSAA (scripts/parity/no_msaa): with it one Reacher
# state drawn 20 times gave 10 distinct frames (+-1), and the reference did not reproduce itself. RESET_SEED: the
# envs' first resets seeded alike on both sides (scripts/parity/lewm.py seed_resets).
set -euxo pipefail
GPU=$1 OUT=$2 ENV=${3:-pusht} EVAL_DATASET=${4:-}
declare -A HF=([pusht]=lewm-pusht [tworoom]=lewm-tworooms [reacher]=lewm-reacher [cube]=lewm-cube)
declare -A DATA=([pusht]=pusht_expert_train [tworoom]=tworoom [reacher]=reacher [cube]=ogbench/cube_single_expert)
export CUDA_VISIBLE_DEVICES=$GPU STABLEWM_HOME=$HOME/openram/data/lewm MUJOCO_GL=egl HF_HUB_OFFLINE=1 PYTHONPATH=$PWD:$PWD/scripts/parity/no_msaa \
  RESET_SEED=${RESET_SEED:-1000}
PY=$HOME/openram/envs/lewm_ref/bin/sim-python  # EGL for Reacher / Cube (scripts/setup_lewm_ref.sh)
M=$HOME/openram/models/quentinll/${HF[$ENV]}
mkdir -p "$OUT"
$PY scripts/parity/lewm_ref.py convert "$M" "$OUT/ref_ckpt/$ENV/lewm"
$PY -m openram.models.lewm.convert_lewm_checkpoint "$M" "$STABLEWM_HOME/${DATA[$ENV]}.h5" "$OUT/ours_ckpt"
for run in a b; do
  mkdir -p "$OUT/ref_$run"
  $PY scripts/parity/lewm_ref.py eval "$ENV" "$OUT/ref_ckpt/$ENV/lewm" "$OUT/ref_$run" $EVAL_DATASET
done
$PY scripts/parity/lewm.py compare "$OUT/ref_a/ref.pt" "$OUT/ref_b/ref.pt" | tee "$OUT/ref_a_vs_b.json"
$PY scripts/parity/lewm.py infer "$OUT/ref_a/ref.pt" "$OUT/ours_ckpt" | tee "$OUT/infer_lewm_ref_env.txt"
"$HOME/openram/envs/openram/bin/python" scripts/parity/lewm.py infer "$OUT/ref_a/ref.pt" "$OUT/ours_ckpt" \
  | tee "$OUT/infer_openram_env.txt"
$PY scripts/parity/lewm.py closed "$ENV" "$OUT/ours_ckpt" "$OUT/ours" $EVAL_DATASET
$PY scripts/parity/lewm.py compare "$OUT/ref_a/ref.pt" "$OUT/ours/ours.pt" | tee "$OUT/closed_loop.json"
echo PARITY_DONE
