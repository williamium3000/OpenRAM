#!/usr/bin/env bash
# One LIBERO suite per visible GPU: scripts/eval_libero.py once per suite, in parallel, each on its own GPU of
# CUDA_VISIBLE_DEVICES (one GPU per suite, in order), into <run_dir>/<suite>. Exits non-zero if any suite failed.
#   CUDA_VISIBLE_DEVICES=4,5,6,7 scripts/eval_libero_split.sh <run_dir> <python> <eval_libero.py args except
#   --run-dir / --suites>
set -uo pipefail
run_dir=$1; py=$2; shift 2
IFS=, read -ra gpus <<< "$CUDA_VISIBLE_DEVICES"
suites=(libero_spatial libero_object libero_goal libero_10)
[ "${#gpus[@]}" -ge "${#suites[@]}" ] || { echo "need ${#suites[@]} GPUs, got $CUDA_VISIBLE_DEVICES"; exit 1; }
pids=()
for i in "${!suites[@]}"; do
  s=${suites[$i]}; mkdir -p "$run_dir/$s"
  CUDA_VISIBLE_DEVICES=${gpus[$i]} "$py" scripts/eval_libero.py "$@" --suites "$s" --run-dir "$run_dir/$s" \
    > "$run_dir/$s/eval.log" 2>&1 &
  pids+=($!)
done
rc=0
for p in "${pids[@]}"; do wait "$p" || rc=1; done
exit $rc
