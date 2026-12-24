#!/usr/bin/env bash
# SimVLA on LIBERO (the 4 suites + libero_90): train recipes/simvla_libero.py (SimVLA's large recipe: 4 GPUs x 64,
# 200,000 steps), then evaluate the step-150,000 export (the release's step) and the final one with SimVLA's LIBERO eval
# (`--preset simvla`), one suite per GPU on the first four of CUDA_VISIBLE_DEVICES (default 0,1,2,3); the policy side in
# envs/simvla_ref. From the repository root, in the openram env; outputs in $RUNS/<exp> (default runs/):
#   NGPU=4 bash run/simvla_libero.sh [exp [key=value ...]]
# key=value: recipe arguments (e.g. data_dir=... save_every=1000).
set -euo pipefail
EXP=${1:-simvla_libero}
OUT=${RUNS:-runs}/$EXP
export PYTHONPATH=.  # (the eval runs in a reference env without openram installed)
torchrun --standalone --nproc-per-node "${NGPU:-4}" -m openram.trainer recipes/simvla_libero.py output_dir="$OUT" "${@:2}"
LAST=$(ls -d "$OUT"/policy/step_* | tail -1)
for POLICY in $(ls -d "$OUT/policy/step_150000" 2>/dev/null | grep -vx "$LAST") "$LAST"; do
  EVAL=$OUT/eval/$(basename "$POLICY")
  CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3} bash scripts/eval_libero_split.sh "$EVAL" \
    "$HOME/openram/envs/simvla_ref/bin/python" --model simvla --preset simvla --ckpt "$POLICY"
  python - "$EVAL" <<'PY'
import json, pathlib, sys
suites = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
rates = [json.loads((pathlib.Path(sys.argv[1]) / s / "results.json").read_text())["average"] for s in suites]
print(sys.argv[1], "LIBERO average", sum(rates) / len(rates), dict(zip(suites, rates)))
PY
done
