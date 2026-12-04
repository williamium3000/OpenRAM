#!/usr/bin/env bash
# VLA-0 on LIBERO: train recipes/vla0_libero.py (the released checkpoint's recipe: global batch 64, 252,000 steps),
# then evaluate the final policy on the four LIBERO suites with VLA-0's protocol (`--preset vla0`: openpi's env side, a
# fresh env every 5 episodes; replan 1 with the policy's ensembling; 2000 episodes, ~300 A100-hours eager), one suite
# per GPU on the first four of CUDA_VISIBLE_DEVICES (default 0,1,2,3). From the repository root, in the openram env;
# outputs in $RUNS/<exp> (default runs/):
#   NGPU=8 bash run/vla0_libero.sh [exp [key=value ...]]
# key=value: recipe arguments (e.g. data_dir=... save_every=1000).
set -euo pipefail
EXP=${1:-vla0_libero}
OUT=${RUNS:-runs}/$EXP
torchrun --nproc-per-node "${NGPU:-8}" -m openram.trainer recipes/vla0_libero.py output_dir="$OUT" "${@:2}"
POLICY=$(ls -d "$OUT"/policy/step_* | tail -1)
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3} bash scripts/eval_libero_split.sh "$OUT/eval" python \
  --model vla0 --preset vla0 --ckpt "$POLICY"
python - "$OUT/eval" <<'PY'
import json, pathlib, sys
suites = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
rates = [json.loads((pathlib.Path(sys.argv[1]) / s / "results.json").read_text())["average"] for s in suites]
print("LIBERO average", sum(rates) / len(rates), dict(zip(suites, rates)))
PY
