#!/usr/bin/env bash
# Closed-loop LIBERO with the pi0.5 reference, by openpi's own eval (docs/models/pi05.md, "Evaluation (LIBERO)"):
# scripts/serve_policy.py (envs/pi05_ref) serving pi05_libero over a websocket and examples/libero/main.py
# (envs/pi05_libero, one process per suite, as its README runs it). Envs and weights: scripts/setup_pi05_ref.sh.
# <backend>: jax (released checkpoint) or pytorch (its openpi conversion). Writes <out>/{server.log,<suite>.log,videos/,
# results.json}. One GPU (CUDA_VISIBLE_DEVICES, set by the caller) runs the model and the EGL rendering.
#   scripts/run.sh <host> pi05_smoke_jax env CUDA_VISIBLE_DEVICES=2 bash scripts/pi05_ref_libero.sh jax 8766 5 ../runs/pi05_smoke_jax
set -euo pipefail
backend=$1; port=$2; trials=$3; shift 3
mkdir -p "$1"; out=$(cd "$1" && pwd); shift
suites=${*:-libero_spatial libero_object libero_goal libero_10}
OPENRAM=$HOME/openram
O=$OPENRAM/third_party/openpi
ckpt=$OPENRAM/models/openpi-assets/checkpoints/pi05_libero
[ "$backend" = pytorch ] && ckpt=${ckpt}_pytorch
# Caches inside ~/openram; JAX must not preallocate 75% of a shared GPU.
export OPENPI_DATA_HOME=$OPENRAM/models XLA_PYTHON_CLIENT_PREALLOCATE=false CUDA_CACHE_PATH=$OPENRAM/cache/nv
export TORCHINDUCTOR_CACHE_DIR=$OPENRAM/cache/inductor TRITON_CACHE_DIR=$OPENRAM/cache/triton XDG_CACHE_HOME=$OPENRAM/cache
unset LD_LIBRARY_PATH  # run.sh activates envs/openram; each env here brings its own libraries
cd "$O"
"$OPENRAM/envs/pi05_ref/bin/python" scripts/serve_policy.py --port "$port" policy:checkpoint --policy.config pi05_libero \
  --policy.dir "$ckpt" > "$out/server.log" 2>&1 &
server=$!
trap 'kill $server' EXIT  # the server started above, by its PID
for suite in $suites; do
  "$OPENRAM/envs/pi05_libero/bin/sim-python" examples/libero/main.py --args.host 127.0.0.1 --args.port "$port" \
    --args.task-suite-name "$suite" --args.num-trials-per-task "$trials" --args.video-out-path "$out/videos/$suite" \
    > "$out/$suite.log" 2>&1
done
# Per suite: episodes / successes from main.py's per-episode "Success: <bool>" log lines.
"$OPENRAM/envs/pi05_ref/bin/python" - "$out" $suites <<'EOF'
import json, re, sys
from pathlib import Path
out, suites = Path(sys.argv[1]), sys.argv[2:]
res = {}
for s in suites:
    ok = re.findall(r"Success: (True|False)", (out / f"{s}.log").read_text())
    res[s] = {"episodes": len(ok), "successes": ok.count("True"), "rate": round(100 * ok.count("True") / max(len(ok), 1), 1)}
res["average"] = round(sum(r["rate"] for r in res.values()) / len(suites), 2)
(out / "results.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res))
EOF
