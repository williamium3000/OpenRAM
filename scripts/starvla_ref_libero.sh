#!/usr/bin/env bash
# StarVLA reference LIBERO eval (docs/models/starvla.md), as their examples/LIBERO README: the policy server
# (envs/starvla_ref, `server_policy.py --use_bf16`) and the LIBERO client (envs/starvla_libero, `eval_libero.py`) at the
# checkpoint's code commit, on the GPU in CUDA_VISIBLE_DEVICES (set by the caller).
#   bash scripts/starvla_ref_libero.sh <commit7> <checkpoint repo dir> <suite> <trials per task> <out dir> [port]
# e.g. bash scripts/starvla_ref_libero.sh f18fbc2 ~/openram/models/StarVLA/Qwen3-VL-OFT-LIBERO-4in1 libero_spatial \
#        2 ~/openram/runs/starvla_ref_smoke
# The checkpoint configs name their base VLM as playground/Pretrained_models/<name> relative to the code dir, so
# that directory links to our models. Videos and the client log land in <out dir>; the server log in <out dir>/server.log.
set -euo pipefail
OPENRAM=$HOME/openram
code=$OPENRAM/third_party/starVLA/$1
ckpt=$(ls "$2"/checkpoints/steps_*_pytorch_model.pt)
suite=$3 trials=$4 out=$5 port=${6:-5694}
mkdir -p "$out" "$code/playground/Pretrained_models"
for m in Qwen/Qwen3-VL-4B-Instruct Qwen/Qwen2.5-VL-3B-Instruct StarVLA/Qwen2.5-VL-3B-Instruct-Action; do
  ln -sfn "$OPENRAM/models/$m" "$code/playground/Pretrained_models/${m#*/}"
done
cd "$code"
export PYTHONPATH=$code HF_HUB_OFFLINE=1
"$OPENRAM/envs/starvla_ref/bin/python" deployment/model_server/server_policy.py --ckpt_path "$ckpt" --port "$port" \
  --use_bf16 > "$out/server.log" 2>&1 &
server=$!
trap 'kill $server 2>/dev/null || true' EXIT
until grep -q "server running" "$out/server.log"; do
  kill -0 $server 2>/dev/null || { tail -20 "$out/server.log"; exit 1; }
  sleep 5
done
"$OPENRAM/envs/starvla_libero/bin/sim-python" examples/LIBERO/eval_files/eval_libero.py --args.pretrained-path "$ckpt" \
  --args.host 127.0.0.1 --args.port "$port" --args.task-suite-name "$suite" --args.num-trials-per-task "$trials" \
  --args.video-out-path "$out/$suite" 2>&1 | tee "$out/$suite.log"
grep "Total success rate" "$out/$suite.log"
