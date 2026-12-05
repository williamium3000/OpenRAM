#!/usr/bin/env bash
# StarVLA closed-loop parity, reference side (scripts/parity/starvla_closed_loop.py): the recording server (envs/starvla_ref)
# driven by StarVLA's unchanged LIBERO client (envs/starvla_libero), one client process per suite, EGL without MSAA.
# Writes <dir>/{ref_calls/,ref_<suite>.log,ref_server.log,ref_videos/}. STARVLA_SERVE_ARGS: extra server flags
# (WanOFT: --no-offload). Ours runs separately, e.g.:
#   CUDA_VISIBLE_DEVICES=7 bash scripts/parity/starvla_closed_loop.sh ~/openram/runs/starvla_cl 2 5695 libero_spatial
#   CUDA_VISIBLE_DEVICES=7 OPENRAM_ROOT=~/openram PYTHONPATH=.:scripts/parity/no_msaa ~/openram/envs/starvla_parity/bin/python \
#       scripts/parity/starvla_closed_loop.py ours --out ~/openram/runs/starvla_cl/ours.pt --num-trials 2 --suites libero_spatial
set -euo pipefail
mkdir -p "$1"; dir=$(cd "$1" && pwd); trials=$2; port=$3; shift 3
suites=${*:-libero_spatial libero_object libero_goal libero_10}
OPENRAM=$HOME/openram
CLIENT=$OPENRAM/third_party/starVLA/f18fbc2  # every run's LIBERO client (the .py: STARVLA_REF / RUN / BASE pick the server)
NO_MSAA=$OPENRAM/repo/scripts/parity/no_msaa
CKPT=$(ls "$OPENRAM"/models/StarVLA/"${STARVLA_RUN:-Qwen3-VL-OFT-LIBERO-4in1}"/checkpoints/steps_*_pytorch_model.pt)
export HF_HUB_OFFLINE=1 HF_HOME=$dir/hf_home
"$OPENRAM/envs/starvla_ref/bin/python" "$OPENRAM/repo/scripts/parity/starvla_closed_loop.py" serve "$dir" --port "$port" \
  ${STARVLA_SERVE_ARGS:-} > "$dir/ref_server.log" 2>&1 &
server=$!
trap 'kill $server' EXIT  # the server started above, by its PID
until grep -q "server listening" "$dir/ref_server.log"; do kill -0 $server; sleep 5; done
cd "$CLIENT"
for suite in $suites; do
  PYTHONPATH=$NO_MSAA:$CLIENT "$OPENRAM/envs/starvla_libero/bin/sim-python" examples/LIBERO/eval_files/eval_libero.py \
    --args.pretrained-path "$CKPT" --args.host 127.0.0.1 --args.port "$port" --args.task-suite-name "$suite" \
    --args.num-trials-per-task "$trials" --args.video-out-path "$dir/ref_videos/$suite" > "$dir/ref_$suite.log" 2>&1
done
echo REF_DONE
