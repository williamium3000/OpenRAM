#!/usr/bin/env bash
# VLA-JEPA closed-loop parity, reference side (scripts/parity/vla_jepa_closed_loop.py): the recording server
# (envs/vlajepa_ref) driven by VLA-JEPA's unchanged LIBERO client (envs/starvla_libero), one client process per
# suite, EGL without MSAA. Writes <dir>/{ref_run/,ref_calls/,ref_<suite>.log,ref_server.log,ref_videos/}. Ours runs
# separately, e.g.:
#   CUDA_VISIBLE_DEVICES=1 bash scripts/parity/vla_jepa_closed_loop.sh ~/openram/runs/vlajepa_cl 2 5697 libero_spatial
#   CUDA_VISIBLE_DEVICES=2 OPENRAM_ROOT=~/openram PYTHONPATH=.:scripts/parity/no_msaa \
#       ~/openram/envs/starvla_parity/bin/python scripts/parity/vla_jepa_closed_loop.py ours \
#       --out ~/openram/runs/vlajepa_cl/ours.pt --num-trials 2 --suites libero_spatial
set -euo pipefail
mkdir -p "$1"; dir=$(cd "$1" && pwd); trials=$2; port=$3; shift 3
suites=${*:-libero_spatial libero_object libero_goal libero_10}
OPENRAM=$HOME/openram
CLIENT=$OPENRAM/third_party/jepa/VLA-JEPA
NO_MSAA=$OPENRAM/repo/scripts/parity/no_msaa
export HF_HUB_OFFLINE=1 HF_HOME=$dir/hf_home
"$OPENRAM/envs/vlajepa_ref/bin/python" "$OPENRAM/repo/scripts/parity/vla_jepa_closed_loop.py" serve "$dir" \
  --port "$port" > "$dir/ref_server.log" 2>&1 &
server=$!
trap 'kill $server' EXIT  # the server started above, by its PID
until grep -q "server listening" "$dir/ref_server.log"; do kill -0 $server; sleep 5; done
cd "$CLIENT"
for suite in $suites; do
  PYTHONPATH=$NO_MSAA:$CLIENT "$OPENRAM/envs/starvla_libero/bin/sim-python" examples/LIBERO/eval_libero.py \
    --args.pretrained-path "$dir/ref_run/checkpoints/VLA-JEPA-LIBERO.pt" --args.host 127.0.0.1 --args.port "$port" \
    --args.task-suite-name "$suite" --args.num-trials-per-task "$trials" --args.with-state true \
    --args.video-out-path "$dir/ref_videos/$suite" > "$dir/ref_$suite.log" 2>&1
done
echo REF_DONE
