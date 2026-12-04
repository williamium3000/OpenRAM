#!/usr/bin/env bash
# SimVLA closed-loop parity, reference side (scripts/parity/simvla_closed_loop.py): the recording server (envs/simvla_ref)
# driven by SimVLA's unchanged LIBERO client (envs/simvla_libero), one client process per suite, EGL without MSAA.
# Writes <dir>/{ref_calls/,ref_<suite>.log,ref_server.log}. The reference's own run: SERVE_ARGS=--native-noise
# CLIENT_PYTHONPATH= (its noise, MSAA). Run from the repo; ours runs separately, e.g.:
#   CUDA_VISIBLE_DEVICES=7 bash scripts/parity/simvla_closed_loop.sh ~/openram/runs/smol_simvla_cl 2 8102 libero_spatial
#   CUDA_VISIBLE_DEVICES=7 HF_HUB_OFFLINE=1 OPENRAM_ROOT=~/openram PYTHONPATH=.:scripts/parity/no_msaa \
#       ~/openram/envs/simvla_ref/bin/python scripts/parity/simvla_closed_loop.py ours \
#       --out ~/openram/runs/smol_simvla_cl/ours.pt --num-trials 2 --suites libero_spatial
set -euo pipefail
mkdir -p "$1"; dir=$(cd "$1" && pwd); trials=$2; port=$3; shift 3
suites=${*:-libero_spatial libero_object libero_goal libero_10}
OPENRAM=$HOME/openram
REPO=$(pwd)
export HF_HUB_OFFLINE=1 HF_HOME=$dir/hf_home
"$OPENRAM/envs/simvla_ref/bin/python" "$REPO/scripts/parity/simvla_closed_loop.py" serve "$dir" --port "$port" ${SERVE_ARGS:-} \
  > "$dir/ref_server.log" 2>&1 &
server=$!
trap 'kill $server' EXIT  # the server started above, by its PID
until grep -q "listening on" "$dir/ref_server.log"; do kill -0 $server; sleep 5; done
cd "$OPENRAM/third_party/SimVLA/32700d0/evaluation/libero"
for suite in $suites; do
  PYTHONPATH=${CLIENT_PYTHONPATH-$REPO/scripts/parity/no_msaa} "$OPENRAM/envs/simvla_libero/bin/sim-python" -u libero_client.py \
    --host 127.0.0.1 --port "$port" --client_type websocket --task_suite "$suite" --num_trials "$trials" --no_video \
    > "$dir/ref_$suite.log" 2>&1
done
echo REF_DONE
