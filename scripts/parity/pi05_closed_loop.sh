#!/usr/bin/env bash
# π0.5 closed-loop parity, reference side (scripts/parity/pi05_closed_loop.py): pi05_ref.py's recording server (openpi's
# eager PyTorch policy, our eval's noise) driven by openpi's unchanged examples/libero/main.py, one process per suite,
# EGL without MSAA. Writes <dir>/{ref_calls/,ref_<suite>.log,ref_server.log,ref_videos/}. Ours runs separately:
#   scripts/run.sh <host> pi05_cl_ref env CUDA_VISIBLE_DEVICES=2 bash scripts/parity/pi05_closed_loop.sh ../runs/pi05_cl 2 8767
#   scripts/run.sh <host> pi05_cl_ours env CUDA_VISIBLE_DEVICES=2 PYTHONPATH=scripts/parity/no_msaa \
#       ../envs/pi05/bin/python scripts/parity/pi05_closed_loop.py ours --out ../runs/pi05_cl/ours.pt --num-trials 2
set -euo pipefail
mkdir -p "$1"; dir=$(cd "$1" && pwd); trials=$2; port=$3; shift 3
suites=${*:-libero_spatial libero_object libero_goal libero_10}
OPENRAM=$HOME/openram
O=$OPENRAM/third_party/openpi
NO_MSAA=$OPENRAM/repo/scripts/parity/no_msaa
export OPENPI_DATA_HOME=$OPENRAM/models XLA_PYTHON_CLIENT_PREALLOCATE=false CUDA_CACHE_PATH=$OPENRAM/cache/nv
unset LD_LIBRARY_PATH
cd "$O"
"$OPENRAM/envs/pi05_ref/bin/python" "$OPENRAM/repo/scripts/parity/pi05_ref.py" serve "$dir/ref_calls" --port "$port" \
  > "$dir/ref_server.log" 2>&1 &
server=$!
trap 'kill $server' EXIT  # the server started above, by its PID
for suite in $suites; do
  PYTHONPATH=$NO_MSAA "$OPENRAM/envs/pi05_libero/bin/sim-python" examples/libero/main.py --args.host 127.0.0.1 \
    --args.port "$port" --args.task-suite-name "$suite" --args.num-trials-per-task "$trials" \
    --args.video-out-path "$dir/ref_videos/$suite" > "$dir/ref_$suite.log" 2>&1
done
echo REF_DONE
