#!/usr/bin/env bash
# Closed-loop parity on one GPU: each of <sides> (ref,ours) in turn, retried up to 5 times; the remaining arguments go
# to libero_closed_loop.py (--task-ids .., or --libero-plus, ..). <render>: no_msaa (EGL without MSAA: deterministic),
# default (EGL) or osmesa (CPU). <model>: fast_wam, fast_wam_uncond or image_wam (the reference side runs in
# envs/libero or envs/imagewam_eval; with --libero-plus in their _plus clones). Logs <dir>/<side>.{pt,log}.
#   scripts/run.sh <host> cl_k bash scripts/parity/libero_closed_loop.sh 0 ~/actionkit/runs/cl/k no_msaa ref,ours image_wam --task-ids 0 4 8
#   scripts/run.sh <host> cl_p scripts/wait_gpu.sh 1 1000 bash scripts/parity/libero_closed_loop.sh - ~/actionkit/runs/cl/p osmesa ref,ours image_wam --libero-plus --replan-steps 12
#   then: python scripts/parity/libero_closed_loop.py compare --a ~/actionkit/runs/cl/*/ref.pt --b ~/actionkit/runs/cl/*/ours.pt
set -uo pipefail
gpu=$1; dir=$2; render=$3; sides=$4; model=$5; shift 5
[ "$gpu" = - ] || export CUDA_VISIBLE_DEVICES=$gpu  # -: as set by the caller (scripts/wait_gpu.sh)
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=$([ "$render" = no_msaa ] && echo scripts/parity/no_msaa:).
# osmesa: CPU rendering, as ImageWAM's eval wrapper; llvmpipe threads capped for the shared host (pixel-neutral)
[ "$render" = osmesa ] && export MUJOCO_GL=osmesa LP_NUM_THREADS=4
ref_env=libero; [ "$model" = image_wam ] && ref_env=imagewam_eval
[[ " $* " == *" --libero-plus "* ]] && ref_env=${ref_env}_plus
mkdir -p "$dir"
for side in ${sides//,/ }; do
  py=python; [ "$side" = ref ] && py=$HOME/actionkit/envs/$ref_env/bin/sim-python
  for try in 1 2 3 4 5; do  # retried: the GPU may be shared (OOM)
    [ -f "$dir/$side.pt" ] && break
    "$py" scripts/parity/libero_closed_loop.py "$side" --model "$model" "$@" --out "$dir/$side.pt" \
      >> "$dir/$side.log" 2>&1 || { echo "retry $side ($try)"; sleep 60; }
  done
  [ -f "$dir/$side.pt" ] || exit 1
  echo "done $side"
done
