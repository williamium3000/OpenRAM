#!/usr/bin/env bash
# Closed-loop ReconVLA parity on CALVIN ABC->D (docs/models/reconvla.md), one side per call:
#   ref:  the authors' CALVIN client (evaluate_policy_multiserver.py, unchanged; calvin env) against
#         scripts/parity/reconvla_ref_server.py (their server + per-call records in <dir>/ref_calls; reconvla_ref env)
#   ours: scripts/parity/reconvla_closed_loop.py ours (openram policy + CALVIN env adapter; records <dir>/ours.pt)
# Both run the first <num_sequences> chains of question.json with their protocol (100 calls x 5 actions per subtask).
#   scripts/run.sh <host> reconvla_cl_ref CUDA_VISIBLE_DEVICES=3 bash scripts/parity/reconvla_closed_loop.sh ref ~/openram/runs/reconvla_cl 20
set -euxo pipefail
side=$1; dir=$2; n=$3; port=${4:-29598}
OPENRAM=$HOME/openram
R=$OPENRAM/third_party/ReconVLA
EV=$OPENRAM/third_party/calvin/calvin_models/calvin_agent/evaluation
CKPT=$OPENRAM/models/zzyzyzy/ReconVLA/checkpoint-5554
export EGL_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:?set CUDA_VISIBLE_DEVICES}  # PyBullet EGL renders on our GPU
mkdir -p "$dir"
if [ "$side" = ref ]; then
  cd "$dir"
  ln -sfn "$OPENRAM/models/google/siglip-so400m-patch14-384" siglip-so400m-patch14-384  # the ckpt config's relative path
  PYTHONPATH=$R/reconvla "$OPENRAM/envs/reconvla_ref/bin/python" "$OPENRAM/repo/scripts/parity/reconvla_ref_server.py" \
    --model-path "$CKPT" --action_stat "$R/reconvla/statistics.yaml" --port "$port" --out "$dir/ref_calls" \
    > ref_server.log 2>&1 &
  server=$!
  trap 'kill $server' EXIT
  until curl -s -o /dev/null "http://127.0.0.1:$port/"; do sleep 5; kill -0 $server; done
  "$OPENRAM/envs/calvin/bin/sim-python" "$EV/evaluate_policy_multiserver.py" --dataset_path "$OPENRAM/data/calvin/task_ABC_D" \
    --question_file "$EV/question.json" --eval_log_dir "$dir/ref_log" --num_chunks 1 --chunk_idx 0 --port "$port" \
    --save_dir "$dir/ref_video" --save_name result --custom_model --num_sequences "$n"
else
  cd "$OPENRAM/repo"
  python scripts/parity/reconvla_closed_loop.py ours --num-sequences "$n" --out "$dir/ours.pt"
fi
echo "DONE $side"
