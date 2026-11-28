#!/usr/bin/env bash
# ReconVLA reference eval on CALVIN ABC->D, unchanged: the authors' flask server (reconvla_ref env, released ckpt) and
# their multiserver client (calvin env, question.json, ep_len 100 calls x 5 actions). First dumps the first observation
# of chain 0 and runs scripts/parity/reconvla_ref_smoke.py on it (prompt / tokens / latency).
# Usage: scripts/run.sh <host> <exp> CUDA_VISIBLE_DEVICES=3 bash scripts/calvin_reconvla_ref_eval.sh <exp> <num_sequences> [port]
set -euxo pipefail
OPENRAM=$HOME/openram
R=$OPENRAM/third_party/ReconVLA
EV=$OPENRAM/third_party/calvin/calvin_models/calvin_agent/evaluation
D=$OPENRAM/runs/$1
N=$2
PORT=${3:-29597}
CKPT=$OPENRAM/models/zzyzyzy/ReconVLA/checkpoint-5554
DATA=$OPENRAM/data/calvin/task_ABC_D
cd "$D"
ln -sfn "$OPENRAM/models/google/siglip-so400m-patch14-384" siglip-so400m-patch14-384  # config: mm_vision_tower (relative)
export PYTHONPATH=$R/reconvla EGL_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES  # PyBullet EGL renders on our GPU
nvidia-smi --query-gpu=index,memory.used --format=csv -i "$CUDA_VISIBLE_DEVICES"

"$OPENRAM/envs/calvin/bin/sim-python" - "$DATA" "$EV/question.json" <<'EOF'
import json, os, sys
from pathlib import Path
import numpy as np
from omegaconf import OmegaConf
from calvin_env.envs.play_table_env import get_env
from calvin_agent.evaluation.utils import get_env_state_for_initial_condition
data, questions = sys.argv[1:3]
state, seq = json.load(open(questions))[0]
env = get_env(Path(data) / "validation", show_gui=False)
env.reset(*get_env_state_for_initial_condition(state))
obs = env.get_obs()
conf = Path(sys.modules["calvin_agent"].__file__).parents[1] / "conf/annotations/new_playtable_validation.yaml"
instruction = OmegaConf.load(conf)[seq[0]][0]
np.savez("obs0.npz", rgb_static=obs["rgb_obs"]["rgb_static"], rgb_gripper=obs["rgb_obs"]["rgb_gripper"],
         robot_obs=obs["robot_obs"], instruction=instruction)
print(seq[0], instruction, obs["rgb_obs"]["rgb_static"].shape, obs["rgb_obs"]["rgb_gripper"].shape, obs["robot_obs"])
sys.stdout.flush()
os._exit(0)  # this process hangs at interpreter exit (the reference client does not)
EOF
"$OPENRAM/envs/reconvla_ref/bin/python" "$OPENRAM/repo/scripts/parity/reconvla_ref_smoke.py" "$CKPT" "$R/reconvla/statistics.yaml" obs0.npz

"$OPENRAM/envs/reconvla_ref/bin/python" "$R/reconvla/serve/flask_server.py" --model-path "$CKPT" \
  --action_stat "$R/reconvla/statistics.yaml" --port "$PORT" > server.log 2>&1 &
SERVER=$!
trap 'kill $SERVER' EXIT
until curl -s -o /dev/null "http://127.0.0.1:$PORT/"; do sleep 5; kill -0 $SERVER; done
start=$(date +%s)
"$OPENRAM/envs/calvin/bin/sim-python" "$EV/evaluate_policy_multiserver.py" --dataset_path "$DATA" \
  --question_file "$EV/question.json" --eval_log_dir "$D/log" --num_chunks 1 --chunk_idx 0 --port "$PORT" \
  --save_dir "$D/video" --save_name result --custom_model --num_sequences "$N"
echo "closed loop: $(( $(date +%s) - start )) s, $(grep -c 'POST /predict' server.log) /predict calls"
echo EVAL_DONE
