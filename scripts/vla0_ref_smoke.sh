#!/usr/bin/env bash
# Reference smoke eval of the released VLA-0 LIBERO checkpoint (docs/models/vla0.md, "Reference smoke run"): the
# reference's own eval/eval_libero.py with the README settings (--action_horizon 1 --ensemble_prediction 8, greedy;
# torch.compile on, as its default, unless <extra> is --no-torch-compile), episodes 0-4 of each <suite>:<task>
# (--task_id_count 10 --task_id_index 0: a fresh env seeded 7, i.e. the first process of each task in their shipped run,
# which used task_id_count 10). Runs in envs/vla0_ref, the tasks one after another. The eval writes next to the model,
# so the checkpoint files are linked into <run_dir>/ckpt; results land in <run_dir>/ckpt/model_last.pth_ah_1_ens_pred_8*.
#   scripts/run.sh <host> vla0_smoke_a bash scripts/vla0_ref_smoke.sh 2 ~/openram/runs/vla0_smoke_a "" \
#     libero_spatial:pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate ...
set -euo pipefail
gpu=$1; dir=$2; extra=$3; shift 3
export CUDA_VISIBLE_DEVICES=$gpu HF_HUB_OFFLINE=1
M=$HOME/openram/models/ankgoyal/vla0-libero
mkdir -p "$dir/ckpt"
for f in config.yaml dataset_stats.pkl model_last.pth model_last; do ln -sfn "$M/$f" "$dir/ckpt/$f"; done
cd "$HOME/openram/third_party/vla0"
for st in "$@"; do
  suite=${st%%:*}; task=${st#*:}
  echo "start $suite $task $(date +%s)"
  # shellcheck disable=SC2086
  "$HOME/openram/envs/vla0_ref/bin/sim-python" eval/eval_libero.py --model_path "$dir/ckpt/model_last.pth" \
    --task_suite_name "$suite" --task_name "$task" --action_horizon 1 --ensemble_prediction 8 \
    --task_id_count 10 --task_id_index 0 $extra
  echo "end $suite $task $(date +%s)"
done
echo SMOKE_DONE
