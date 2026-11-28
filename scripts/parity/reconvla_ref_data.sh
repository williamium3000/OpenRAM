#!/usr/bin/env bash
# The reference's CALVIN data preparation (ReconVLA @047ccd9 scripts/helper/, unchanged) on a subset of the training
# language windows: calvin_extract_task.py (frames), crop.py (YOLO gaze crops) + stack_process.py (stack_block),
# calvin_json.py (composite images + JSON), then their LazySupervisedDataset items (scripts/parity/reconvla_ref_items.py).
# Window j of the subset = original window <window_j> (the order given); $ANN: another auto_lang_ann.npy. Runs the
# reconvla_ref env's python:
#   scripts/run.sh <host> reconvla_ref_data CUDA_VISIBLE_DEVICES=2 bash scripts/parity/reconvla_ref_data.sh <out> <window>...
set -euxo pipefail
OPENRAM=$HOME/openram
R=$OPENRAM/third_party/ReconVLA/reconvla
H=$R/scripts/helper
PY=$OPENRAM/envs/reconvla_ref/bin/python
D=$OPENRAM/data/calvin/task_ABC_D
out=$1
shift
mkdir -p "$out"
"$PY" - "${ANN:-$D/training/lang_annotations/auto_lang_ann.npy}" "$out/ann.npy" "$@" <<'EOF'
import sys
import numpy as np
a = np.load(sys.argv[1], allow_pickle=True).item()
keep = [int(x) for x in sys.argv[3:]]
sub = {"info": {"indx": [a["info"]["indx"][i] for i in keep]},
       "language": {k: [a["language"][k][i] for i in keep] for k in ("ann", "task", "emb")}}
np.save(sys.argv[2], sub)
EOF
echo "$@" > "$out/windows.txt"
cd "$R"
"$PY" "$H/calvin_extract_task.py" --ann_path "$out/ann.npy" --npz_src_dir "$D/training" --root_folder "$out/crops/training"
"$PY" "$H/crop.py" --root_folder "$out/crops" --model_path "$H/best.pt" --npz_src_dir "$D" --log_folder "$out/crop_log" \
  --gpus 0 --max_concurrent_per_gpu 4
"$PY" "$H/stack_process.py" --root_folder "$out/crops" --npz_src_dir "$D" --log_path "$out/stack.log"
"$PY" "$H/calvin_json.py" --calvin_original_data_path "$D" --calvin_crop_data_path "$out/crops" \
  --calvin_processed_directory "$out/processed" --calvin_processed_json_path "$out/json"
PYTHONPATH=$R "$PY" "$OPENRAM/repo/scripts/parity/reconvla_ref_items.py" "$out"
echo REF_DATA_DONE
