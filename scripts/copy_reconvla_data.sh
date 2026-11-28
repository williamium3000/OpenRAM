#!/usr/bin/env bash
# What the ReconVLA fine-tune (recipes/reconvla_calvin.py) reads, to another server with the same ~/openram layout:
# the CALVIN split cut to what the run reads (scripts/calvin_cut_npz.py -> data/calvin/task_ABC_D_reconvla/: training/,
# annotations, boxes; made here first if missing), the pretrain checkpoint (weights, config, tokenizer files), SigLIP and
# the VAE. 4 parallel rsync streams, then checks of the copy: file count and bytes of the split, sha256 of 2000 random
# split files, the annotations, the boxes and every model file.
# Progress: ~/openram/runs/reconvla_copy_data_<dest>/status.json. Run on the source server:
#   scripts/run.sh <host> reconvla_copy_data_<host> bash scripts/copy_reconvla_data.sh <host>
set -euxo pipefail
export RSYNC_RSH="env -u LD_LIBRARY_PATH /usr/bin/ssh"  # ssh with env.sh's conda libs: OpenSSL mismatch
dest=$1
OPENRAM=$HOME/openram
L=$OPENRAM/runs/reconvla_copy_data_$dest
S=$L/status.json
C=openram/data/calvin/task_ABC_D_reconvla
P=openram/models/zzyzyzy/ReconVLA/pretrain-checkpoint-10388
mkdir -p "$L"
python scripts/calvin_cut_npz.py "$OPENRAM/data/calvin/task_ABC_D/training" "$HOME/$C/training" \
  "$OPENRAM/data/calvin/reconvla_gaze_boxes_training.json" "$S"
cd "$HOME"
bytes() { find "$1" -type f -printf '%s\n' | awk '{s += $1} END {print s}'; }  # files only (directory sizes differ)
total=$(bytes "$C")
files=$(find "$C/training" -name 'episode_*.npz' | wc -l)
find "$C" -type f | sort > "$L/split.txt"
{ ls "$P"/*.json "$P"/*.txt "$P"/*.safetensors; find openram/models/google/siglip-so400m-patch14-384 \
  openram/models/zzyzzzz699/recon_pretrained_vae -type f -not -path '*/.cache/*'; } | sort > "$L/models.txt"
cat "$L/split.txt" "$L/models.txt" | split -n r/4 -d - "$L/files."
for i in 0 1 2 3; do rsync -a --files-from="$L/files.0$i" . "$dest": & done
while [ -n "$(jobs -r)" ]; do
  have=$($RSYNC_RSH "$dest" "du -sb $C 2>/dev/null | cut -f1")
  printf '{"state": "copying", "split_bytes": "%s", "split_total": %s, "time": "%s"}\n' "$have" "$total" "$(date -Is)" > "$S"
  sleep 30
done
wait
printf '{"state": "verifying", "time": "%s"}\n' "$(date -Is)" > "$S"
[ "$($RSYNC_RSH "$dest" "find $C/training -name 'episode_*.npz' | wc -l")" -eq "$files" ]
[ "$($RSYNC_RSH "$dest" "$(declare -f bytes); bytes $C")" -eq "$total" ]
{ shuf -n 2000 --random-source=<(yes) "$L/split.txt"; echo "$C/training/lang_annotations/auto_lang_ann.npy";
  echo "$C/reconvla_gaze_boxes_training.json"; cat "$L/models.txt"; } | sort -u | xargs sha256sum > "$L/sample.sha256"
$RSYNC_RSH "$dest" "cd ~ && sha256sum --quiet -c" < "$L/sample.sha256"
printf '{"state": "done", "files": %s, "bytes": %s, "time": "%s"}\n' "$files" "$total" "$(date -Is)" > "$S"
echo COPY_DATA_DONE
