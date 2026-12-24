#!/usr/bin/env bash
# Download what the VLA-0 reference eval needs (~30 GB) at pinned revisions. Run on the server:
#   scripts/run.sh <host> vla0_download bash scripts/download_vla0_assets.sh
# - Qwen2.5-VL-3B-Instruct: the reference builds the model from it before loading the fine-tuned weights.
# - ankgoyal/vla0-libero: config.yaml, dataset_stats.pkl, model_last/ (HF save_pretrained, the weights the eval uses)
#   and model_last.pth (15 GB: {"cfg", "epoch", "model_state": None, "optimizer_state", ...}; the eval torch.loads it
#   for the epoch only). Not their per-episode eval videos (the file names, which carry the outcome, come from the API).
# - physical-intelligence/libero (LeRobot v2.0, the training data) metadata only: the eval reads its camera keys.
set -euxo pipefail
source "$HOME/openram/env.sh"
export HF_HUB_DISABLE_XET=1  # Xet transfers of the large files stall through hf-mirror (0 bytes after minutes)
M=$OPENRAM_ROOT/models
get() { hf download "$@" --max-workers 8; }

get Qwen/Qwen2.5-VL-3B-Instruct --revision 66285546d2b821cf421d4f5eb2576359d3770cd3 \
  --local-dir "$M/Qwen/Qwen2.5-VL-3B-Instruct"
V0=(ankgoyal/vla0-libero --revision 6c62a511ad56042b2b3ea0a90c4def33e1ea3b96 --local-dir "$M/ankgoyal/vla0-libero")
get "${V0[@]}" config.yaml dataset_stats.pkl model_last.pth  # (an --include list skipped config.yaml)
get "${V0[@]}" --include "model_last/*"
get physical-intelligence/libero --repo-type dataset --revision 9dfa69510ea9e1613fc54112bc706444b686a231 \
  --local-dir "$OPENRAM_ROOT/data/lerobot/physical-intelligence/libero" --include "meta/*"
du -sh "$M/Qwen/Qwen2.5-VL-3B-Instruct" "$M/ankgoyal/vla0-libero"
echo DOWNLOAD_DONE
