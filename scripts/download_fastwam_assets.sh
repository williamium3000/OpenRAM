#!/usr/bin/env bash
# Download everything FastWAM parity and LIBERO training need (~70 GB) into ~/openram. Run on the server:
#   scripts/run.sh <host> download_fastwam bash scripts/download_fastwam_assets.sh
set -euxo pipefail
source "$HOME/openram/env.sh"
M=$OPENRAM_ROOT/models  # layout <repo_id>/<file>, which FastWAM reads via DIFFSYNTH_MODEL_BASE_PATH
get() { hf download "$@" --max-workers 8; }

get Wan-AI/Wan2.2-TI2V-5B config.json diffusion_pytorch_model.safetensors.index.json \
  diffusion_pytorch_model-0000{1,2,3}-of-00003.safetensors --local-dir "$M/Wan-AI/Wan2.2-TI2V-5B"
get Wan-AI/Wan2.1-T2V-1.3B --include "google/umt5-xxl/*" --local-dir "$M/Wan-AI/Wan2.1-T2V-1.3B"
# FastWAM loads T5 / VAE from these converted safetensors (redirect_common_files=True); they exist only on ModelScope.
C=DiffSynth-Studio/Wan-Series-Converted-Safetensors
mkdir -p "$M/$C"
for f in models_t5_umt5-xxl-enc-bf16.safetensors Wan2.2_VAE.safetensors; do
  curl -fL -C - --retry 5 -o "$M/$C/$f" "https://modelscope.cn/models/$C/resolve/master/$f"
done
get yuanty/fastwam --local-dir "$M/yuanty/fastwam"
get yuanty/LIBERO-fastwam --repo-type dataset --local-dir "$OPENRAM_ROOT/data/LIBERO-fastwam"
du -sh "$M"/*/* "$OPENRAM_ROOT/data/LIBERO-fastwam"
echo DOWNLOAD_DONE
