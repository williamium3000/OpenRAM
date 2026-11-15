#!/usr/bin/env bash
# Download what ImageWAM (FLUX.2 klein 4B, LIBERO) parity needs (~35 GB) into ~/actionkit/models. Run on the server:
#   scripts/run.sh <host> download_imagewam bash scripts/download_imagewam_assets.sh
# FLUX.2 repos are gated: `hf auth login` first (token lives in ~/actionkit/hf_home only).
set -euxo pipefail
source "$HOME/actionkit/env.sh"
M=$AK_ROOT/models
get() { hf download "$@" --max-workers 8; }

# The reference constructor loads the klein base weights (then overwrites them with the checkpoint); our port does not.
get black-forest-labs/FLUX.2-klein-base-4B flux-2-klein-base-4b.safetensors --local-dir "$M/black-forest-labs/FLUX.2-klein-base-4B"
get black-forest-labs/FLUX.2-dev ae.safetensors --local-dir "$M/black-forest-labs/FLUX.2-dev"
get Qwen/Qwen3-4B --local-dir "$M/Qwen/Qwen3-4B"
get yuyangalin/ImageWAM-FLUX.2-4B-LIBERO --local-dir "$M/yuyangalin/ImageWAM-FLUX.2-4B-LIBERO"
du -sh "$M"/black-forest-labs/* "$M"/Qwen/* "$M"/yuyangalin/*
echo DOWNLOAD_DONE
