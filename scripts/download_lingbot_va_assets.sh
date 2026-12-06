#!/usr/bin/env bash
# LingBot-VA assets on a server (docs/models/lingbot_va.md), from ~/openram/repo:
#   source ~/openram/env.sh && bash scripts/download_lingbot_va_assets.sh
# - models/robbyant/lingbot-va-posttrain-libero-long: the released LIBERO-Long checkpoint (diffusers layout:
#   transformer / vae / text_encoder / tokenizer), ~25 GB
# - data/robbyant/libero-long-lerobot: its post-training set (LeRobot v2.1 + the precomputed VAE latents / T5 embeddings)
set -euo pipefail
export HF_HUB_DISABLE_XET=1  # Xet transfers of the large files stall through hf-mirror
hf download robbyant/lingbot-va-posttrain-libero-long --revision 0e89d1e753019988aba484e8da2dc0810e264d9f \
  --local-dir "$OPENRAM_ROOT/models/robbyant/lingbot-va-posttrain-libero-long"
hf download robbyant/libero-long-lerobot --repo-type dataset --revision 8c0313b1c7cd9fa3798798479cbf59b11af8979d \
  --local-dir "$OPENRAM_ROOT/data/robbyant/libero-long-lerobot"
# - models/robbyant/lingbot-va-base: the post-training init (`wan22_pretrained_model_name_or_path`); its UMT5, VAE and
#   tokenizer are the release's (same files), so only the transformer is downloaded (~10 GB)
hf download robbyant/lingbot-va-base --revision 68b7bc1b35da6ddc67ea94c4ceb58d768fbb3f9c --include "transformer/*" \
  --local-dir "$OPENRAM_ROOT/models/robbyant/lingbot-va-base"
