#!/usr/bin/env bash
# Download what the StarVLA Tier-1 LIBERO parity needs (docs/models/starvla.md) at pinned revisions (~60 GB weights,
# ~30 GB data). Run on the server:
#   scripts/run.sh <host> starvla_download bash scripts/download_starvla_assets.sh
# - Released LIBERO 4-in-1 checkpoints (each: checkpoints/steps_N_pytorch_model.pt = full state dict incl. the VLM,
#   config.yaml, dataset_statistics.json, ...).
# - Base VLMs: the reference builds the framework from `framework.qwenvl.base_vlm` (config, processor, weights) before
#   loading the state dict; `-Action` = their vocabulary-extended Qwen2.5-VL for FAST.
# - IPEC-COMMUNITY LIBERO LeRobot v2.1 datasets (the training data, libero_all = the 4 suites); revisions = HEAD on
#   2026-11-27 (the last commit, 2025-11-03, only edited meta/info.json).
set -euxo pipefail
source "$HOME/openram/env.sh"
export HF_HUB_DISABLE_XET=1  # Xet transfers of the large files stall through hf-mirror
M=$OPENRAM_ROOT/models
get() { hf download "$@" --max-workers 8; }

get StarVLA/Qwen3-VL-OFT-LIBERO-4in1 --revision 39177146f142f8805d86fcc29d2a17c2228e6073 \
  --local-dir "$M/StarVLA/Qwen3-VL-OFT-LIBERO-4in1"
get Qwen/Qwen3-VL-4B-Instruct --revision ebb281ec70b05090aa6165b016eac8ec08e71b17 \
  --local-dir "$M/Qwen/Qwen3-VL-4B-Instruct"
for d in spatial:bf14d6258218d12c2e3c1a3b9922e163cdf6455d object:15657dac2ad1c01b4e94bf54ab0493b46a8d63f9 \
  goal:222cf888ed360fad0a5f983748c1cc40743d43e7 10:e1a223d30b896c1613f270a2bfc63d382b3de7e1; do
  r=IPEC-COMMUNITY/libero_${d%%:*}_no_noops_1.0.0_lerobot
  get "$r" --repo-type dataset --revision "${d#*:}" --local-dir "$OPENRAM_ROOT/data/lerobot/$r"
done
get StarVLA/Qwen3-VL-PI-LIBERO-4in1 --revision a461ce262ae7c8890d948e122c92fd06cd4803c7 \
  --local-dir "$M/StarVLA/Qwen3-VL-PI-LIBERO-4in1"
for m in OFT:a60fff4173dc3732796df370a15a9a2db7bd7e5e GR00T:29e0042d963b68d627b34747144bce8569977c6e \
  FAST:2a30a316ab65ab1a3172082fa7ef4b7121beb447; do
  get "StarVLA/Qwen2.5-VL-${m%%:*}-LIBERO-4in1" --revision "${m#*:}" --local-dir "$M/StarVLA/Qwen2.5-VL-${m%%:*}-LIBERO-4in1"
done
get StarVLA/Qwen2.5-VL-3B-Instruct-Action --revision 97163e6190ca87d6abae7a4dd15840cadde2da1d \
  --local-dir "$M/StarVLA/Qwen2.5-VL-3B-Instruct-Action"
du -sh "$M/StarVLA"/* "$M/Qwen/Qwen3-VL-4B-Instruct" "$OPENRAM_ROOT/data/lerobot/IPEC-COMMUNITY"
echo DOWNLOAD_DONE
