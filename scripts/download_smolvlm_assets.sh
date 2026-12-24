#!/usr/bin/env bash
# Download what the SmolVLA / SimVLA parity and recipes need (docs/models/{smolvla,simvla}.md) at pinned revisions.
#   bash scripts/download_smolvlm_assets.sh            (on the server, env.sh sourced by the script)
# - HuggingFaceVLA/smolvla_libero (the migrated upload, 2025-09-17). Not lerobot/smolvla_base: the LIBERO checkpoint
#   has 32 VLM layers and a 0.5x expert, so it was not fine-tuned from it.
# - HuggingFaceTB/SmolVLM2-500M-Video-Instruct (SmolVLA's VLM; the last revision before the checkpoint, 2025-04-08),
#   HuggingFaceTB/SmolVLM-500M-Instruct (SimVLA's VLM; the last revision before its checkpoint, 2025-04-08).
# - YuankaiLuo/SimVLA-LIBERO (ckpt-150000, float32).
# - HuggingFaceVLA/libero at affa19c (2025-09-05, LeRobot v2.1, images in parquet): the revision on the Hub when
#   smolvla_libero was trained (converted to v3.0 on 2025-09-19). ~23 GB.
# - yifengzhu-hf/LIBERO-datasets (the original LIBERO hdf5, 128x128, no-ops kept): SimVLA's training data, all five
#   suites (its libero_train.json lists libero_90 too). ~100 GB.
set -euxo pipefail
source "$HOME/openram/env.sh"
export HF_HUB_DISABLE_XET=1  # Xet transfers of the large files stall through hf-mirror
M=$OPENRAM_ROOT/models
D=$OPENRAM_ROOT/data
get() { for i in 1 2 3 4 5; do hf download "$@" --max-workers 8 && return; sleep 30; done; return 1; }  # hf-mirror: transient 503s

get HuggingFaceVLA/smolvla_libero --revision 6721902bc4d61e50a3bfdb11dfb4cb626f05d102 \
  --local-dir "$M/HuggingFaceVLA/smolvla_libero"
# hf-mirror's cache of these old revisions answers 503 for most small files: only tokenizer_config.json and
# chat_template.json differ from main (the 2026-11-13 chat-template commit; Hub blob ids compared), so the rest comes
# from main.
for r in SmolVLM2-500M-Video-Instruct:7b375e1b73b11138ff12fe22c8f2822d8fe03467 \
  SmolVLM-500M-Instruct:a7da5b986cb59b408707209984f360a5f4ad7e47; do
  get "HuggingFaceTB/${r%%:*}" --revision "${r#*:}" --local-dir "$M/HuggingFaceTB/${r%%:*}" \
    --include tokenizer_config.json --include chat_template.json
  get "HuggingFaceTB/${r%%:*}" --local-dir "$M/HuggingFaceTB/${r%%:*}" --exclude "onnx/*" \
    --exclude tokenizer_config.json --exclude chat_template.json
done
get YuankaiLuo/SimVLA-LIBERO --revision 93dc4d90b0596c652ad2840ad743c62b9c4473fb --local-dir "$M/YuankaiLuo/SimVLA-LIBERO"
get HuggingFaceVLA/libero --repo-type dataset --revision affa19c0de0f6bce2a7edd26dddef8a532e7e6f6 \
  --local-dir "$D/lerobot/HuggingFaceVLA/libero_affa19c"
get yifengzhu-hf/LIBERO-datasets --repo-type dataset --revision f13aa24a3da8c43c7225569f28c562979fa0e35a \
  --local-dir "$D/LIBERO-datasets"
du -sh "$M/HuggingFaceVLA" "$M/HuggingFaceTB" "$M/YuankaiLuo" "$D/lerobot/HuggingFaceVLA" "$D/LIBERO-datasets"
echo DOWNLOAD_DONE
