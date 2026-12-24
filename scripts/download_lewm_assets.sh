#!/usr/bin/env bash
# Download the LeWM checkpoints and datasets (HF collection `quentinll/lewm`) at pinned revisions; run on the server:
#   bash scripts/download_lewm_assets.sh [pusht tworooms reacher cube]   (default: all four checkpoints, PushT data)
# - models/quentinll/lewm-<env>: config.json + weights.pt (state dict of the reference's JEPA, ~72 MB each);
# - data/lewm/<file>.h5: the reference's HDF5 training / eval datasets (STABLEWM_HOME layout of the reference:
#   pusht_expert_train.h5, tworoom.h5, reacher.h5, ogbench/cube_single_expert.h5), decompressed from the .zst archives.
set -euxo pipefail
source "$HOME/openram/env.sh" openram  # (without an argument it would see this script's)
export HF_HUB_DISABLE_XET=1  # Xet transfers of large files stall through hf-mirror
M=$OPENRAM_ROOT/models/quentinll D=$OPENRAM_ROOT/data/lewm
mkdir -p "$D/archives" "$D/ogbench"
declare -A MODEL=([pusht]=22b330c28c27ead4bfd1888615af1340e3fe9052 [tworooms]=77adaae0bc31deab21c93740d1f8bb947cd0bdec
  [cube]=b0747c5002e86d2ce8f3cd8178004b97524c587d [reacher]=62adae4b71dc474ddf8f794c476ebfe737a743ca)
declare -A DATA=([pusht]=655cd446b9929369d7d406001da85c15d1457850 [tworooms]=6903a2de048b13819d812da0b4dd661290bc01e4
  [cube]=02a19a67a0dc8c9d6215f89c19e0a597691e152a [reacher]=e70a080d0d04c6072123c9ebd343acf7fff28dbf)
for env in "${!MODEL[@]}"; do
  hf download "quentinll/lewm-$env" --revision "${MODEL[$env]}" --local-dir "$M/lewm-$env" config.json weights.pt
done
for env in "${@:-pusht}"; do
  hf download "quentinll/lewm-$env" --repo-type dataset --revision "${DATA[$env]}" --local-dir "$D/archives/$env" \
    --max-workers 8
  for f in "$D/archives/$env"/*.zst; do
    case "$f" in
      *.tar.zst) [ -f "$f.done" ] || { tar --use-compress-program=unzstd -xvf "$f" -C "$D" && touch "$f.done"; } ;;
      *.h5.zst) [ -f "$f.done" ] || { unzstd -f "$f" -o "$D/$(basename "${f%.zst}")" && touch "$f.done"; } ;;
    esac
  done
done
find "$D" -name '*.h5' -exec ls -la {} +
sha256sum "$M"/lewm-*/weights.pt
echo DOWNLOAD_DONE
