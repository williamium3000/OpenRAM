#!/usr/bin/env bash
# Copy what the StarVLA Qwen3-VL-OFT LIBERO parity / eval needs from this server to <dest> (same ~/openram layout and
# home path; LIBERO @8f1084e, cache/libero and the EGL libraries of the same driver must already be there): the three
# reference envs (one tar stream each), the starVLA checkouts (with their playground/ links), the released checkpoint
# Qwen3-VL-4B-Instruct and the IPEC LIBERO datasets (training parity). Run on the source server:
#   scripts/run.sh <host> starvla_copy_a4 bash scripts/copy_starvla.sh <host>
set -euxo pipefail
export RSYNC_RSH="env -u LD_LIBRARY_PATH /usr/bin/ssh"  # ssh with env.sh's conda libs: OpenSSL mismatch
dest=$1
cd "$HOME"
rsync -aR openram/models/StarVLA/Qwen3-VL-OFT-LIBERO-4in1 openram/models/Qwen/Qwen3-VL-4B-Instruct \
  openram/data/lerobot/IPEC-COMMUNITY openram/third_party/starVLA "$dest":
for e in starvla_ref starvla_libero starvla_parity; do
  tar cf - openram/envs/$e | env -u LD_LIBRARY_PATH /usr/bin/ssh "$dest" "tar xf - -C ~"
done
echo COPY_DONE
