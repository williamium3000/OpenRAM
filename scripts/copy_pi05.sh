#!/usr/bin/env bash
# Copy what our π0.5 training runs need from this server to <dest> (same ~/openram layout and home path): pi05_base's
# float32 PyTorch conversion, the released pi05_libero norm stats, the PaliGemma tokenizer files, the LIBERO training
# data (physical-intelligence/libero @ v2.0 for the references, its v3.0 FFV1 copy for ours); `env`: envs/pi05;
# `ref`: the reference env + openpi checkout (multi-GPU training parity). Envs go as one tar stream each (rsync of many small files crawls). Parts (default: all): models,
# data, env, ref. Run on the source server:
#   scripts/run.sh <host> pi05_copy_a4 bash scripts/copy_pi05.sh <host> [part...]
set -euxo pipefail
export RSYNC_RSH="env -u LD_LIBRARY_PATH /usr/bin/ssh"  # ssh with env.sh's conda libs: OpenSSL mismatch
dest=$1
shift
parts=${*:-models data env ref}
cd "$HOME"
M=openram/models
if [[ " $parts " == *" models "* ]]; then
  rsync -aR "$M/openpi-assets/checkpoints/pi05_base_pytorch_fp32" "$M/openpi-assets/checkpoints/pi05_libero/assets" \
    "$M/big_vision" "$dest":
fi
if [[ " $parts " == *" data "* ]]; then
  rsync -aR --exclude .cache openram/data/lerobot/physical-intelligence/libero \
    openram/data/lerobot/physical-intelligence/libero_v30_ffv1 "$dest":
fi
if [[ " $parts " == *" env "* ]]; then
  tar cf - openram/envs/pi05 | env -u LD_LIBRARY_PATH /usr/bin/ssh "$dest" "tar xf - -C ~"
fi
if [[ " $parts " == *" ref "* ]]; then
  tar cf - openram/envs/pi05_ref openram/third_party/openpi | env -u LD_LIBRARY_PATH /usr/bin/ssh "$dest" "tar xf - -C ~"
fi
echo "COPY_DONE $parts"
