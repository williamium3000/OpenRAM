#!/usr/bin/env bash
# Copy what the ReconVLA training parity needs from this server to <dest> (same ~/openram layout and home path, so
# the conda env copies as is): the reference env + checkout, the pretrain checkpoint (weights + tokenizer files only),
# SigLIP, the VAE, the parity data dir (reference items / crops / JSON, order + denoiser init, our subset boxes) and the
# CALVIN frames of its windows. Not the dataset. Parts (default all; separate parts can run in parallel): frames,
# models, reference (the ReconVLA checkout), data, env. Run on the source server:
#   scripts/run.sh <host> reconvla_copy_a1 bash scripts/copy_reconvla_parity.sh <host> [part...]
set -euxo pipefail
export RSYNC_RSH="env -u LD_LIBRARY_PATH /usr/bin/ssh"  # ssh with env.sh's conda libs: OpenSSL mismatch
dest=$1
shift
parts=${*:-frames models reference data env}
cd "$HOME"
P=openram/runs/reconvla_data_parity
C=openram/models/zzyzyzy/ReconVLA/pretrain-checkpoint-10388
T=openram/data/calvin/task_ABC_D/training
if [[ " $parts " == *" frames "* ]]; then
"$HOME/openram/envs/reconvla_ref/bin/python" - "$P" "$T" > "$P/frames.txt" <<'EOF'
import sys
import numpy as np
p, t = sys.argv[1:]
ann = np.load(f"{p}/auto_lang_ann.npy", allow_pickle=True).item()
for w in open(f"{p}/ref/windows.txt").read().split():
    s, e = ann["info"]["indx"][int(w)]
    for f in range(s, e + 1):
        print(f"{t}/episode_{f:07d}.npz")
print(f"{t}/lang_annotations/auto_lang_ann.npy")
EOF
rsync -aR --files-from="$P/frames.txt" . "$dest":
fi
if [[ " $parts " == *" models "* ]]; then
rsync -aR "$C"/*.json "$C"/*.txt "$C"/*.safetensors openram/models/google/siglip-so400m-patch14-384 \
  openram/models/zzyzzzz699/recon_pretrained_vae "$dest":
fi
if [[ " $parts " == *" reference "* ]]; then
rsync -aR openram/third_party/ReconVLA "$dest":
fi
if [[ " $parts " == *" data "* ]]; then
rsync -aR --exclude 'ref2l_*' --exclude 'ours2l_*' --exclude pretrain_2l --exclude models_2l --exclude step1 \
  "$P" "$dest":
fi
if [[ " $parts " == *" env "* ]]; then
rsync -aR openram/envs/reconvla_ref "$dest":
fi
echo "COPY_DONE $parts"
