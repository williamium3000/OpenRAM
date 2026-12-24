#!/usr/bin/env bash
# ReconVLA reference env ~/openram/envs/reconvla_ref (docs/models/reconvla.md): the authors' code at a pinned commit, its
# pinned requirements (Python 3.10.16, torch 2.1.2 / cu121, transformers 4.43.1, deepspeed 0.14.5, diffusers 0.30.0),
# and the weights it reads, under models/<repo_id>/. Run on the server:
#   scripts/run.sh <host> reconvla_setup bash scripts/setup_reconvla_ref.sh
set -euxo pipefail
source "$HOME/openram/env.sh"  # openram env: provides `hf`; caches stay inside ~/openram
export PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple  # files.pythonhosted.org: ~30 KB/s from the servers
OPENRAM=$OPENRAM_ROOT
E=$OPENRAM/envs/reconvla_ref
R=$OPENRAM/third_party/ReconVLA
M=$OPENRAM/models

# github.com/Chowzy069/Reconvla redirects to OpenHelix-Team/ReconVLA; `main` is the maintained branch (`master` is an
# older snapshot without the data helpers).
[ -d "$R" ] || git clone https://github.com/OpenHelix-Team/ReconVLA.git "$R"
git -C "$R" checkout -q 047ccd9f3278161dcf82d731716e466e1209ef1c

[ -d "$E" ] || conda create -y -p "$E" python=3.10.16
# flash-attn is never imported (the code uses sdpa / eager); piper_sdk and python-can drive their real robot.
mkdir -p "$OPENRAM/cache"
grep -v -E '^(flash-attn|piper_sdk|python-can)==' "$R/recon_requirements.txt" > "$OPENRAM/cache/reconvla_requirements.txt"
# cu121 build, as the PyPI wheel (whose host is slow from the servers); its deps come from the pinned requirements
"$E/bin/pip" install --no-deps torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu121
"$E/bin/pip" install -r "$OPENRAM/cache/reconvla_requirements.txt"
"$E/bin/pip" install setuptools==75.8.0  # unpinned there; torch 2.1 imports pkg_resources (gone in setuptools >= 81)
"$E/bin/pip" install pybullet==3.2.7  # their stack_process.py (CALVIN env's version)
"$E/bin/python" -c "import torch, transformers, deepspeed, diffusers; print(torch.__version__, transformers.__version__)"

export HF_HUB_DISABLE_XET=1  # xet transfers hang from <host> (0-byte .incomplete files); plain LFS via the mirror works
get() { hf download "$@" --max-workers 8; }
# Released weights (HF card: Apache-2.0): CALVIN ABC->D fine-tune and the large-scale pretrain it starts from.
get zzyzyzy/ReconVLA --local-dir "$M/zzyzyzy/ReconVLA"
get google/siglip-so400m-patch14-384 --local-dir "$M/google/siglip-so400m-patch14-384"
# The VAE (`--mm_pixel_decoder`): FLUX.1-dev's AE in diffusers format, only on ModelScope (authors, issue #5).
V=$M/zzyzzzz699/recon_pretrained_vae
mkdir -p "$V"
for f in config.json diffusion_pytorch_model.safetensors README.md; do
  curl -fL -C - --retry 5 -o "$V/$f" "https://modelscope.cn/models/zzyzzzz699/recon_pretrained_vae/resolve/master/$f"
done
[ "$(sha256sum "$V/diffusion_pytorch_model.safetensors" | cut -c1-16)" = f5b59a26851551b6 ]  # ModelScope listing
du -sh "$M/zzyzyzy/ReconVLA"/* "$M/google/siglip-so400m-patch14-384" "$V"
# DeepSpeed reads the CUDA version from $CUDA_HOME/bin/nvcc at import; on servers without a CUDA toolkit (<host>),
# CUDA 12.1's nvcc from conda-forge (PyPI's wheels have no nvcc binary); the parity scripts point CUDA_HOME there
# when /usr/local/cuda is missing. No op is compiled (ZeRO-3 with torch's AdamW).
[ -d /usr/local/cuda ] || [ -d "$OPENRAM/cache/cuda_nvcc_12.1" ] || conda create -y -p "$OPENRAM/cache/cuda_nvcc_12.1" \
  --override-channels -c https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge cuda-nvcc=12.1
echo SETUP_DONE
