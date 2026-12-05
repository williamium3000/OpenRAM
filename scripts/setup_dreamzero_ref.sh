#!/usr/bin/env bash
# ~/openram/envs/dreamzero_ref: the DreamZero reference stack (docs/models/dreamzero.md) on Python 3.11, with openram's
# own dependencies added so the reference code and our port run in one process with the same kernels.
# - Code: github.com/dreamzero0/dreamzero @ab790c1 (HEAD, 2026-04-19) in third_party/dreamzero/ab790c1, fetched on a
#   host with GitHub access (codeload tarball) and rsynced here, like the flash-attn wheel below.
# - As their README: torch 2.8.0 from the cu129 index, flash-attn (2.8.3, the release wheel for torch 2.8 / cp311),
#   and their pyproject pins (transformers 4.51.3, diffusers 0.30.2, peft 0.5.0, numpy 1.26.4, einops 0.8.1, ...).
#   Robot / deployment extras the inference and training paths never import (ray, mujoco, pinocchio, rerun, pygame,
#   tensorrt, modelopt, PyQt6, multi-storage-client, ...) are left out; the package itself goes in --no-deps.
# Run on the server from ~/openram/repo:
#   scripts/run.sh <host> dreamzero_setup bash scripts/setup_dreamzero_ref.sh
set -euxo pipefail
source "$HOME/openram/env.sh"
export PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
OPENRAM=$OPENRAM_ROOT
E=$OPENRAM/envs/dreamzero_ref
R=$OPENRAM/third_party/dreamzero/ab790c1
FA=$OPENRAM/cache/wheels/flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp311-cp311-linux_x86_64.whl
echo "3d41b2fc55753faa7f45d6568ea73a96b96afb48b82994ab9b49bcbcb6c87588  $FA" | sha256sum -c
test "$(cat "$R/.commit")" = ab790c198fbce33503358efbbd4187ce9a89adf3
[ -d "$E" ] || conda create -y -p "$E" python=3.11
P="$E/bin/pip"
$P install torch==2.8.0 torchvision==0.23.0 --extra-index-url https://download.pytorch.org/whl/cu129
$P install torch==2.8.0 numpy==1.26.4 transformers==4.51.3 diffusers==0.30.2 peft==0.5.0 einops==0.8.1 \
  datasets==3.6.0 albumentations==1.4.18 opencv-python==4.8.0.74 imageio==2.34.2 imageio-ffmpeg av==15.0.0 \
  tianshou==0.5.1 openpi-client==0.1.1 scipy==1.15.3 hydra-core omegaconf accelerate deepspeed dm_tree ftfy regex \
  sentencepiece tiktoken tyro msgpack msgpack-numpy websockets pandas pydantic termcolor loguru gymnasium timm \
  decord2 huggingface_hub wandb matplotlib click lark \
  --extra-index-url https://download.pytorch.org/whl/cu129
$P install --no-deps "$FA"
$P install --no-deps -e "$R"
$P install safetensors tokenizers "pyarrow<20" torchcodec==0.7.0 pytest h5py hdf5plugin  # openram's other deps (numpy 1.x)
"$E/bin/python" -c "import torch, transformers, diffusers, peft, flash_attn, deepspeed, numpy, groot; \
print(torch.__version__, torch.version.cuda, transformers.__version__, diffusers.__version__, peft.__version__, \
flash_attn.__version__, deepspeed.__version__, numpy.__version__)"
$P freeze > "$E/pip-freeze.txt"
echo SETUP_DONE
