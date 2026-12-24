#!/usr/bin/env bash
# ~/openram/envs/starvla_parity: the StarVLA reference server stack (torch 2.6.0 / cu124, flash-attn 2.7.4.post1,
# transformers 4.57.0, accelerate 1.5.2, deepspeed 0.16.9, ... as scripts/setup_starvla_ref.sh) on Python 3.11, so the
# reference code and openram (>= 3.11) run in one process with the same kernels (as scripts/setup_reconvla_parity.sh).
# The cp311 flash-attn wheel comes from GitHub releases via <host> (as the cp310 one). Run after setup_starvla_ref.sh:
#   scripts/run.sh <host> starvla_setup_parity bash scripts/setup_starvla_parity.sh
set -euxo pipefail
source "$HOME/openram/env.sh"
export PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
OPENRAM=$OPENRAM_ROOT
E=$OPENRAM/envs/starvla_parity
FA=$OPENRAM/cache/wheels/flash_attn-2.7.4.post1+cu12torch2.6cxx11abiFALSE-cp311-cp311-linux_x86_64.whl
echo "58853b28a5a926cae14402bfd8d4d93a45ebf8f9e79533f37ab09d0d77a99c05  $FA" | sha256sum -c
[ -d "$E" ] || conda create -y -p "$E" python=3.11
"$E/bin/pip" install torch==2.6.0 torchvision==0.21.0
"$E/bin/pip" install -r "$OPENRAM/third_party/starVLA/f18fbc2/requirements.txt" torch==2.6.0
"$E/bin/pip" install --no-deps "$FA"
"$E/bin/pip" install safetensors tokenizers torchcodec==0.2.1 pytest  # openram's other deps (torchcodec 0.2: torch 2.6)
"$E/bin/python" -c "import torch, transformers, flash_attn, deepspeed, pyarrow, tokenizers; print(torch.__version__, \
torch.version.cuda, transformers.__version__, flash_attn.__version__, deepspeed.__version__)"
"$E/bin/pip" freeze > "$E/pip-freeze.txt"
echo SETUP_DONE
