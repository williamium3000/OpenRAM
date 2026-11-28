#!/usr/bin/env bash
# envs/pi05: our env (envs/openram) with openpi's torch build, torch 2.7.1+cu126 from PyPI (cuBLAS 12.6.4.1, cuDNN
# 9.5.1.17) instead of +cu128 (docs/models/pi05.md, "Parity"): with cu128 the action expert's bf16 GEMMs (10 query
# tokens) differ from openpi's PyTorch policy in the last bits (cuBLAS 12.8 picks other kernels); with cu126 our
# inference is bit-identical to it. Run after scripts/setup_server.sh:
#   scripts/run.sh <host> pi05_env bash scripts/setup_pi05.sh
set -euxo pipefail
OPENRAM=$HOME/openram
E=$OPENRAM/envs/pi05
source "$HOME/miniconda3/etc/profile.d/conda.sh"
export CONDA_PKGS_DIRS=$OPENRAM/cache/conda_pkgs PIP_CACHE_DIR=$OPENRAM/cache/pip XDG_CACHE_HOME=$OPENRAM/cache
export PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple  # PyPI's files, faster from these servers
[ -d "$E" ] || conda create -y -p "$E" --clone "$OPENRAM/envs/openram"
# PyPI's Linux wheels are the cu126 builds (with their nvidia-*-cu12 12.6 libraries); "2.7.1+cu128" would satisfy a
# plain `install torch==2.7.1`, so remove it first.
"$E/bin/python" -c "import torch, sys; sys.exit(torch.version.cuda == '12.6')" && "$E/bin/pip" uninstall -y torch torchvision
"$E/bin/pip" install torch==2.7.1 torchvision==0.22.1
"$E/bin/pip" install --no-deps -e "$OPENRAM/repo"
"$E/bin/python" -c "import torch, openram; print(torch.__version__, torch.version.cuda, torch.backends.cudnn.version())"
"$E/bin/pip" freeze > "$OPENRAM/runs/${PI05_ENV_EXP:-pi05_env}/pi05_freeze.txt"
echo SETUP_DONE
