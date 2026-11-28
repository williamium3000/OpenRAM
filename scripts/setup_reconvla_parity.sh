#!/usr/bin/env bash
# ~/openram/envs/reconvla_parity: the ReconVLA reference stack (torch 2.1.2 / cu121, transformers 4.43.1, deepspeed
# 0.14.5, ... as scripts/setup_reconvla_ref.sh) on Python 3.11, so the reference code and openram (>= 3.11) run in one
# process with the same kernels. Needed for bit-exact training parity: torch 2.7's flash attention differs from 2.1.2's
# (docs/models/reconvla.md). Run after setup_reconvla_ref.sh:
#   scripts/run.sh <host> reconvla_setup_parity bash scripts/setup_reconvla_parity.sh
set -euxo pipefail
source "$HOME/openram/env.sh"
export PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple  # files.pythonhosted.org: ~30 KB/s from the servers
OPENRAM=$OPENRAM_ROOT
E=$OPENRAM/envs/reconvla_parity
[ -d "$E" ] || conda create -y -p "$E" python=3.11
"$E/bin/pip" install --no-deps torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu121
"$E/bin/pip" install -r "$OPENRAM/cache/reconvla_requirements.txt"  # written by setup_reconvla_ref.sh
"$E/bin/pip" install setuptools==75.8.0 pyarrow==17.0.0  # pyarrow: openram.data (17: numpy 1.26 as pinned)
"$E/bin/python" -c "import torch, transformers, deepspeed, diffusers, pyarrow; print(torch.__version__, transformers.__version__)"
echo SETUP_DONE
