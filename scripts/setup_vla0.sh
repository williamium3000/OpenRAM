#!/usr/bin/env bash
# ~/openram/envs/<name>: a clone of the openram env plus transformers <version>, for comparing transformers releases
# on the VLA-0 reference fixtures (docs/models/vla0.md). Same torch / CUDA libraries as envs/vla0_ref.
# transformers 4.51.3 (the reference's) needs huggingface_hub < 1.0 and tokenizers < 0.22, hence clones instead of
# changing the shared openram env. Run on the server from ~/openram/repo:
#   scripts/run.sh <host> vla0_setup_tf5 bash scripts/setup_vla0.sh vla0_tf5 5.23.0
#   scripts/run.sh <host> vla0_setup_port bash scripts/setup_vla0.sh vla0 4.51.3  (+ hub 0.36.2, tokenizers 0.21.4)
set -euxo pipefail
name=$1
version=$2
OPENRAM=$HOME/openram
E=$OPENRAM/envs/$name
source "$HOME/miniconda3/etc/profile.d/conda.sh"
export CONDA_PKGS_DIRS=$OPENRAM/cache/conda_pkgs PIP_CACHE_DIR=$OPENRAM/cache/pip XDG_CACHE_HOME=$OPENRAM/cache
export PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
[ -d "$E" ] || conda create -y -p "$E" --clone "$OPENRAM/envs/openram"
extra=()
[ "$version" = 4.51.3 ] && extra=(huggingface_hub==0.36.2 tokenizers==0.21.4)
"$E/bin/pip" install "transformers==$version" "${extra[@]}"
"$E/bin/pip" install --no-deps -e "$OPENRAM/repo"
"$E/bin/python" -c "import torch, transformers, openram; print(torch.__version__, transformers.__version__)"
"$E/bin/pip" freeze > "$E/pip-freeze.txt"
echo SETUP_DONE
