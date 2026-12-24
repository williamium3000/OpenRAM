#!/usr/bin/env bash
# Cosmos Policy reference (docs/models/cosmos_policy.md), pinned, under ~/openram:
# - third_party/cosmos-policy/18a2acc: NVlabs/cosmos-policy HEAD (2026-01-22; the only public history, the LIBERO
#   checkpoint was released with it).
# - envs/cosmos_ref (Python 3.10.18, one of the two versions their LIBERO.md reports results with): exactly their
#   uv.lock with `--extra cu128 --group libero` (torch 2.7.0+cu128, transformer-engine 2.2, flash-attn 2.7.3, natten
#   0.21.0, PyPI libero 0.1.1, robosuite 1.4.0, mujoco 3.3.2, ...) + cosmos_policy itself. TE / flash-attn / natten
#   come from GitHub releases (nvidia-cosmos/cosmos-dependencies v1.2.0), unreachable from <host>: fetch them on a
#   host with GitHub into ~/openram/cache/wheels/cosmos_policy and rsync them here first. The reference runs its LIBERO
#   eval in-process, so this env is also the simulator env (`sim-python`) of our closed-loop parity.
# - envs/cosmos_parity (Python 3.12): our side of the parity runs, with the reference's torch 2.7.0+cu128 / torchvision
#   0.22.0 / Pillow 12.0.0 (bit parity: same kernels, same JPEG / resize code) and openram (editable).
# Run on the server from ~/openram/repo:
#   scripts/run.sh <host> cosmos_setup bash scripts/setup_cosmos_policy_ref.sh
set -euxo pipefail
OPENRAM=$HOME/openram
R=$OPENRAM/third_party/cosmos-policy/18a2acc
E=$OPENRAM/envs/cosmos_ref
P=$OPENRAM/envs/cosmos_parity
W=$OPENRAM/cache/wheels/cosmos_policy
LOG=$OPENRAM/runs/cosmos_setup
source "$HOME/miniconda3/etc/profile.d/conda.sh"
export CONDA_PKGS_DIRS=$OPENRAM/cache/conda_pkgs PIP_CACHE_DIR=$OPENRAM/cache/pip XDG_CACHE_HOME=$OPENRAM/cache UV_CACHE_DIR=$OPENRAM/cache/uv
export PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple UV_DEFAULT_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple UV_HTTP_TIMEOUT=900
TORCH_WHEELS=https://mirrors.aliyun.com/pytorch-wheels/cu128/
mkdir -p "$LOG"

if [ "$(cat "$R/.commit" 2>/dev/null)" != 18a2accadf4e7a3531e56754102af5a24d2316da ]; then
  mkdir -p "$R"
  curl -fsSL --retry 5 https://codeload.github.com/NVlabs/cosmos-policy/tar.gz/18a2accadf4e7a3531e56754102af5a24d2316da \
    | tar xz --strip-components=1 -C "$R"
  echo 18a2accadf4e7a3531e56754102af5a24d2316da > "$R/.commit"
fi
for f in flash_attn-2.7.3 transformer_engine-2.2 natten-0.21.0; do python3 -c "import zipfile, glob; \
  zipfile.ZipFile(glob.glob('$W/$f+cu128.torch27-cp310-cp310-linux_x86_64.whl')[0]).testzip()"; done

# ---- cosmos_ref ----
[ -d "$E" ] || conda create -y -p "$E" python=3.10.18
"$E/bin/pip" install uv==0.8.12 "cmake<4"  # their Docker image's uv; cmake builds (hf-)egl-probe (CMake 4 rejects its CMakeLists)
export PATH=$E/bin:$PATH
UV=$E/bin/uv
(cd "$R" && "$UV" export --frozen --extra cu128 --group libero --no-dev --no-emit-project --no-hashes --python 3.10 \
  -o "$LOG/cosmos_ref_requirements.txt")
# --no-deps: the locked set is complete, and their `override-dependencies` (numpy >= 2) contradicts megatron-core's pin
"$UV" pip install --python "$E/bin/python" --no-deps --index-strategy unsafe-best-match -f "$W" -f "$TORCH_WHEELS" \
  -r "$LOG/cosmos_ref_requirements.txt"
"$UV" pip install --python "$E/bin/python" --no-deps -e "$R"
# PyPI libero 0.1.1 asks for its paths on first import unless $LIBERO_CONFIG_PATH/config.yaml exists.
B=$("$E/bin/python" -c "import importlib.util, os; print(os.path.dirname(importlib.util.find_spec('libero.libero').origin))")
# Its wheel has no assets (it would fetch lerobot/libero-assets into ~/.cache): use official LIBERO's (8f1084e,
# scripts/setup_libero.sh), which its scene loader expects inside the package.
ln -sfn "$OPENRAM/third_party/LIBERO/libero/libero/assets" "$B/assets"
mkdir -p "$OPENRAM/cache/libero_cosmos"
cat > "$OPENRAM/cache/libero_cosmos/config.yaml" <<EOF
benchmark_root: $B
bddl_files: $B/bddl_files
init_states: $B/init_files
datasets: $B/../datasets
assets: $B/assets
EOF
NV=$OPENRAM/cache/nvidia/$(nvidia-smi --query-gpu=driver_version --format=csv,noheader -i 0)
test -f "$NV/10_nvidia.json"  # EGL userspace of this driver (scripts/setup_libero.sh)
cat > "$E/bin/sim-python" <<EOF
#!/bin/sh
export LIBERO_CONFIG_PATH=$OPENRAM/cache/libero_cosmos MUJOCO_GL=\${MUJOCO_GL:-egl} __EGL_VENDOR_LIBRARY_FILENAMES=$NV/10_nvidia.json
export LD_LIBRARY_PATH=$NV:$E/lib\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}
exec $E/bin/python "\$@"
EOF
chmod +x "$E/bin/sim-python"
"$E/bin/sim-python" -c "
import torch, transformer_engine, robosuite, mujoco, PIL, numpy
from libero.libero import benchmark
import cosmos_policy.experiments.robot.cosmos_utils
print(torch.__version__, torch.version.cuda, transformer_engine.__version__, mujoco.__version__, PIL.__version__, numpy.__version__)"
"$UV" pip freeze --python "$E/bin/python" > "$LOG/cosmos_ref_freeze.txt"

# ---- cosmos_parity ----
[ -d "$P" ] || conda create -y -p "$P" python=3.12
"$UV" pip install --python "$P/bin/python" --index-strategy unsafe-best-match -f "$TORCH_WHEELS" \
  torch==2.7.0+cu128 torchvision==0.22.0+cu128 -e "$OPENRAM/repo[dev]"
"$UV" pip install --python "$P/bin/python" pillow==12.0.0  # the reference's (openram asks >= 13: ReconVLA's)
"$P/bin/python" -c "import torch, torchvision, PIL, openram; print(torch.__version__, torchvision.__version__, PIL.__version__)"
"$UV" pip freeze --python "$P/bin/python" > "$LOG/cosmos_parity_freeze.txt"
echo SETUP_DONE
