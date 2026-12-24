#!/usr/bin/env bash
# StarVLA reference envs (docs/models/starvla.md), as their LIBERO README: a policy-server env and a separate LIBERO
# client env (Python 3.10 both), talking over a websocket.
# - Code: starVLA tarballs at the last commit before each released LIBERO checkpoint was uploaded (their own advice:
#   use the checkpoint-time code), one directory per commit under third_party/starVLA/<commit7>:
#     2318d9d (2025-10-27): Qwen2.5-VL-{OFT,GR00T,FAST}-LIBERO-4in1 (uploaded 2025-10-28)
#     4924ce3 (2025-12-16): Qwen3-VL-PI-LIBERO-4in1 (2025-12-17)
#     f18fbc2 (2025-12-25): Qwen3-VL-OFT-LIBERO-4in1 (2025-12-30)
#   Their requirements.txt is the same at the three commits (f18fbc2 only adds tyro / websockets / setuptools pins).
# - starvla_ref (server): their requirements.txt of f18fbc2, plus torch 2.6.0 (torchvision 0.21.0 is pinned; the PyPI
#   build is cu124, their requirements comment) and flash-attn 2.7.4.post1 (their comment; the released Qwen configs
#   use attn_implementation flash_attention_2). The flash-attn wheel comes from GitHub releases, which <host> cannot
#   reach: fetch it on <host> into ~/openram/cache/wheels and rsync it here first.
# - starvla_libero (client): LIBERO @8f1084e (shared third_party/LIBERO) with robosuite 1.4.0 / bddl / gym as its
#   requirements.txt, mujoco 3.2.3 (their later install_libero.sh), numpy 1.24.4 + tyro matplotlib mediapy websockets
#   msgpack (their README), plus what the client imports (imageio, opencv, omegaconf, requests, torch for LIBERO's
#   init-state torch.load). `sim-python` there sets the EGL / LIBERO config like our other LIBERO envs.
# Run on the server from ~/openram/repo:
#   scripts/run.sh <host> starvla_setup bash scripts/setup_starvla_ref.sh
set -euxo pipefail
OPENRAM=$HOME/openram
S=$OPENRAM/envs/starvla_ref
C=$OPENRAM/envs/starvla_libero
L=$OPENRAM/third_party/LIBERO
source "$HOME/miniconda3/etc/profile.d/conda.sh"
export CONDA_PKGS_DIRS=$OPENRAM/cache/conda_pkgs PIP_CACHE_DIR=$OPENRAM/cache/pip XDG_CACHE_HOME=$OPENRAM/cache
export PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple

fetch() {  # Copied from scripts/setup_vla0_ref.sh
  [ "$(cat "$3/.commit" 2>/dev/null)" = "$2" ] && return
  mkdir -p "$3"
  curl -fsSL --retry 5 "https://codeload.github.com/$1/tar.gz/$2" | tar xz --strip-components=1 -C "$3"
  echo "$2" > "$3/.commit"
}
for c in 2318d9dad11f20d4d2d592e12b8d87b1ee57a870 4924ce312b47c063bb74c099a05d4e4a6d7a9f52 \
  f18fbc22c317dd1810839cb621632ac45add93f1; do
  fetch starVLA/starVLA $c "$OPENRAM/third_party/starVLA/${c:0:7}"
done
[ -d "$L" ] || fetch Lifelong-Robot-Learning/LIBERO 8f1084e3132a39270c3a13ebe37270a43ece2a01 "$L"

FA=$OPENRAM/cache/wheels/flash_attn-2.7.4.post1+cu12torch2.6cxx11abiFALSE-cp310-cp310-linux_x86_64.whl
echo "ffe17686fa1a0f288de9eae7c32af209d32a27b037ef28614f042b377af5b15a  $FA" | sha256sum -c
[ -d "$S" ] || conda create -y -p "$S" python=3.10
conda activate "$S"
pip install torch==2.6.0 torchvision==0.21.0
pip install -r "$OPENRAM/third_party/starVLA/f18fbc2/requirements.txt" torch==2.6.0
pip install --no-deps "$FA"
python -c "import torch, transformers, accelerate, deepspeed, flash_attn, numpy; print(torch.__version__, \
torch.version.cuda, transformers.__version__, accelerate.__version__, deepspeed.__version__, flash_attn.__version__, \
numpy.__version__)"
pip freeze > "$S/pip-freeze.txt"
conda deactivate

[ -d "$C" ] || conda create -y -p "$C" python=3.10
conda activate "$C"
pip install torch==2.6.0 robosuite==1.4.0 bddl==1.0.1 easydict==1.9 gym==0.25.2 future==0.18.2 cloudpickle==2.1.0 \
  mujoco==3.2.3 tyro matplotlib mediapy websockets msgpack imageio imageio-ffmpeg opencv-python-headless==4.10.0.84 \
  omegaconf requests tqdm termcolor rich numpy==1.24.4  # termcolor: robosuite 1.4.0 imports it, unlisted;
# rich: the client imports starVLA.model.tools, whose logger uses rich
pip install --no-deps -e "$L" --config-settings editable_mode=compat  # path-based: libero/ has no __init__.py

# Copied from scripts/setup_vla0_ref.sh: LIBERO config and the NVIDIA EGL userspace libraries (already fetched there).
B=$L/libero/libero
mkdir -p "$OPENRAM/cache/libero"
[ -f "$OPENRAM/cache/libero/config.yaml" ] || cat > "$OPENRAM/cache/libero/config.yaml" <<EOF
benchmark_root: $B
bddl_files: $B/bddl_files
init_states: $B/init_files
datasets: $L/libero/datasets
assets: $B/assets
EOF
NV=$OPENRAM/cache/nvidia/$(nvidia-smi --query-gpu=driver_version --format=csv,noheader -i 0)
test -f "$NV/10_nvidia.json"
cat > "$C/bin/sim-python" <<EOF
#!/bin/sh
export LIBERO_CONFIG_PATH=$OPENRAM/cache/libero MUJOCO_GL=\${MUJOCO_GL:-egl} __EGL_VENDOR_LIBRARY_FILENAMES=$NV/10_nvidia.json
export LD_LIBRARY_PATH=$NV:$C/lib\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}
exec $C/bin/python "\$@"
EOF
chmod +x "$C/bin/sim-python"
"$C/bin/sim-python" -c "import libero.libero.benchmark, robosuite, mujoco, numpy, tyro, websockets, msgpack, omegaconf; \
print(mujoco.__version__, numpy.__version__)"
pip freeze > "$C/pip-freeze.txt"
echo SETUP_DONE
