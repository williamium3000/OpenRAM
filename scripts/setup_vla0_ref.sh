#!/usr/bin/env bash
# VLA-0 reference env ~/openram/envs/vla0_ref (docs/models/vla0.md): NVlabs/vla0 and its RoboVerse library, LIBERO
# and the simulator in one Python 3.10 env, as their README install (`PIP_REQ_EXTRAS=qwen,libero pip install -e .`,
# then RoboVerse with `lerobot`) but pinned and without their setup.py post-install hooks (which clone LIBERO and
# egl_probe unpinned, conda-install cmake / ffmpeg into the env and run `pre-commit install`):
# - vla0 @b78db19 (model / eval code identical to the v1.0.0 release c4f3b5b); lerobot @f396527 (0.1.0, LeRobot v2.1
#   API: the submodule pin of that release, "tested (original)" in their README; the later bump c55fbe1 = 0.4.3);
# - the versions their setup.py / docker/init.sh force last: torch 2.7.1 / torchvision 0.22.1 (here the cu128 build of
#   our other envs: their PyPI pin is the cu126 build), transformers 4.51.3, numpy 1.26.4, datasets 3.5.0, peft 0.15.1,
#   accelerate 1.6.0, qwen-vl-utils 0.0.10;
# - LIBERO @8f1084e (shared third_party/LIBERO, as scripts/setup_libero.sh, which clones it; same torch.load patch as their setup.py),
#   robosuite 1.4.0, mujoco 3.3.2 (robosuite allows any; theirs is unknown, 3.3.2 is our other LIBERO envs').
#   Their LIBERO requirements.txt (robomimic, wandb, hydra, ...) is not installed: the eval does not import it.
# vla0 and RoboVerse are put on sys.path by a .pth file (= their editable installs). The eval resolves
# `Qwen/Qwen2.5-VL-3B-Instruct` relative to its working directory (the vla0 clone), so `Qwen` there links to
# ~/openram/models/Qwen; `physical-intelligence/libero` metadata comes from $HF_LEROBOT_HOME (sim-python sets it).
# openram needs Python >= 3.11, so parity scripts import it here through PYTHONPATH=~/openram/repo.
# Weights: scripts/download_vla0_assets.sh. Run on the server from ~/openram/repo:
#   scripts/run.sh <host> vla0_setup bash scripts/setup_vla0_ref.sh
set -euxo pipefail
OPENRAM=$HOME/openram
E=$OPENRAM/envs/vla0_ref
V=$OPENRAM/third_party/vla0
LR=$V/libs/RoboVerse/libs/lerobot
L=$OPENRAM/third_party/LIBERO
source "$HOME/miniconda3/etc/profile.d/conda.sh"
export CONDA_PKGS_DIRS=$OPENRAM/cache/conda_pkgs PIP_CACHE_DIR=$OPENRAM/cache/pip XDG_CACHE_HOME=$OPENRAM/cache
export PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple  # PyPI itself crawls (~80 KB/s) for some files
unset PIP_REQ_EXTRAS
WHEELS=(-f https://mirrors.aliyun.com/pytorch-wheels/cu128/)

fetch() {  # <owner/repo> <commit> <dir>: GitHub tarball (git clone over https is flaky from <host>), commit recorded
  [ "$(cat "$3/.commit" 2>/dev/null)" = "$2" ] && return
  mkdir -p "$3"
  curl -fsSL --retry 5 "https://codeload.github.com/$1/tar.gz/$2" | tar xz --strip-components=1 -C "$3"
  echo "$2" > "$3/.commit"
}
fetch NVlabs/vla0 b78db19eda67b02844fe82b8929e1f94de7f2dcc "$V"
fetch huggingface/lerobot f39652707caed42a7cd5ab36066da5663b9565eb "$LR"
[ -d "$L" ] || fetch Lifelong-Robot-Learning/LIBERO 8f1084e3132a39270c3a13ebe37270a43ece2a01 "$L"
sed -i 's/init_states = torch.load(init_states_path)$/init_states = torch.load(init_states_path, weights_only=False)/' \
  "$L/libero/libero/benchmark/__init__.py"
grep -q "torch.load(init_states_path, weights_only=False)" "$L/libero/libero/benchmark/__init__.py"
ln -sfn "$OPENRAM/models/Qwen" "$V/Qwen"

[ -d "$E" ] || conda create -y -p "$E" python=3.10
conda activate "$E"
# aliyun serves ~0.5 MB/s per connection to <host>: fetch the 1 GB torch wheel in 32 parallel ranges and check it
# against download.pytorch.org's sha256.
TW=$OPENRAM/cache/wheels/torch-2.7.1+cu128-cp310-cp310-manylinux_2_28_x86_64.whl
TSHA=d6c3cba198dc93f93422a8545f48a6697890366e4b9701f54351fc27e2304bd3
if ! echo "$TSHA  $TW" | sha256sum -c --status; then
  mkdir -p "$TW.parts"
  k=$(((1039365846 + 31) / 32))
  for i in $(seq 0 31); do
    curl -fsS --retry 5 -r $((i * k))-$((i * k + k - 1)) -o "$TW.parts/$i" \
      "https://mirrors.aliyun.com/pytorch-wheels/cu128/$(basename "${TW/+/%2B}")" &
  done
  wait
  for i in $(seq 0 31); do cat "$TW.parts/$i"; done > "$TW"
  rm -r "$TW.parts"
  echo "$TSHA  $TW" | sha256sum -c
fi
pip install "$TW" torchvision==0.22.1+cu128 "${WHEELS[@]}"
pip install -e "$LR" "${WHEELS[@]}"
# vla0 / RoboVerse requirements (setup.py install_requires + extras, unpinned there unless pinned here), then the pins
# their setup.py forces after lerobot
pip install "${WHEELS[@]}" torch==2.7.1+cu128 torchvision==0.22.1+cu128 transformers==4.51.3 numpy==1.26.4 \
  datasets==3.5.0 peft==0.15.1 accelerate==1.6.0 qwen-vl-utils==0.0.10 yacs==0.1.8 tqdm tensorboardx tbparse einops \
  h5py scipy trimesh zarr matplotlib imageio imageio-ffmpeg==0.4.7 opencv-python==4.11.0.86 \
  opencv-python-headless==4.11.0.86 setuptools==80.9.0
# opencv >= 4.12 needs numpy 2; imageio-ffmpeg 0.4.7 imports pkg_resources (gone in setuptools 81): without it imageio
# silently falls back to PyAV for the eval videos, which fails with av 17 (theirs are ffmpeg 4.2.2 = imageio-ffmpeg's)
pip install "${WHEELS[@]}" robosuite==1.4.0 bddl==1.0.1 easydict==1.9 gym==0.25.2 future cloudpickle mujoco==3.3.2 \
  numpy==1.26.4
pip install --no-deps -e "$L" --config-settings editable_mode=compat  # path-based: libero/ has no __init__.py
printf '%s\n%s\n' "$V" "$V/libs/RoboVerse" > "$(python -c 'import site; print(site.getsitepackages()[0])')/vla0_ref.pth"

# Copied from scripts/setup_libero.sh: LIBERO config, NVIDIA EGL userspace libraries of this host's driver, launcher.
mkdir -p "$OPENRAM/cache/libero"
B=$L/libero/libero
[ -f "$OPENRAM/cache/libero/config.yaml" ] || cat > "$OPENRAM/cache/libero/config.yaml" <<EOF
benchmark_root: $B
bddl_files: $B/bddl_files
init_states: $B/init_files
datasets: $L/libero/datasets
assets: $B/assets
EOF
DRV=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader -i 0)
NV=$OPENRAM/cache/nvidia/$DRV
if [ ! -f "$NV/10_nvidia.json" ]; then
  D=$OPENRAM/cache/nvidia/driver-$DRV
  mkdir -p "$NV"
  curl -fL --retry 3 -o "$D.run" "https://download.nvidia.com/XFree86/Linux-x86_64/$DRV/NVIDIA-Linux-x86_64-$DRV.run"
  sh "$D.run" --extract-only --target "$D"
  for f in libEGL_nvidia libnvidia-eglcore libnvidia-glcore libnvidia-glsi libnvidia-tls libnvidia-gpucomp; do
    cp "$D/$f.so.$DRV" "$NV/"
  done
  cp "$D"/{libEGL.so.1.1.0,libGL.so.1.7.0,libGLX.so.0,libGLdispatch.so.0,libOpenGL.so.0} "$NV/"
  ln -sf "libEGL_nvidia.so.$DRV" "$NV/libEGL_nvidia.so.0"
  ln -sf libEGL.so.1.1.0 "$NV/libEGL.so.1"
  ln -sf libGL.so.1.7.0 "$NV/libGL.so.1"
  echo "{\"file_format_version\": \"1.0.0\", \"ICD\": {\"library_path\": \"$NV/libEGL_nvidia.so.0\"}}" > "$NV/10_nvidia.json"
  rm -rf "$D" "$D.run"
fi
cat > "$E/bin/sim-python" <<EOF
#!/bin/sh
export LIBERO_CONFIG_PATH=$OPENRAM/cache/libero MUJOCO_GL=\${MUJOCO_GL:-egl} __EGL_VENDOR_LIBRARY_FILENAMES=$NV/10_nvidia.json
export HF_LEROBOT_HOME=$OPENRAM/data/lerobot
export LD_LIBRARY_PATH=$NV:$E/lib\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}
exec $E/bin/python "\$@"
EOF
chmod +x "$E/bin/sim-python"

"$E/bin/sim-python" -c "import libero.libero.benchmark, robosuite, mujoco, transformers, torch, numpy, lerobot, roboverse, \
rv_train.models; print(mujoco.__version__, transformers.__version__, torch.__version__, numpy.__version__)"
pip freeze > "$E/pip-freeze.txt"
echo SETUP_DONE
