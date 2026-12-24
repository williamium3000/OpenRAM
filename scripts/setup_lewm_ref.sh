#!/usr/bin/env bash
# LeWM reference env ~/openram/envs/lewm_ref (docs/models/lewm.md, "Reference environment"): the code that produced the
# released checkpoints, installed as its README says on the day of its release (`uv pip install
# stable-worldmodel[train,env]`), pinned:
# - lucas-maes/le-wm @bf04d3e8 (2026-04-27): the last commit before the move to Lance datasets / stable-worldmodel 0.1;
#   its model code (jepa.py, module.py) is the initial commit's (+ a device fix), the HDF5 data of the HF collection is
#   what its train.py reads, and its eval.py loads the README's converted `_object.ckpt`;
# - stable-worldmodel 0.0.6 and stable-pretraining 0.1.6 (2026-03-16 / 17, the releases current at le-wm's first commit,
#   2026-03-23: 0.1.x came two months later), every other dependency resolved by uv as of 2026-03-24 (`--exclude-newer`);
# - torch 2.7.1+cu128 / torchvision 0.22.1+cu128 (= the openram env, so our port runs on the same kernels; the
#   authors' torch is not recorded), Python 3.12 (= the openram env).
# Run on the server from ~/openram/repo:  bash scripts/setup_lewm_ref.sh
set -euxo pipefail
OPENRAM=$HOME/openram
E=$OPENRAM/envs/lewm_ref
R=$OPENRAM/third_party/le-wm
source "$HOME/miniconda3/etc/profile.d/conda.sh"
export CONDA_PKGS_DIRS=$OPENRAM/cache/conda_pkgs PIP_CACHE_DIR=$OPENRAM/cache/pip XDG_CACHE_HOME=$OPENRAM/cache
export UV_CACHE_DIR=$OPENRAM/cache/uv PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
fetch() {  # <owner/repo> <commit> <dir>: GitHub tarball, commit recorded
  [ "$(cat "$3/.commit" 2>/dev/null)" = "$2" ] && return
  mkdir -p "$3"
  curl -fsSL --retry 5 "https://codeload.github.com/$1/tar.gz/$2" | tar xz --strip-components=1 -C "$3"
  echo "$2" > "$3/.commit"
}
fetch lucas-maes/le-wm bf04d3e8c3752ac24f3692fbc5f4cf50209fa765 "$R"

[ -d "$E" ] || conda create -y -p "$E" python=3.12
conda activate "$E"
# aliyun serves ~0.25 MB/s per connection: fetch the 1 GB torch wheel in 32 parallel ranges, checked against
# download.pytorch.org's sha256 (as scripts/setup_vla0_ref.sh)
TW=$OPENRAM/cache/wheels/torch-2.7.1+cu128-cp312-cp312-manylinux_2_28_x86_64.whl
TSHA=0b64f7d0a6f2a739ed052ba959f7b67c677028c9566ce51997f9f90fe573ddaa
if ! echo "$TSHA  $TW" | sha256sum -c --status; then
  mkdir -p "$TW.parts"
  k=$(((1039245529 + 31) / 32))
  for i in $(seq 0 31); do
    curl -fsS --retry 5 -r $((i * k))-$((i * k + k - 1)) -o "$TW.parts/$i" \
      "https://mirrors.aliyun.com/pytorch-wheels/cu128/$(basename "${TW/+/%2B}")" &
  done
  wait
  for i in $(seq 0 31); do cat "$TW.parts/$i"; done > "$TW"
  rm -r "$TW.parts"
  echo "$TSHA  $TW" | sha256sum -c
fi
pip install "$TW" torchvision==0.22.1+cu128 -f https://mirrors.aliyun.com/pytorch-wheels/cu128/
# scripts/lewm_ref_requirements.txt = `uv pip compile` of "stable-worldmodel[train,env]==0.0.6 stable-pretraining==0.1.6
# torch==2.7.1 torchvision==0.22.1" against pypi.org with --exclude-newer 2026-03-24T00:00:00Z, --python-version 3.12,
# x86_64-manylinux_2_28 (the mirrors here lack upload times, so uv's cutoff cannot run on them), minus torch /
# torchvision / triton / nvidia-* (the cu128 build above brings its own)
pip install --no-deps -r scripts/lewm_ref_requirements.txt
printf '%s\n' "$R" > "$(python -c 'import site; print(site.getsitepackages()[0])')/lewm_ref.pth"  # jepa, module
python -c "import stable_worldmodel as swm, stable_pretraining as spt, torch, transformers, lightning, jepa, module; \
print(torch.__version__, transformers.__version__, lightning.__version__)"
# Copied from scripts/setup_libero.sh: the EGL userspace libraries of the server's driver (Reacher's dm_control and
# Cube's MuJoCo render through EGL; some servers ship none), used through the `sim-python` wrapper
V=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader -i 0)
NV=$OPENRAM/cache/nvidia/$V
if [ ! -f "$NV/10_nvidia.json" ]; then
  D=$OPENRAM/cache/nvidia/driver-$V
  mkdir -p "$NV"
  curl -fL --retry 3 -o "$D.run" "https://download.nvidia.com/XFree86/Linux-x86_64/$V/NVIDIA-Linux-x86_64-$V.run"
  sh "$D.run" --extract-only --target "$D"
  for f in libEGL_nvidia libnvidia-eglcore libnvidia-glcore libnvidia-glsi libnvidia-tls libnvidia-gpucomp; do
    cp "$D/$f.so.$V" "$NV/"
  done
  cp "$D"/{libEGL.so.1.1.0,libGL.so.1.7.0,libGLX.so.0,libGLdispatch.so.0,libOpenGL.so.0} "$NV/"  # matching glvnd
  ln -sf "libEGL_nvidia.so.$V" "$NV/libEGL_nvidia.so.0"
  ln -sf libEGL.so.1.1.0 "$NV/libEGL.so.1"
  ln -sf libGL.so.1.7.0 "$NV/libGL.so.1"
  echo "{\"file_format_version\": \"1.0.0\", \"ICD\": {\"library_path\": \"$NV/libEGL_nvidia.so.0\"}}" > "$NV/10_nvidia.json"
  rm -rf "$D" "$D.run"
fi
cat > "$E/bin/sim-python" <<EOF
#!/bin/sh
export MUJOCO_GL=\${MUJOCO_GL:-egl} __EGL_VENDOR_LIBRARY_FILENAMES=$NV/10_nvidia.json
export LD_LIBRARY_PATH=$NV:$E/lib\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}
exec $E/bin/python "\$@"
EOF
chmod +x "$E/bin/sim-python"
"$E/bin/sim-python" -c "import mujoco; mujoco.GLContext(64, 64).make_current(); print('EGL ok')"
pip freeze > "$E/pip-freeze.txt"
echo SETUP_DONE
