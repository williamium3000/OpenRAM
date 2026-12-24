#!/usr/bin/env bash
# CALVIN simulator env ~/openram/envs/calvin for the ReconVLA reference eval (docs/models/reconvla.md): official CALVIN
# installed as its install.sh does (Python 3.8, numpy 1.23.5 per the ReconVLA README), with ReconVLA's evaluation/
# copied over calvin_agent/evaluation (as their README says). CALVIN's own requirements are unpinned: the resolved
# versions are written to envs/calvin/frozen.txt. Data: the eval builds the env D simulator from
# task_ABC_D/validation/.hydra/merged_config.yaml only (no frames); the official zip is 555 GB, so the file comes from a
# pinned vendored copy (7 public repos carry byte-identical copies; sha256 checked). Rendering: PyBullet EGL on the GPU
# (`use_egl: true` there), through the driver's EGL libraries (as scripts/setup_libero.sh). Run python in the env through
# envs/calvin/bin/sim-python. Run on the server:
#   scripts/run.sh <host> reconvla_calvin bash scripts/setup_calvin.sh
set -euxo pipefail
source "$HOME/openram/env.sh"
export PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple  # files.pythonhosted.org: ~30 KB/s from the servers
OPENRAM=$OPENRAM_ROOT
E=$OPENRAM/envs/calvin
C=$OPENRAM/third_party/calvin
R=$OPENRAM/third_party/ReconVLA  # scripts/setup_reconvla_ref.sh

# GitHub is flaky from <host>: if this clone fails, clone (with --recurse-submodules) elsewhere and rsync it to $C.
[ -d "$C" ] || git clone https://github.com/mees/calvin.git "$C"
git -C "$C" checkout -q fa03f01f19c65920e18cf37398a9ce859274af76
git -C "$C" submodule update --init --recursive  # calvin_env 1431a46, calvin_env/tacto dd53360
git -C "$C/calvin_env" rev-parse HEAD

[ -d "$E" ] || conda create -y -p "$E" python=3.8
conda activate "$E"  # MulticoreTSNE's build calls `cmake` from PATH
pip install wheel cmake==3.18.4.post1 setuptools==57.5.0 numpy==1.23.5  # install.sh: cmake==3.18.4 (only .post1 exists)
# calvin_models pins torch==1.13.1; the eval client only imports it, so the CPU wheel.
pip install --no-deps torch==1.13.1+cpu torchvision==0.14.1+cpu --index-url https://download.pytorch.org/whl/cpu
pip install typing_extensions requests pillow  # their deps, from the mirror
pip install --no-build-isolation pyhash==0.9.3  # its setup.py needs setuptools < 58
# tacto's requirements pull a PyOpenGL fork from GitHub (pyrender headless); install them explicitly, the fork from
# $OPENRAM/cache/pyopengl-76d1261.tar.gz (codeload.github.com/mmatl/pyopengl/tar.gz/76d1261adee2d3fd99b418e75b0416bb7d2865e6).
pip install "$OPENRAM/cache/pyopengl-76d1261.tar.gz"
pip install -r <(grep -v pyopengl "$C/calvin_env/tacto/requirements/requirements.txt")
pip install --no-deps -e "$C/calvin_env/tacto"
pip install -e "$C/calvin_env"
pip install -e "$C/calvin_models"
pip install numpy==1.23.5
cp "$R"/evaluation/*.py "$R"/evaluation/*.sh "$R"/evaluation/question.json "$C/calvin_models/calvin_agent/evaluation/"
pip freeze > "$E/frozen.txt"

V=$OPENRAM/data/calvin/task_ABC_D/validation/.hydra
mkdir -p "$V"
# GitHub is flaky from <host>: if this fails, fetch the file elsewhere and copy it to $V.
[ -f "$V/merged_config.yaml" ] || curl -fL --retry 5 -o "$V/merged_config.yaml" \
  https://raw.githubusercontent.com/2toinf/X-VLA/d622be65d5a29a540eb4a3e3a002db8fbdc7165c/evaluation/calvin/ABC_D/validation/.hydra/merged_config.yaml
echo "75c1c15067e4bd543d1b69a654769836f6cbbf55c4e44ae30da255c45609523f  $V/merged_config.yaml" | sha256sum -c

# Copied from scripts/setup_libero.sh: the driver's EGL / GL userspace libraries (the servers ship none).
D_V=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader -i 0)
NV=$OPENRAM/cache/nvidia/$D_V
if [ ! -f "$NV/10_nvidia.json" ]; then
  D=$OPENRAM/cache/nvidia/driver-$D_V
  mkdir -p "$NV"
  curl -fL --retry 3 -o "$D.run" "https://download.nvidia.com/XFree86/Linux-x86_64/$D_V/NVIDIA-Linux-x86_64-$D_V.run"
  sh "$D.run" --extract-only --target "$D"
  for f in libEGL_nvidia libnvidia-eglcore libnvidia-glcore libnvidia-glsi libnvidia-tls libnvidia-gpucomp; do
    cp "$D/$f.so.$D_V" "$NV/"
  done
  cp "$D"/{libEGL.so.1.1.0,libGL.so.1.7.0,libGLX.so.0,libGLdispatch.so.0,libOpenGL.so.0} "$NV/"
  ln -sf "libEGL_nvidia.so.$D_V" "$NV/libEGL_nvidia.so.0"
  ln -sf libEGL.so.1.1.0 "$NV/libEGL.so.1"
  ln -sf libGL.so.1.7.0 "$NV/libGL.so.1"
  echo "{\"file_format_version\": \"1.0.0\", \"ICD\": {\"library_path\": \"$NV/libEGL_nvidia.so.0\"}}" > "$NV/10_nvidia.json"
  rm -rf "$D" "$D.run"
fi
# PyBullet's EGL plugin renders on EGL device EGL_VISIBLE_DEVICES (the reference script sets 0; set it to your GPU).
cat > "$E/bin/sim-python" <<EOF2
#!/bin/sh
export __EGL_VENDOR_LIBRARY_FILENAMES=$NV/10_nvidia.json LD_LIBRARY_PATH=$NV\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}
exec $E/bin/python "\$@"
EOF2
chmod +x "$E/bin/sim-python"
echo SETUP_DONE
