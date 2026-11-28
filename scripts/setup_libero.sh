#!/usr/bin/env bash
# LIBERO simulator env ~/openram/envs/libero (plan §4.8: simulators run in their own process and env). It mirrors the
# FastWAM reference eval env (FastWAM README): Python 3.10, FastWAM and its pinned deps, official LIBERO with its
# robosuite 1.4.0, then mujoco 3.3.2 (the version LIBERO-fastwam was regenerated with). Our eval runs only the
# simulator here; FastWAM is installed so the reference eval and the adapter parity script run in the same env.
# Run Python in it through envs/libero/bin/sim-python, which sets up LIBERO's config and MuJoCo's GPU rendering.
# GitHub is reachable from <host> only: clone there, then `rsync -a ~/openram/third_party/LIBERO/ <host>:...`.
#   scripts/run.sh <host> setup_libero bash scripts/setup_libero.sh
set -euxo pipefail
OPENRAM=$HOME/openram
E=$OPENRAM/envs/libero
L=$OPENRAM/third_party/LIBERO
source "$HOME/miniconda3/etc/profile.d/conda.sh"
export CONDA_PKGS_DIRS=$OPENRAM/cache/conda_pkgs PIP_CACHE_DIR=$OPENRAM/cache/pip XDG_CACHE_HOME=$OPENRAM/cache
WHEELS=(-f https://mirrors.aliyun.com/pytorch-wheels/cu128/)

[ -d "$L" ] || git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git "$L"
git -C "$L" checkout -q 8f1084e3132a39270c3a13ebe37270a43ece2a01

[ -d "$E" ] || conda create -y -p "$E" python=3.10
conda activate "$E"
pip install torch==2.7.1+cu128 torchvision==0.22.1+cu128 "${WHEELS[@]}"
pip install -e "$OPENRAM/third_party/FastWAM" "${WHEELS[@]}"
# LIBERO's requirements.txt pins a whole training stack; the simulator needs only these (versions as pinned there).
pip install robosuite==1.4.0 bddl==1.0.1 easydict==1.9 gym==0.25.2 cloudpickle future matplotlib
pip install mujoco==3.3.2
pip install --no-deps -e "$L" --config-settings editable_mode=compat  # path-based: libero/ has no __init__.py
# Our adapter loads init states through LIBERO's own loader, whose torch.load needs weights_only=False on torch >= 2.6
# (as ImageWAM's install script patches it).
sed -i 's/init_states = torch.load(init_states_path)$/init_states = torch.load(init_states_path, weights_only=False)/' \
  "$L/libero/libero/benchmark/__init__.py"
grep -q "torch.load(init_states_path, weights_only=False)" "$L/libero/libero/benchmark/__init__.py"

# LIBERO prompts for its paths on first import unless $LIBERO_CONFIG_PATH/config.yaml exists.
mkdir -p "$OPENRAM/cache/libero"
B=$L/libero/libero
cat > "$OPENRAM/cache/libero/config.yaml" <<EOF
benchmark_root: $B
bddl_files: $B/bddl_files
init_states: $B/init_files
datasets: $L/libero/datasets
assets: $B/assets
EOF

# MuJoCo renders through EGL on the GPU (software rendering is ~300x slower). The servers' driver ships no GL / EGL
# userspace libraries, so take them from the installer of the same driver version (no root needed) and point glvnd
# at them. EGL renders on the GPU in CUDA_VISIBLE_DEVICES (robosuite picks EGL device = its index).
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
# MUJOCO_GL=osmesa (ImageWAM's eval wrapper default) renders on the CPU instead, with the OSMesa of conda-forge's
# mesalib 24.3 (the last release that ships it) in its own env; the wrapper's libosmesa6 apt package needs root.
[ -d "$OPENRAM/envs/osmesa" ] || conda create -y -p "$OPENRAM/envs/osmesa" -c conda-forge mesalib=24.3.4
cat > "$E/bin/sim-python" <<EOF
#!/bin/sh
export LIBERO_CONFIG_PATH=$OPENRAM/cache/libero MUJOCO_GL=\${MUJOCO_GL:-egl} __EGL_VENDOR_LIBRARY_FILENAMES=$NV/10_nvidia.json
export LD_LIBRARY_PATH=$NV:$E/lib\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}
[ "\$MUJOCO_GL" = osmesa ] && export PYOPENGL_PLATFORM=osmesa LD_LIBRARY_PATH=\$LD_LIBRARY_PATH:$OPENRAM/envs/osmesa/lib
exec $E/bin/python "\$@"
EOF
chmod +x "$E/bin/sim-python"
"$E/bin/sim-python" -c "import libero.libero.benchmark, robosuite, mujoco; print(mujoco.__version__)"
echo SETUP_DONE
