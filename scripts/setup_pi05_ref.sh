#!/usr/bin/env bash
# pi0.5 reference (docs/models/pi05.md): openpi @215abfb (Apache-2.0) and its LIBERO eval, pinned, under ~/openram.
# - third_party/openpi: openpi + its LIBERO submodule (f78abd6; = our LIBERO 8f1084e minus 3 README / download commits),
#   as tarballs of those commits (each tree's .commit file).
# - envs/pi05_ref (Python 3.11): the model side, JAX and PyTorch, exactly openpi's uv.lock (`uv export`), with the
#   transformers 4.53.2 patch of the PyTorch port copied into the env's transformers (as openpi's README does).
# - envs/pi05_libero (Python 3.8): openpi's LIBERO client, exactly its Dockerfile's `uv pip sync` (examples/libero +
#   LIBERO requirements, openpi-client's unpinned deps pinned). Run through envs/pi05_libero/bin/
#   sim-python (LIBERO config, MuJoCo EGL on the GPU in CUDA_VISIBLE_DEVICES, openpi's PYTHONPATH).
# - models/{openpi-assets,big_vision}/...: released pi05_libero / pi05_base (JAX, fp32) and the PaliGemma tokenizer,
#   pinned by GCS generation (scripts/download_pi05_assets.py); models/openpi-assets/checkpoints/pi05_libero_pytorch:
#   pi05_libero converted by openpi's own script (bf16, its default) + the norm stats it fails to copy.
# Installed versions are recorded in ~/openram/runs/<exp>/{pi05_ref,pi05_libero}_freeze.txt. Run on the server:
#   scripts/run.sh <host> pi05_setup bash scripts/setup_pi05_ref.sh
set -euxo pipefail
OPENRAM=$HOME/openram
O=$OPENRAM/third_party/openpi
E=$OPENRAM/envs/pi05_ref
C=$OPENRAM/envs/pi05_libero
M=$OPENRAM/models
LOG=$OPENRAM/runs/${PI05_SETUP_EXP:-pi05_setup}
source "$HOME/miniconda3/etc/profile.d/conda.sh"
export CONDA_PKGS_DIRS=$OPENRAM/cache/conda_pkgs PIP_CACHE_DIR=$OPENRAM/cache/pip XDG_CACHE_HOME=$OPENRAM/cache UV_CACHE_DIR=$OPENRAM/cache/uv
# PyPI itself downloads at ~1 MB/s from <host>; its tuna mirror serves the same files at ~60 MB/s.
export PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple UV_DEFAULT_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple
mkdir -p "$LOG"

# Source trees as GitHub tarballs of the pinned commits (git clones from github.com time out on <host>; codeload works).
# A tarball has LFS pointers only, as openpi's GIT_LFS_SKIP_SMUDGE=1 install.
fetch() {  # repo commit dir
  [ -f "$3/.commit" ] && return
  mkdir -p "$3"
  curl -fL --retry 5 "https://codeload.github.com/$1/tar.gz/$2" | tar -xz --strip-components=1 -C "$3"
  echo "$2" > "$3/.commit"
}
fetch Physical-Intelligence/openpi 215abfb217dbac7d5f1273282331b9b1866c0479 "$O"
fetch Lifelong-Robot-Learning/LIBERO f78abd68ee283de9f9be3c8f7e2a9ad60246e95c "$O/third_party/libero"  # its submodule

# Model side.
[ -d "$E" ] || conda create -y -p "$E" python=3.11.18
"$E/bin/pip" install uv==0.8.9
UV=$E/bin/uv
(cd "$O" && "$UV" export --frozen --no-dev --no-emit-workspace --no-hashes -o "$LOG/pi05_ref_requirements.txt")
# lerobot is a git dependency (pinned commit): install the same commit from its tarball.
LR=$OPENRAM/cache/lerobot-0cf864870cf29f4738d3ade893e6fd13fbd7cdb5.tar.gz
[ -f "$LR" ] || curl -fL --retry 5 -o "$LR" \
  https://codeload.github.com/huggingface/lerobot/tar.gz/0cf864870cf29f4738d3ade893e6fd13fbd7cdb5
sed -i "s#lerobot @ git+https://github.com/huggingface/lerobot@0cf864870cf29f4738d3ade893e6fd13fbd7cdb5#lerobot @ file://$LR#" \
  "$LOG/pi05_ref_requirements.txt"
grep -q "lerobot @ file://$LR" "$LOG/pi05_ref_requirements.txt"
"$UV" pip install --python "$E/bin/python" -r "$LOG/pi05_ref_requirements.txt"
"$UV" pip install --python "$E/bin/python" --no-deps -e "$O" -e "$O/packages/openpi-client"
"$UV" pip install --python "$E/bin/python" --no-deps -e "$OPENRAM/repo"  # parity: ours next to the reference, its torch
SP=$("$E/bin/python" -c "import transformers, os; print(os.path.dirname(transformers.__file__))")
cp -r "$O/src/openpi/models_pytorch/transformers_replace/"* "$SP/"
"$E/bin/python" -c "
import jax, torch, transformers, openpi.models_pytorch.pi0_pytorch
from transformers.models.gemma.modeling_gemma import _gated_residual  # present only with the patch
print(jax.__version__, torch.__version__, transformers.__version__)"
"$UV" pip freeze --python "$E/bin/python" > "$LOG/pi05_ref_freeze.txt"

# LIBERO client: openpi's examples/libero/Dockerfile, with torch 1.11.0+cu113 from the aliyun mirror
# (download.pytorch.org stalls from these servers).
# openpi-client's unpinned deps are pinned to what that resolves to for Python 3.8 (2026-11-18).
[ -d "$C" ] || conda create -y -p "$C" python=3.8.20
printf 'dm-tree==0.1.8\nmsgpack==1.1.1\nwebsockets==13.1\n' > "$LOG/pi05_libero_pins.txt"
(cd "$O" && "$UV" pip sync --python "$C/bin/python" examples/libero/requirements.txt third_party/libero/requirements.txt \
  packages/openpi-client/pyproject.toml "$LOG/pi05_libero_pins.txt" \
  --find-links https://mirrors.aliyun.com/pytorch-wheels/cu113/ --index-strategy unsafe-best-match)
"$UV" pip freeze --python "$C/bin/python" > "$LOG/pi05_libero_freeze.txt"

# LIBERO prompts for its paths on first import unless $LIBERO_CONFIG_PATH/config.yaml exists (as the Dockerfile).
mkdir -p "$OPENRAM/cache/pi05_libero"
B=$O/third_party/libero/libero/libero
cat > "$OPENRAM/cache/pi05_libero/config.yaml" <<EOF
benchmark_root: $B
bddl_files: $B/bddl_files
init_states: $B/init_files
datasets: $O/third_party/libero/libero/datasets
assets: $B/assets
EOF

# Copied from scripts/setup_libero.sh: the driver's EGL userspace libraries (the servers ship none), for MuJoCo EGL.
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
  cp "$D"/{libEGL.so.1.1.0,libGL.so.1.7.0,libGLX.so.0,libGLdispatch.so.0,libOpenGL.so.0} "$NV/"
  ln -sf "libEGL_nvidia.so.$V" "$NV/libEGL_nvidia.so.0"
  ln -sf libEGL.so.1.1.0 "$NV/libEGL.so.1"
  ln -sf libGL.so.1.7.0 "$NV/libGL.so.1"
  echo "{\"file_format_version\": \"1.0.0\", \"ICD\": {\"library_path\": \"$NV/libEGL_nvidia.so.0\"}}" > "$NV/10_nvidia.json"
  rm -rf "$D" "$D.run"
fi
# Environment of openpi's LIBERO container (Dockerfile + compose.yml), minus MUJOCO_EGL_DEVICE_ID: robosuite takes the
# EGL device from CUDA_VISIBLE_DEVICES.
cat > "$C/bin/sim-python" <<EOF
#!/bin/sh
export LIBERO_CONFIG_PATH=$OPENRAM/cache/pi05_libero MUJOCO_GL=\${MUJOCO_GL:-egl} PYOPENGL_PLATFORM=\${PYOPENGL_PLATFORM:-egl}
export __EGL_VENDOR_LIBRARY_FILENAMES=$NV/10_nvidia.json MPLCONFIGDIR=$OPENRAM/cache/matplotlib
export LD_LIBRARY_PATH=$NV:$C/lib\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}
export PYTHONPATH=$O:$O/packages/openpi-client/src:$O/third_party/libero\${PYTHONPATH:+:\$PYTHONPATH}
exec $C/bin/python "\$@"
EOF
chmod +x "$C/bin/sim-python"
"$C/bin/sim-python" -c "import libero.libero.benchmark, robosuite, mujoco, numpy, scipy, openpi_client
print(mujoco.__version__, robosuite.__version__, numpy.__version__, scipy.__version__)"

# Weights, then the PyTorch conversion (CPU). openpi's converter copies <ckpt>/../assets, which does not exist for the
# released layout (<ckpt>/assets), and picks the pi0.5 key mapping by "pi05" in the path.
OPENRAM_ROOT=$OPENRAM "$E/bin/python" "$OPENRAM/repo/scripts/download_pi05_assets.py"
P=$M/openpi-assets/checkpoints/pi05_libero_pytorch
if [ ! -f "$P/model.safetensors" ]; then
  (cd "$O" && CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu OPENPI_DATA_HOME=$M "$E/bin/python" examples/convert_jax_model_to_pytorch.py \
    --checkpoint_dir "$M/openpi-assets/checkpoints/pi05_libero" --config_name pi05_libero --output_path "$P")
fi
cp -r "$M/openpi-assets/checkpoints/pi05_libero/assets" "$P/"
echo SETUP_DONE
