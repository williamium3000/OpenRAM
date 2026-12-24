#!/usr/bin/env bash
# GR00T N1.7 reference env (docs/models/gr00t.md): envs/gr00t_ref (Python 3.12), one env for the policy server, the
# LIBERO client and ours (the parity scripts run the reference and openram in one process).
# - Code: NVIDIA/Isaac-GR00T 708617f (2026-11-17, HEAD when this port started; its model / processor / policy / LIBERO
#   eval code is the N1.7 release's) under third_party/Isaac-GR00T/708617f, exposed through a .pth as their
#   gr00t/eval/sim/LIBERO/setup_libero.sh does. GitHub is reachable from <host> only: fetch the tarball and the
#   flash-attn wheel there and rsync them here first.
# - Server pins: their uv.lock (torch 2.9.0 = PyPI's cu128 build, transformers 4.57.3, diffusers 0.35.1, flash-attn
#   2.8.3, albumentations 1.4.18, opencv-python-headless 4.11.0.86, numpy 1.26.4, deepspeed 0.17.6, ...).
# - Client pins: their setup_libero.sh (LIBERO @8f1084e = the shared third_party/LIBERO, robosuite 1.4.0, mujoco 3.3.1,
#   gymnasium 0.29.1: its inline autoreset decides how the 5 envs' episodes interleave). LIBERO's other requirements
#   (robomimic, wandb, thop) are not imported by the env and are left out; its opencv-python is replaced by the
#   server's headless build (one cv2 per env: the server's image transform is the one that matters).
# Run on the server from ~/openram/repo:  scripts/run.sh <host> gr00t_setup bash scripts/setup_gr00t_ref.sh
set -euxo pipefail
OPENRAM=$HOME/openram
E=$OPENRAM/envs/gr00t_ref
R=$OPENRAM/third_party/Isaac-GR00T/708617f
L=$OPENRAM/third_party/LIBERO
source "$HOME/miniconda3/etc/profile.d/conda.sh"
export CONDA_PKGS_DIRS=$OPENRAM/cache/conda_pkgs PIP_CACHE_DIR=$OPENRAM/cache/pip XDG_CACHE_HOME=$OPENRAM/cache
export PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple

test "$(cat "$R/.commit")" = 708617f5716c63fc0a327391492ea2b91977ae90
FA=$OPENRAM/cache/wheels/flash_attn-2.8.3+cu12torch2.9cxx11abiTRUE-cp312-cp312-linux_x86_64.whl
echo "4e2f9e39313266b1544b68138b15b91ee6221eccf14f7902b7c6620351340810  $FA" | sha256sum -c  # = their uv.lock
[ -d "$E" ] || conda create -y -p "$E" python=3.12
P=$E/bin/pip
$P install torch==2.9.0 torchvision==0.24.0
$P install --no-deps "$FA"
$P install numpy==1.26.4 transformers==4.57.3 tokenizers==0.22.2 safetensors==0.7.0 accelerate==1.13.0 \
  huggingface-hub==0.36.2 diffusers==0.35.1 albumentations==1.4.18 albucore==0.0.17 opencv-python-headless==4.11.0.86 \
  dm-tree==0.1.9 peft==0.17.1 deepspeed==0.17.6 torchcodec==0.8.0 datasets==3.6.0 pandas==2.2.3 tyro==0.9.17 \
  omegaconf==2.3.0 scipy==1.15.3 msgpack==1.1.0 msgpack-numpy==0.4.8 pyzmq==27.0.1 termcolor==3.2.0 jsonlines==4.0.0 \
  lmdb==1.7.5 einops==0.8.1 click==8.1.8 pillow==12.2.0 pydantic==2.12.5 matplotlib==3.10.1 \
  robosuite==1.4.0 bddl==1.0.1 easydict==1.9 future==0.18.2 cloudpickle==2.1.0 hydra-core==1.3.2 gymnasium==0.29.1 \
  mujoco==3.3.1 gym==0.25.2 av tqdm \
  pyarrow==19.0.1 h5py hdf5plugin pytest  # openram's own deps (pyarrow 19: still runs on NumPy 1)
$P install --no-deps -e "$L" --config-settings editable_mode=compat
$P uninstall -y opencv-python 2>/dev/null || true  # (pulled by a requirement: keep the server's headless cv2 only)
$P install --force-reinstall --no-deps opencv-python-headless==4.11.0.86 numpy==1.26.4
echo "$R" > "$("$E/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')/gr00t.pth"

# Copied from scripts/setup_starvla_ref.sh: LIBERO config and the NVIDIA EGL userspace libraries (already fetched).
NV=$OPENRAM/cache/nvidia/$(nvidia-smi --query-gpu=driver_version --format=csv,noheader -i 0)
test -f "$NV/10_nvidia.json" && test -f "$OPENRAM/cache/libero/config.yaml"
cat > "$E/bin/sim-python" <<EOF
#!/bin/sh
export LIBERO_CONFIG_PATH=$OPENRAM/cache/libero MUJOCO_GL=\${MUJOCO_GL:-egl} PYOPENGL_PLATFORM=\${PYOPENGL_PLATFORM:-egl}
export __EGL_VENDOR_LIBRARY_FILENAMES=$NV/10_nvidia.json
export LD_LIBRARY_PATH=$NV:$E/lib\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}
exec $E/bin/python "\$@"
EOF
chmod +x "$E/bin/sim-python"
"$E/bin/sim-python" -c "import torch, transformers, diffusers, flash_attn, albumentations, cv2, numpy, gymnasium, mujoco, \
robosuite; import gr00t.model; from gr00t.eval.sim.LIBERO.libero_env import register_libero_envs; \
print(torch.__version__, torch.version.cuda, transformers.__version__, diffusers.__version__, flash_attn.__version__, \
albumentations.__version__, cv2.__version__, numpy.__version__, gymnasium.__version__, mujoco.__version__)"
$P freeze > "$E/pip-freeze.txt"

# The VLM folder: nvidia/Cosmos-Reason2-2B is gated (our token has no access). Its config / tokenizer / processor /
# chat-template files have the same git blob ids as Qwen/Qwen3-VL-2B-Instruct's (checked 2026-12-04), and every
# backbone weight GR00T runs is in the GR00T checkpoint, so the folder links Qwen's files (its weights are loaded and
# then overwritten). The path keeps the "nvidia/Cosmos-Reason2" substring the reference selects its backbone by.
Q=$OPENRAM/models/Qwen/Qwen3-VL-2B-Instruct
C=$OPENRAM/models/nvidia/Cosmos-Reason2-2B
mkdir -p "$C"
for f in "$Q"/*.json "$Q"/merges.txt "$Q"/*.safetensors; do ln -sf "$f" "$C/"; done
echo "Stand-in for the gated nvidia/Cosmos-Reason2-2B: links to Qwen/Qwen3-VL-2B-Instruct (scripts/setup_gr00t_ref.sh)" \
  > "$C/README.openram"
echo SETUP_DONE
