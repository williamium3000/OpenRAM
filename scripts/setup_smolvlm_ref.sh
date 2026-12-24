#!/usr/bin/env bash
# SmolVLM-family references (docs/models/smolvla.md, docs/models/simvla.md), pinned, under ~/openram:
# - third_party/lerobot/f25ac02: huggingface/lerobot v0.4.0 (2025-10-23), the first release with both the processor
#   pipeline (the format of HuggingFaceVLA/smolvla_libero, migrated 2025-09-17) and the LIBERO env (#1984); its
#   SmolVLA and LIBERO code is numerically identical to the first main commit with both (25384727, 2025-09-22).
#   third_party/lerobot-libero/48929ba (its `libero` git dependency, main at v0.4.0's date), third_party/egl_probe/
#   eb5e5f8 (likewise), third_party/SimVLA/32700d0 (LUOyk1999/SimVLA HEAD, 2026-02-26).
# - envs/smolvla_ref (Python 3.11): lerobot v0.4.0 [smolvla] + lerobot-libero under v0.4.0's pip-compiled
#   requirements-ubuntu.txt (torch 2.7.1 / PyPI cu126, transformers 4.57.1, mujoco 3.3.7, robosuite 1.4.0, numpy
#   2.2.6, ...). lerobot-eval steps LIBERO in-process, so this env is also our eval's simulator env (`sim-python`), and
#   openram's deps make it the parity env (reference and ours in one process; openram needs Python >= 3.11).
# - envs/simvla_ref (Python 3.11): SimVLA's README list with torch 2.6.0 (PyPI's build = cu124, their index) and
#   transformers 4.57.6 (the checkpoint's config.json); no flash-attn (never selected: the model loads SmolVLM without
#   attn_implementation, i.e. SDPA) and no tensorflow (only imported to hide GPUs from data workers).
# - envs/simvla_libero (Python 3.8): their evaluation/libero/README (official LIBERO: its requirements.txt, torch
#   1.11.0+cu113) = envs/pi05_libero (openpi's LIBERO client: the same LIBERO 8f1084e tree, numpy 1.22.4, mujoco 3.2.3,
#   openpi-client) with robosuite 1.4.0 (LIBERO's pin; openpi's 1.4.1) and json_numpy (their client imports it).
# Run on the server from ~/openram/repo_smolvlm:  bash scripts/setup_smolvlm_ref.sh
set -euxo pipefail
OPENRAM=$HOME/openram
T=$OPENRAM/third_party
source "$HOME/miniconda3/etc/profile.d/conda.sh"
export CONDA_PKGS_DIRS=$OPENRAM/cache/conda_pkgs PIP_CACHE_DIR=$OPENRAM/cache/pip XDG_CACHE_HOME=$OPENRAM/cache
export PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple

fetch() {  # Copied from scripts/setup_starvla_ref.sh
  [ "$(cat "$3/.commit" 2>/dev/null)" = "$2" ] && return
  mkdir -p "$3"
  curl -fsSL --retry 5 "https://codeload.github.com/$1/tar.gz/$2" | tar xz --strip-components=1 -C "$3"
  echo "$2" > "$3/.commit"
}
fetch huggingface/lerobot f25ac02e6c8fa9c467ab8462289e5f4aed3a2e85 "$T/lerobot/f25ac02"
fetch huggingface/lerobot-libero 48929baa4712183c90593ebb6aad7b5db27fcd2e "$T/lerobot-libero/48929ba"
fetch huggingface/egl_probe eb5e5f882236a5668e43a0e78121aaa10cdf2243 "$T/egl_probe/eb5e5f8"
fetch LUOyk1999/SimVLA 32700d0ad8991996e123e4b685abe370ce6e9aab "$T/SimVLA/32700d0"
NV=$OPENRAM/cache/nvidia/$(nvidia-smi --query-gpu=driver_version --format=csv,noheader -i 0)
test -f "$NV/10_nvidia.json"

# ---- smolvla_ref ----
E=$OPENRAM/envs/smolvla_ref
LR=$T/lerobot/f25ac02
[ -d "$E" ] || conda create -y -p "$E" python=3.11
C=$E/constraints.txt  # v0.4.0's pins without the editable / git lines (installed from the tarballs above)
grep -v -E '^(-e |egl-probe @|libero @)' "$LR/requirements-ubuntu.txt" | sed -E 's/\[[^]]*\]==/==/' > "$C"
"$E/bin/pip" install -c "$C" torch torchvision
"$E/bin/pip" install -c "$C" cmake
PATH=$E/bin:$PATH "$E/bin/pip" install --no-build-isolation "$T/egl_probe/eb5e5f8"  # its setup.py runs `cmake`
"$E/bin/pip" install -c "$C" -e "$LR[smolvla]" pytest
# lerobot-libero's deps from the pins (its egl_probe / gym lines: the tarball above / gymnasium), then the package
"$E/bin/pip" install -c "$C" "hydra-core>=1.2,<1.4" robomimic==0.2.0 robosuite==1.4.0 bddl==1.0.1 easydict thop \
  matplotlib cloudpickle opencv-python wandb future mujoco
"$E/bin/pip" install --no-deps -e "$T/lerobot-libero/48929ba" --config-settings editable_mode=compat
# our env worker calls the benchmark's `get_task_init_states` (lerobot's env has its own loader, weights_only=False):
# torch >= 2.6 needs weights_only=False for the pickled init states, as our other LIBERO setups patch it
sed -i 's/init_states = torch.load(init_states_path)$/init_states = torch.load(init_states_path, weights_only=False)/' \
  "$T/lerobot-libero/48929ba/libero/libero/benchmark/__init__.py"
B=$T/lerobot-libero/48929ba/libero/libero
mkdir -p "$OPENRAM/cache/libero_lerobot"
cat > "$OPENRAM/cache/libero_lerobot/config.yaml" <<EOF
benchmark_root: $B
bddl_files: $B/bddl_files
init_states: $B/init_files
datasets: $B/../datasets
assets: $B/assets
EOF
cat > "$E/bin/sim-python" <<EOF
#!/bin/sh
export LIBERO_CONFIG_PATH=$OPENRAM/cache/libero_lerobot MUJOCO_GL=\${MUJOCO_GL:-egl} __EGL_VENDOR_LIBRARY_FILENAMES=$NV/10_nvidia.json
export LD_LIBRARY_PATH=$NV:$E/lib\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}
exec $E/bin/python "\$@"
EOF
chmod +x "$E/bin/sim-python"
"$E/bin/sim-python" -c "import lerobot, torch, transformers, numpy, mujoco, robosuite, libero.libero.benchmark; \
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy; import lerobot.envs.libero; \
print(torch.__version__, torch.version.cuda, transformers.__version__, numpy.__version__, mujoco.__version__)"
"$E/bin/pip" freeze > "$E/pip-freeze.txt"

# ---- simvla_ref ----
E=$OPENRAM/envs/simvla_ref
[ -d "$E" ] || conda create -y -p "$E" python=3.11
"$E/bin/pip" install torch==2.6.0 torchvision==0.21.0
"$E/bin/pip" install transformers==4.57.6 peft accelerate fastapi tensorboard uvicorn json_numpy safetensors scipy \
  einops timm mmengine pyarrow h5py mediapy num2words av wandb websockets msgpack_numpy tokenizers pytest torch==2.6.0
"$E/bin/python" -c "import torch, transformers, accelerate, mmengine; print(torch.__version__, torch.version.cuda, \
transformers.__version__, accelerate.__version__)"
"$E/bin/pip" freeze > "$E/pip-freeze.txt"

# ---- simvla_libero ----
[ -d "$OPENRAM/envs/pi05_libero" ] || { echo "SETUP_DONE (no envs/pi05_libero here: no simvla_libero)"; exit 0; }
E=$OPENRAM/envs/simvla_libero
[ -d "$E" ] || conda create -y -p "$E" --clone "$OPENRAM/envs/pi05_libero"
"$E/bin/pip" install robosuite==1.4.0 json_numpy
sed "s#envs/pi05_libero#envs/simvla_libero#g" "$OPENRAM/envs/pi05_libero/bin/sim-python" > "$E/bin/sim-python"
chmod +x "$E/bin/sim-python"
"$E/bin/sim-python" -c "import libero.libero.benchmark, robosuite, mujoco, numpy, json_numpy, openpi_client; \
print(robosuite.__version__, mujoco.__version__, numpy.__version__)"
"$E/bin/pip" freeze > "$E/pip-freeze.txt"
echo SETUP_DONE
