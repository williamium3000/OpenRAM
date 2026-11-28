#!/usr/bin/env bash
# ImageWAM's reference LIBERO eval env, for parity: envs/imagewam_eval, a clone of envs/imagewam_ref
# (scripts/setup_server.sh, left untouched for the other parity scripts) plus what ImageWAM's
# scripts/setup/_install_libero_env.sh adds (the LIBERO stack and its init-state patch), transformers 4.56.1 (its
# README, for FLUX.2), and a sim-python launcher like envs/libero's. Run after scripts/setup_libero.sh:
#   scripts/run.sh <host> setup_imagewam_eval bash scripts/setup_imagewam_eval.sh
set -euxo pipefail
OPENRAM=$HOME/openram
E=$OPENRAM/envs/imagewam_eval
L=$OPENRAM/third_party/LIBERO
source "$HOME/miniconda3/etc/profile.d/conda.sh"
export PIP_CACHE_DIR=$OPENRAM/cache/pip XDG_CACHE_HOME=$OPENRAM/cache
[ -d "$E" ] || conda create -y -p "$E" --clone "$OPENRAM/envs/imagewam_ref"
conda activate "$E"
# matplotlib: LIBERO's env wrapper imports it (ImageWAM's own env gets it from its `shared` extra)
pip install mujoco==3.3.2 robosuite==1.4.0 bddl==1.0.1 gym==0.25.2 easydict thop future cloudpickle \
  opencv-python-headless matplotlib transformers==4.56.1
pip install --no-deps -e "$L" --config-settings editable_mode=compat
sed -i 's/init_states = torch.load(init_states_path)$/init_states = torch.load(init_states_path, weights_only=False)/' \
  "$L/libero/libero/benchmark/__init__.py"  # as its install script (and setup_libero.sh)
grep -q "torch.load(init_states_path, weights_only=False)" "$L/libero/libero/benchmark/__init__.py"
sed "s#envs/libero/#envs/imagewam_eval/#g" "$OPENRAM/envs/libero/bin/sim-python" > "$E/bin/sim-python"
chmod +x "$E/bin/sim-python"
"$E/bin/sim-python" -c "import libero.libero.benchmark, robosuite, mujoco, imagewam, transformers; print(transformers.__version__)"
echo SETUP_DONE
