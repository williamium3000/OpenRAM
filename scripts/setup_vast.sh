#!/usr/bin/env bash
# One-time setup of a vast.ai instance (vastai/pytorch image: Ubuntu 24.04, uv, no conda; direct internet), the
# ~/openram layout of the other servers. Run on the instance from ~/openram/repo:
#   bash scripts/setup_vast.sh > ~/openram/runs/setup/train.log 2>&1
# envs/openram: Python 3.12, torch 2.7.1+cu128 (the servers' build; cu128 is the first with Blackwell, sm_120).
# torchcodec 0.5 (<-> torch 2.7) decodes with the system FFmpeg (the image has ffmpeg 6).
set -euxo pipefail
OPENRAM=$HOME/openram
cat > "$OPENRAM/env.sh" <<'EOF'
# Usage: source ~/openram/env.sh [env_name]  (default: openram). Every cache and download stays inside ~/openram.
export OPENRAM_ROOT=$HOME/openram
export HF_HOME=$OPENRAM_ROOT/hf_home PIP_CACHE_DIR=$OPENRAM_ROOT/cache/pip UV_CACHE_DIR=$OPENRAM_ROOT/cache/uv
export TORCH_HOME=$OPENRAM_ROOT/cache/torch XDG_CACHE_HOME=$OPENRAM_ROOT/cache TRITON_CACHE_DIR=$OPENRAM_ROOT/cache/triton
# P2P between GPUs under different PCIe root complexes (NCCL's default there: shared memory, 6 GB/s; P2P 20 GB/s)
export NCCL_P2P_LEVEL=SYS
# torchcodec's CUDA build links CUDA 12's NPP, which this image (CUDA 13) lacks: the nvidia-npp-cu12 wheel's
export LD_LIBRARY_PATH=$OPENRAM_ROOT/envs/${1:-openram}/lib/python3.12/site-packages/nvidia/npp/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
source "$OPENRAM_ROOT/envs/${1:-openram}/bin/activate"
EOF
export UV_CACHE_DIR=$OPENRAM/cache/uv
E=$OPENRAM/envs/openram
[ -d "$E" ] || uv venv -p 3.12 "$E"
uv pip install -p "$E" torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
uv pip install -p "$E" -e "$OPENRAM/repo[dev]" torch==2.7.1 torchvision==0.22.1 torchcodec==0.5 \
  --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match
# NCCL 2.28 over torch's 2.26: every inter-GPU transport of 2.26 (shared memory, P2P) hits an illegal memory access on
# this driver (610); 2.28.9: all_reduce / all_gather exact, 20 GB/s bus bandwidth on 4 GPUs.
uv pip install -p "$E" nvidia-nccl-cu12==2.28.9 "nvidia-npp-cu12==12.*"
"$E/bin/python" -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_capability(0), \
torch.randn(2, device='cuda').sum().item())"
echo SETUP_DONE
