# Server environment; ~/openram/env.sh links here. Usage: source ~/openram/env.sh [env_name]  (default: openram)
# Every cache and download stays inside ~/openram.
export OPENRAM_ROOT=$HOME/openram
export HF_HOME=$OPENRAM_ROOT/hf_home HF_ENDPOINT=https://hf-mirror.com  # huggingface.co is blocked from these servers
export PIP_CACHE_DIR=$OPENRAM_ROOT/cache/pip TORCH_HOME=$OPENRAM_ROOT/cache/torch XDG_CACHE_HOME=$OPENRAM_ROOT/cache
export TRITON_CACHE_DIR=$OPENRAM_ROOT/cache/triton CONDA_PKGS_DIRS=$OPENRAM_ROOT/cache/conda_pkgs
export MODELSCOPE_CACHE=$OPENRAM_ROOT/cache/modelscope
# Reference repos (FastWAM / ImageWAM) read pretrained weights from models/<repo_id>/ and must not download.
export DIFFSYNTH_MODEL_BASE_PATH=$OPENRAM_ROOT/models DIFFSYNTH_DOWNLOAD_SOURCE=huggingface DIFFSYNTH_SKIP_DOWNLOAD=true
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate "$OPENRAM_ROOT/envs/${1:-openram}"
# conda ffmpeg (torchcodec) needs the env's newer libstdc++; otherwise torch/pyarrow load the older system one first.
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
