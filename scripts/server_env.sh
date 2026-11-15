# Server environment; ~/actionkit/env.sh links here. Usage: source ~/actionkit/env.sh [env_name]  (default: actionkit)
# Every cache and download stays inside ~/actionkit.
export AK_ROOT=$HOME/actionkit
export HF_HOME=$AK_ROOT/hf_home HF_ENDPOINT=https://hf-mirror.com  # huggingface.co is blocked from these servers
export PIP_CACHE_DIR=$AK_ROOT/cache/pip TORCH_HOME=$AK_ROOT/cache/torch XDG_CACHE_HOME=$AK_ROOT/cache
export TRITON_CACHE_DIR=$AK_ROOT/cache/triton CONDA_PKGS_DIRS=$AK_ROOT/cache/conda_pkgs
export MODELSCOPE_CACHE=$AK_ROOT/cache/modelscope
# Reference repos (FastWAM / ImageWAM) read pretrained weights from models/<repo_id>/ and must not download.
export DIFFSYNTH_MODEL_BASE_PATH=$AK_ROOT/models DIFFSYNTH_DOWNLOAD_SOURCE=huggingface DIFFSYNTH_SKIP_DOWNLOAD=true
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate "$AK_ROOT/envs/${1:-actionkit}"
# conda ffmpeg (torchcodec) needs the env's newer libstdc++; otherwise torch/pyarrow load the older system one first.
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
