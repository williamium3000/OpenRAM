#!/usr/bin/env bash
# One-time server setup; everything goes under ~/actionkit. Run on the server from ~/actionkit/repo:
#   bash scripts/setup_server.sh > ~/actionkit/runs/setup/train.log 2>&1
set -euxo pipefail
AK=$HOME/actionkit
ln -sfn "$AK/repo/scripts/server_env.sh" "$AK/env.sh"
source "$HOME/miniconda3/etc/profile.d/conda.sh"
export CONDA_PKGS_DIRS=$AK/cache/conda_pkgs PIP_CACHE_DIR=$AK/cache/pip XDG_CACHE_HOME=$AK/cache
# download.pytorch.org stalls from these servers; the aliyun mirror has the same cu128 wheels (deps come from PyPI).
WHEELS=(-f https://mirrors.aliyun.com/pytorch-wheels/cu128/)
TORCH=(torch==2.7.1+cu128 torchvision==0.22.1+cu128 "${WHEELS[@]}")

# Reference repos at the commits our ports are based on.
clone() {  # url dir commit
  [ -d "$AK/third_party/$2" ] || git clone "$1" "$AK/third_party/$2"
  git -C "$AK/third_party/$2" checkout -q "$3"
}
clone https://github.com/yuantianyuan01/FastWAM.git FastWAM 7faa71108368fbb3b6885649f112af607427a2d4
clone https://github.com/yuyangalin/ImageWAM.git ImageWAM 5d4a341ed20a95cdb08f0293f3d44778b9a9e05a
clone https://github.com/black-forest-labs/flux2.git flux2 50fe5162

for name in actionkit fastwam_ref imagewam_ref; do
  [ -d "$AK/envs/$name" ] || conda create -y -p "$AK/envs/$name" python=3.12
done

conda activate "$AK/envs/actionkit"
conda install -y -c conda-forge "ffmpeg<8"  # FFmpeg libraries for torchcodec, inside the env
pip install "${TORCH[@]}" torchcodec==0.5  # torchcodec 0.5 <-> torch 2.7
pip install -e "$AK/repo[dev]"

conda activate "$AK/envs/fastwam_ref"
pip install "${TORCH[@]}"
pip install -e "$AK/third_party/FastWAM" "${WHEELS[@]}"
pip install --no-deps -e "$AK/repo"  # parity scripts import the reference and actionkit side by side

conda activate "$AK/envs/imagewam_ref"
pip install "${TORCH[@]}"
pip install -e "$AK/third_party/ImageWAM" "${WHEELS[@]}"
pip install --no-deps -e "$AK/repo"
echo SETUP_DONE
