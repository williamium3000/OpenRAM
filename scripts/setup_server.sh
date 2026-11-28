#!/usr/bin/env bash
# One-time server setup; everything goes under ~/openram. Run on the server from ~/openram/repo:
#   bash scripts/setup_server.sh > ~/openram/runs/setup/train.log 2>&1
set -euxo pipefail
OPENRAM=$HOME/openram
ln -sfn "$OPENRAM/repo/scripts/server_env.sh" "$OPENRAM/env.sh"
source "$HOME/miniconda3/etc/profile.d/conda.sh"
export CONDA_PKGS_DIRS=$OPENRAM/cache/conda_pkgs PIP_CACHE_DIR=$OPENRAM/cache/pip XDG_CACHE_HOME=$OPENRAM/cache
# download.pytorch.org stalls from these servers; the aliyun mirror has the same cu128 wheels (deps come from PyPI).
WHEELS=(-f https://mirrors.aliyun.com/pytorch-wheels/cu128/)
TORCH=(torch==2.7.1+cu128 torchvision==0.22.1+cu128 "${WHEELS[@]}")

# Reference repos at the commits our ports are based on.
clone() {  # url dir commit
  [ -d "$OPENRAM/third_party/$2" ] || git clone "$1" "$OPENRAM/third_party/$2"
  git -C "$OPENRAM/third_party/$2" checkout -q "$3"
}
clone https://github.com/yuantianyuan01/FastWAM.git FastWAM 7faa71108368fbb3b6885649f112af607427a2d4
clone https://github.com/yuyangalin/ImageWAM.git ImageWAM 5d4a341ed20a95cdb08f0293f3d44778b9a9e05a
clone https://github.com/black-forest-labs/flux2.git flux2 50fe5162

for name in openram fastwam_ref imagewam_ref; do
  [ -d "$OPENRAM/envs/$name" ] || conda create -y -p "$OPENRAM/envs/$name" python=3.12
done

conda activate "$OPENRAM/envs/openram"
conda install -y -c conda-forge "ffmpeg<8"  # FFmpeg libraries for torchcodec, inside the env
pip install "${TORCH[@]}" torchcodec==0.5  # torchcodec 0.5 <-> torch 2.7
pip install -e "$OPENRAM/repo[dev]"

conda activate "$OPENRAM/envs/fastwam_ref"
pip install "${TORCH[@]}"
pip install -e "$OPENRAM/third_party/FastWAM" "${WHEELS[@]}"
pip install --no-deps -e "$OPENRAM/repo"  # parity scripts import the reference and openram side by side

conda activate "$OPENRAM/envs/imagewam_ref"
pip install "${TORCH[@]}"
pip install -e "$OPENRAM/third_party/ImageWAM" "${WHEELS[@]}"
pip install --no-deps -e "$OPENRAM/repo"
echo SETUP_DONE
