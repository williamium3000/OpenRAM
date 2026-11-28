#!/usr/bin/env bash
# LIBERO-Plus simulator envs, as ImageWAM's scripts/setup/_install_libero_plus_env.sh (@5d4a341) but without root and
# pinned: LIBERO-plus @4976dc3 (sylvestf/LIBERO-plus main, last commit before the ImageWAM release; their script clones
# it unpinned) with its assets (HF dataset Sylvest/LIBERO-plus @dd2bd61, assets.zip, 6.4 GB) in third_party/LIBERO-plus,
# patched as theirs (init states `weights_only=False`; `str(bddl_file_name)` in the env wrapper) plus two numpy-2 fixes
# (both base envs have numpy 2; ImageWAM itself pins 1.26.4): the motion-blur noise decodes with `np.fromstring(bytes)`
# (removed in 2.5.4, deprecated in 2.2), so `np.frombuffer` (the same array); the fog noise uses `np.float_` (removed in
# 2.0), so `np.float64` (its alias). Then, for each base env, a clone `<base>_plus`
# with LIBERO-plus instead of LIBERO plus the deps their script adds (wand, scikit-image), changing none of the base's
# packages (numpy / scipy versions change MuJoCo results): libero_plus (FastWAM's pins, scripts/setup_libero.sh) and
# imagewam_eval_plus (scripts/setup_imagewam_eval.sh). Their script apt-installs ImageMagick for wand; here it is
# conda-forge's in envs/imagemagick, whose glib / gobject sim-python preloads (opencv would load the system's older glib
# first, which that gobject cannot use). GitHub may only be reachable via codeload.
#   scripts/run.sh <host> setup_libero_plus bash scripts/setup_libero_plus.sh
set -euxo pipefail
OPENRAM=$HOME/openram
LP=$OPENRAM/third_party/LIBERO-plus
B=$LP/libero/libero
source "$HOME/miniconda3/etc/profile.d/conda.sh"
export CONDA_PKGS_DIRS=$OPENRAM/cache/conda_pkgs PIP_CACHE_DIR=$OPENRAM/cache/pip XDG_CACHE_HOME=$OPENRAM/cache

if [ ! -d "$LP" ]; then
  mkdir -p "$LP.tmp"
  curl -fsSL --retry 3 https://codeload.github.com/sylvestf/LIBERO-plus/tar.gz/4976dc30028e805ff8094b55501d532c48fec182 |
    tar xz --strip-components=1 -C "$LP.tmp"
  mv "$LP.tmp" "$LP"
fi
if [ ! -d "$B/assets" ]; then
  hf download Sylvest/LIBERO-plus assets.zip --repo-type dataset --revision dd2bd61b7d9a6fef1abc52d606e983b41886a149 \
    --local-dir "$B"  # HF_ENDPOINT from env.sh
  python -m zipfile -e "$B/assets.zip" "$B"  # no unzip on the servers
  N=$B/inspire/hdd/project/embodied-multimodality/public/syfei/libero_new/release/dataset/LIBERO-plus-0/assets
  [ -d "$N" ] && mv "$N" "$B/assets"
  rm -rf "$B/assets.zip" "$B/inspire" "$B/.cache"
fi
[ -d "$B/assets/scenes" ]
touch "$LP/libero/__init__.py"
sed -i 's/init_states = torch.load(init_states_path)$/init_states = torch.load(init_states_path, weights_only=False)/' \
  "$B/benchmark/__init__.py"
[ "$(grep -c 'torch.load(init_states_path, weights_only=False)' "$B/benchmark/__init__.py")" = 2 ]
grep -q 'bddl_file_name = str(bddl_file_name)' "$B/envs/env_wrapper.py" ||
  sed -i '0,/^        if "_view_" in bddl_file_name and "_initstate_" in bddl_file_name:/s//        bddl_file_name = str(bddl_file_name)\n&/' \
    "$B/envs/env_wrapper.py"
grep -q 'bddl_file_name = str(bddl_file_name)' "$B/envs/env_wrapper.py"
sed -i 's/cv2.imdecode(np.fromstring(x.make_blob(), np.uint8)/cv2.imdecode(np.frombuffer(x.make_blob(), np.uint8)/' \
  "$B/envs/env_wrapper.py"
grep -q 'cv2.imdecode(np.frombuffer(x.make_blob(), np.uint8)' "$B/envs/env_wrapper.py"
sed -i 's/dtype=np.float_)/dtype=np.float64)/' "$B/envs/env_wrapper.py"
[ "$(grep -c 'np\.float_\b' "$B/envs/env_wrapper.py")" = 0 ]
mkdir -p "$OPENRAM/cache/libero_plus"  # LIBERO's default paths for this checkout (it prompts if the file is missing)
cat > "$OPENRAM/cache/libero_plus/config.yaml" <<EOF
benchmark_root: $B
bddl_files: $B/bddl_files
init_states: $B/init_files
datasets: $B/../datasets
assets: $B/assets
EOF

[ -d "$OPENRAM/envs/imagemagick" ] || conda create -y -p "$OPENRAM/envs/imagemagick" -c conda-forge imagemagick=7.1.2
for base in libero imagewam_eval; do
  E=$OPENRAM/envs/${base}_plus
  [ -d "$E" ] || conda create -y -p "$E" --clone "$OPENRAM/envs/$base"
  "$E/bin/pip" uninstall -y libero
  "$E/bin/pip" install wand==0.7.2 scikit-image==0.25.2
  "$E/bin/pip" install --no-deps -e "$LP" --config-settings editable_mode=compat
  # only additions: the base's packages but LIBERO are all still there, at the same versions
  [ "$(comm -23 <("$OPENRAM/envs/$base/bin/pip" freeze | sort) <("$E/bin/pip" freeze | sort))" = \
    "$("$OPENRAM/envs/$base/bin/pip" freeze | grep LIBERO.git)" ]
  IM=$OPENRAM/envs/imagemagick
  sed -e "s#envs/$base/#envs/${base}_plus/#g" -e "s#cache/libero #cache/libero_plus MAGICK_HOME=$IM #" \
    -e "2i export LD_PRELOAD=$IM/lib/libglib-2.0.so.0:$IM/lib/libgobject-2.0.so.0" \
    "$OPENRAM/envs/$base/bin/sim-python" > "$E/bin/sim-python"
  chmod +x "$E/bin/sim-python"
  "$E/bin/sim-python" -c "import cv2, PIL.Image
from libero.libero import benchmark, get_libero_path
from libero.libero.envs.env_wrapper import fog, motion_blur
motion_blur(PIL.Image.new('RGB', (256, 256)), 3)
fog(PIL.Image.new('RGB', (256, 256)), 3)
assert get_libero_path('assets') == '$B/assets' and benchmark.get_benchmark_dict()['libero_10']().n_tasks == 2519"
done
echo SETUP_DONE
