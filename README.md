<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
    <img src="assets/logo.svg" alt="OpenRAM" width="420">
  </picture>
</p>

<p align="center">
  <b>A fully open-sourced codebase for modular robot action model pretraining and fine-tuning.</b>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue.svg" alt="License"></a>
  <img src="https://img.shields.io/badge/python-3.11%2B-blue.svg" alt="Python 3.11+">
  <img src="https://img.shields.io/badge/PyTorch-2.7%2B-ee4c2c.svg" alt="PyTorch 2.7+">
</p>

OpenRAM reimplements robot action models (world action models, vision-language-action models, world models for
planning) in one small, readable PyTorch codebase, with one generic trainer and one evaluation stack. Every model is a
faithful port of its reference implementation: inference matches the reference bit for bit, the first training steps
match the reference trainer, and training a model from scratch with OpenRAM reproduces the published success rates.

- **One folder per model**, in the style of 🤗 transformers: `configuration_*.py`, `modeling_*.py`,
  `processing_*.py` and `convert_*_checkpoint.py` (loading the released weights). Shared backbones (Wan2.2, FLUX.2,
  Qwen3, ...) live in `openram/models/backbone/`.
- **Modular by contract.** Datasets and simulators produce one canonical sample format; each model's processor turns
  it into model inputs and model outputs back into robot actions. A model plugs into every dataset and benchmark
  through its processor alone.
- **One trainer** (`openram.trainer`): torchrun + FSDP2, mixed precision, gradient accumulation, EMA, exact resume.
  A training run is a recipe: a Python file that builds the policy, processor and dataset.
- **One evaluation stack**: simulators (LIBERO, LIBERO-Plus, CALVIN, stable-worldmodel's PushT) run in their own processes and Python envs,
  so the model env never has to share packages with them.

## Models

Success rates (%) on LIBERO (Spatial / Object / Goal / Long, 50 trials per task; SmolVLA 10, LeRobot's), the average
completed chain length on CALVIN ABC→D and the planning success rate (%) on PushT (50 episodes), each under its
reference's evaluation protocol. **Trained with OpenRAM** = trained from scratch with the recipe in `recipes/` and
evaluated with the scripts in `scripts/`.

| Model | Type | Benchmark | Reported | Released checkpoint, evaluated in OpenRAM | Trained with OpenRAM |
|---|---|---|---|---|---|
| [FastWAM](https://github.com/yuantianyuan01/FastWAM) | world action model (Wan2.2-5B) | LIBERO | 97.75 | | **97.5** |
| | | LIBERO-Plus | | 62.9 | **66.2** |
| [ImageWAM](https://github.com/yuyangalin/ImageWAM) | world action model (FLUX.2 [klein] 4B) | LIBERO | 98.4 | 98.1 | **97.8** |
| | | LIBERO-Plus | 83.1 | 83.3 | **82.0** |
| [π0.5](https://github.com/Physical-Intelligence/openpi) | VLA (PaliGemma 3B + action expert) | LIBERO | 96.85 | 96.90 | **96.75** |
| [ReconVLA](https://github.com/OpenHelix-Team/ReconVLA) | VLA (Qwen2-7B + reconstruction) | CALVIN ABC→D | 3.95 | 3.86 | **3.87** |
| [SmolVLA](https://github.com/huggingface/lerobot) | VLA (SmolVLM2-500M + action expert) | LIBERO | – | 68.5 | **73.75** |
| [SimVLA](https://github.com/LUOyk1999/SimVLA) | VLA (SmolVLM-500M + action transformer) | LIBERO | 98.6 | 97.75 | **98.05** |
| [LeWM](https://github.com/lucas-maes/le-wm) | JEPA world model (ViT-Tiny, 18 M) + CEM planning | PushT | 96.0 | 96.0 | **96.0** |

Per-suite LIBERO results (Spatial / Object / Goal / Long), trained with OpenRAM: FastWAM 98.6 / 99.2 / 96.4 / 95.8;
ImageWAM 97.6 / 99.4 / 98.0 / 96.0; π0.5 97.4 / 98.2 / 97.2 / 94.2; SmolVLA 89 / 93 / 76 / 37 (the released
`HuggingFaceVLA/smolvla_libero`: 85 / 84 / 74 / 31; SmolVLA's paper reports LIBERO only for fine-tunes of
`smolvla_base`, a different architecture, so there is no reported number for this checkpoint); SimVLA 98.2 / 99.0 /
97.8 / 97.2 at step 150,000, the released checkpoint's step (the release: 98.6 / 99.4 / 98.4 / 94.6, and 97.65 on
average with SimVLA's own client: it does not reach the reported 98.6 either; our run's final step 200,000: 97.75).
ReconVLA, trained with
OpenRAM: 95.6 / 85.6 / 76.4 / 69.4 / 60.0 (1-5 tasks in a row, 500 chains). LIBERO-Plus: the mean over its 7
perturbation categories. LeWM, trained with OpenRAM for the paper's 10 epochs: 70 / 82 / 90 / 94 / 98 / 94 / 92 / 96 /
96 / 96 after epochs 1-10 (the last one reported).

More models (StarVLA, VLA-0, ...) are on the way.

## Installation

Python 3.11+, a CUDA GPU and PyTorch 2.7+. With [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/williamium3000/OpenRAM.git && cd OpenRAM
uv sync --extra dev && source .venv/bin/activate
```

or with pip, in an environment that has PyTorch: `pip install -e ".[dev]"`. Reading video datasets needs FFmpeg 4-7
for torchcodec (e.g. `conda install -c conda-forge "ffmpeg<8"`).

## Layout

Everything runs from the repository root, and every path is relative to it:

```
OpenRAM/
├── openram/        the package: models/, data/, envs/, eval/, trainer/
├── recipes/        one training recipe per model
├── run/            one script per model: train, then evaluate
├── scripts/        evaluation and data preparation
├── data/           datasets                                  (you create it; git-ignored)
├── models/         pretrained weights as models/<repo_id>/   (you create it; git-ignored)
├── third_party/    reference checkouts the evaluation needs  (you create it; git-ignored)
└── runs/<exp>/     config.yaml, metrics.jsonl, status.json, ckpt/, policy/, eval/
```

## Quick start

Prepare a model's data and weights (below), and a simulator env, then:

```bash
NGPU=8 SIM_PYTHON=/path/to/libero-env/bin/python bash run/fast_wam_libero.sh
```

The run script trains with `torchrun -m openram.trainer recipes/<model>.py output_dir=runs/<exp>`, which exports the
final policy to `runs/<exp>/policy/step_<N>/`, and evaluates that export into `runs/<exp>/eval/results.json`. Each
recipe keeps the reference's global batch (adapting the per-GPU batch and gradient accumulation) on 4 or 8 A100-80GB
GPUs (ReconVLA also 6); the reported runs used 4 (FastWAM, ImageWAM, SimVLA), 8 (π0.5) and 6 (ReconVLA). LeWM and SmolVLA
train on one GPU, as their references (LeWM: ~18 h for 10 epochs with the 10 planning evals). Recipe arguments follow
the experiment name (`key=value`, e.g. `bash run/fast_wam_libero.sh my_exp save_every=1000`).

Released checkpoints are evaluated with the same scripts, e.g.:

```bash
SIM_PYTHON=/path/to/libero-env/bin/python python scripts/eval_libero.py --model image_wam --replan-steps 12 \
    --ckpt models/yuyangalin/ImageWAM-FLUX.2-4B-LIBERO/model.pt --run-dir runs/image_wam_released
SIM_PYTHON=/path/to/libero-env/bin/python python scripts/eval_libero.py --model pi05 --preset openpi \
    --ckpt models/openpi-assets/checkpoints/pi05_libero_pytorch --run-dir runs/pi05_released
SIM_PYTHON=/path/to/lerobot-env/bin/python PYTHONPATH=. /path/to/lerobot-env/bin/python scripts/eval_libero.py \
    --model smolvla --preset lerobot --num-trials 10 --ckpt models/HuggingFaceVLA/smolvla_libero \
    --base-vlm models/HuggingFaceTB/SmolVLM2-500M-Video-Instruct --run-dir runs/smolvla_released
SIM_PYTHON=/path/to/libero-env/bin/python python scripts/eval_libero.py --model simvla --preset simvla \
    --ckpt models/YuankaiLuo/SimVLA-LIBERO --base-vlm models/HuggingFaceTB/SmolVLM-500M-Instruct \
    --run-dir runs/simvla_released
SIM_PYTHON=/path/to/calvin-env/bin/python python scripts/eval_calvin.py --run-dir runs/reconvla_released
python -m openram.models.lewm.convert_lewm_checkpoint models/quentinll/lewm-pusht data/lewm/pusht_expert_train.h5 \
    runs/lewm_released/policy
STABLEWM_HOME=data/lewm PYTHONPATH=. /path/to/lewm-env/bin/python scripts/eval_lewm.py \
    runs/lewm_released/policy pusht runs/lewm_released/eval
```

`scripts/eval_libero_split.sh` runs one LIBERO suite per GPU in parallel.

## Fine-tuning modes

A recipe trains what its reference trains (frozen encoders stay frozen). Two `TrainingArguments`, set on the command
line like any recipe argument, change that for every model:

- `train_modules=('vlm',)`: also train these submodules in full (frozen ones inside them included), in train mode
  (e.g. SmolVLA's `vlm`, ReconVLA's `vision`).
- `lora={'r':16,'alpha':32,'targets':'q_proj,v_proj'}`: PEFT's LoRA (its init and forward) on the plain `nn.Linear`s
  named by `targets` (full names or their last components); every other parameter is frozen, except `train_modules`
  (PEFT's `modules_to_save`, e.g. a freshly initialized action head). Exports are merged into the weights, written
  in float32 (a bf16 weight would round away a small delta), so `from_pretrained` loads them like a full fine-tune.
  Every key of `targets` must match a layer.

```bash
NGPU=8 SIM_PYTHON=... bash run/pi05_libero.sh pi05_lora "lora={'r':16,'alpha':32,'targets':'q_proj,v_proj'}"
SIM_PYTHON=... bash run/smolvla_libero.sh smolvla_vlm "train_modules=('vlm',)"
```

The first step raises if a `train_modules` module or every adapter gets no gradient (run under `no_grad`, detached, or
a weight used directly instead of calling its layer), and lists the adapters that get none, which stay untrained: on
layers outside the loss's graph (e.g. a VLM's last-layer query on prefix tokens nothing reads, as that weight would
in full fine-tuning) or under `no_grad` (e.g. a text encoder: narrow `targets`). Delays and per-module learning rates
(`lr_delays`, `lr_groups`) apply to adapters by prefix. An FSDP unit (`_fsdp_modules`) only partly trained keeps its
frozen weights unsharded, a full copy per GPU. A LoRA target cannot share its weight with another layer (tied
embeddings).

## Data and weights

Downloads use the Hugging Face CLI (`hf download`); FLUX.2 repos are gated (`hf auth login` first).

### FastWAM / ImageWAM (LIBERO)

```bash
hf download yuanty/LIBERO-fastwam --repo-type dataset --include "lerobot_v30/*" --local-dir data/LIBERO-fastwam  # v3.0
# FastWAM
hf download Wan-AI/Wan2.2-TI2V-5B config.json diffusion_pytorch_model.safetensors.index.json \
    diffusion_pytorch_model-0000{1,2,3}-of-00003.safetensors --local-dir models/Wan-AI/Wan2.2-TI2V-5B
hf download Wan-AI/Wan2.1-T2V-1.3B --include "google/umt5-xxl/*" --local-dir models/Wan-AI/Wan2.1-T2V-1.3B
C=DiffSynth-Studio/Wan-Series-Converted-Safetensors   # T5 and VAE as FastWAM loads them (ModelScope)
for f in models_t5_umt5-xxl-enc-bf16.safetensors Wan2.2_VAE.safetensors; do
  curl -fL --create-dirs -o models/$C/$f https://modelscope.cn/models/$C/resolve/master/$f
done
hf download yuanty/fastwam --include "libero_*" --local-dir models/yuanty/fastwam  # released checkpoints + data stats
# ImageWAM
hf download black-forest-labs/FLUX.2-dev ae.safetensors --local-dir models/black-forest-labs/FLUX.2-dev
hf download black-forest-labs/FLUX.2-klein-base-4B flux-2-klein-base-4b.safetensors \
    --local-dir models/black-forest-labs/FLUX.2-klein-base-4B          # the training init
hf download Qwen/Qwen3-4B --local-dir models/Qwen/Qwen3-4B
hf download yuyangalin/ImageWAM-FLUX.2-4B-LIBERO --local-dir models/yuyangalin/ImageWAM-FLUX.2-4B-LIBERO
```

### π0.5 (LIBERO)

```bash
# openpi's LIBERO data at the revision openpi trains on, converted to LeRobot v3.0 with lossless FFV1 video
hf download physical-intelligence/libero --repo-type dataset --revision 9dfa69510ea9e1613fc54112bc706444b686a231 \
    --local-dir data/lerobot/physical-intelligence/libero
python scripts/convert_lerobot_v2_to_v30.py data/lerobot/physical-intelligence/libero \
    data/lerobot/physical-intelligence/libero_v30_ffv1 --codec ffv1
# pi05_base (the training init) and pi05_libero (the released policy) from openpi's public bucket, converted to
# PyTorch with openpi's converter, run in an openpi checkout (215abfb) with its PyTorch setup (openpi's README)
M="$PWD/models/openpi-assets/checkpoints" && mkdir -p "$M"
gsutil -m cp -r gs://openpi-assets/checkpoints/pi05_base gs://openpi-assets/checkpoints/pi05_libero "$M/"
(cd /path/to/openpi && export JAX_PLATFORMS=cpu &&
  uv run examples/convert_jax_model_to_pytorch.py --checkpoint_dir "$M/pi05_base" --config_name pi05_libero \
    --output_path "$M/pi05_base_pytorch_fp32" --precision float32 &&
  uv run examples/convert_jax_model_to_pytorch.py --checkpoint_dir "$M/pi05_libero" --config_name pi05_libero \
    --output_path "$M/pi05_libero_pytorch")
# the PaliGemma tokenizer as tokenizer.json (converted with transformers' SentencePiece converter)
mkdir -p models/big_vision && gsutil cp gs://big_vision/paligemma_tokenizer.model models/big_vision/
uv run --with transformers==4.53.2 --with sentencepiece --with protobuf \
    python -m openram.models.pi05.convert_pi05_checkpoint tokenizer models/big_vision/paligemma_tokenizer.model \
    models/big_vision/paligemma_tokenizer.json
```

### SmolVLA (LIBERO)

The training data is π0.5's (above): LeRobot's `HuggingFaceVLA/libero`, on which the released checkpoint was trained,
is `physical-intelligence/libero` with renamed keys (every image, state, action and task equal).

```bash
hf download HuggingFaceVLA/smolvla_libero --revision 6721902bc4d61e50a3bfdb11dfb4cb626f05d102 \
    --local-dir models/HuggingFaceVLA/smolvla_libero                    # the released checkpoint
hf download HuggingFaceTB/SmolVLM2-500M-Video-Instruct --revision 7b375e1b73b11138ff12fe22c8f2822d8fe03467 \
    --exclude "onnx/*" --local-dir models/HuggingFaceTB/SmolVLM2-500M-Video-Instruct  # the training init, tokenizer
```

### SimVLA (LIBERO)

SimVLA trains on the original LIBERO hdf5 files (128x128, no-op steps kept), all five suites (libero_90 included).

```bash
hf download yifengzhu-hf/LIBERO-datasets --repo-type dataset --revision f13aa24a3da8c43c7225569f28c562979fa0e35a \
    --local-dir data/LIBERO-datasets                                    # ~100 GB
hf download HuggingFaceTB/SmolVLM-500M-Instruct --revision a7da5b986cb59b408707209984f360a5f4ad7e47 \
    --exclude "onnx/*" --local-dir models/HuggingFaceTB/SmolVLM-500M-Instruct  # the training init, tokenizer
hf download YuankaiLuo/SimVLA-LIBERO --revision 93dc4d90b0596c652ad2840ad743c62b9c4473fb \
    --local-dir models/YuankaiLuo/SimVLA-LIBERO                         # the released checkpoint
# the released checkpoint's normalization statistics (norm_stats/libero_norm.json)
git clone https://github.com/LUOyk1999/SimVLA third_party/SimVLA && git -C third_party/SimVLA checkout 32700d0
```

### ReconVLA (CALVIN ABC→D)

```bash
git clone https://github.com/OpenHelix-Team/ReconVLA third_party/ReconVLA && git -C third_party/ReconVLA checkout 047ccd9
# CALVIN task_ABC_D (~555 GB) from http://calvin.cs.uni-freiburg.de/dataset/task_ABC_D.zip, extracted to data/calvin/task_ABC_D
hf download zzyzyzy/ReconVLA --local-dir models/zzyzyzy/ReconVLA                 # pretrain + CALVIN checkpoints
hf download google/siglip-so400m-patch14-384 --local-dir models/google/siglip-so400m-patch14-384
uvx modelscope download --model zzyzzzz699/recon_pretrained_vae --local-dir models/zzyzzzz699/recon_pretrained_vae
# the gaze boxes of the training split with ReconVLA's YOLOv8 detector, in ReconVLA's env (its README: Python 3.10,
# torch 2.1.2, ultralytics 8.3.169, pybullet), then the split cut to what training reads
/path/to/reconvla-env/bin/python scripts/calvin_gaze_crops.py data/calvin/task_ABC_D/training \
    data/calvin/task_ABC_D_reconvla/reconvla_gaze_boxes_training.json
python scripts/calvin_cut_npz.py data/calvin/task_ABC_D/training data/calvin/task_ABC_D_reconvla/training \
    data/calvin/task_ABC_D_reconvla/reconvla_gaze_boxes_training.json runs/calvin_cut_status.json
```

### LeWM (PushT)

```bash
# le-wm's PushT dataset (HDF5, 13 GB compressed, 46 GB as read) and the released checkpoint
hf download quentinll/lewm-pusht --repo-type dataset --revision 655cd446b9929369d7d406001da85c15d1457850 \
    --local-dir data/lewm/archives/pusht
unzstd data/lewm/archives/pusht/pusht_expert_train.h5.zst -o data/lewm/pusht_expert_train.h5
hf download quentinll/lewm-pusht config.json weights.pt --revision 22b330c28c27ead4bfd1888615af1340e3fe9052 \
    --local-dir models/quentinll/lewm-pusht
```

## Simulators

Each simulator runs in its own Python env; pass that env's Python as `SIM_PYTHON` (or `--sim-python`). The simulator
workers import only `openram.envs.<simulator>` (numpy and Pillow besides the simulator), from the repository root.

**LIBERO** (Python 3.10), as FastWAM's evaluation env:

```bash
conda create -y -n libero python=3.10 && conda activate libero
git clone https://github.com/Lifelong-Robot-Learning/LIBERO third_party/LIBERO && git -C third_party/LIBERO checkout 8f1084e
pip install torch robosuite==1.4.0 bddl==1.0.1 easydict==1.9 gym==0.25.2 cloudpickle future matplotlib mujoco==3.3.2 \
    pillow pyyaml termcolor
pip install --no-deps -e third_party/LIBERO --config-settings editable_mode=compat
# torch >= 2.6 loads LIBERO's init states only with weights_only=False
sed -i 's/torch.load(init_states_path)$/torch.load(init_states_path, weights_only=False)/' \
    third_party/LIBERO/libero/libero/benchmark/__init__.py
python -c "import libero.libero"   # once: LIBERO asks for its paths (or write $LIBERO_CONFIG_PATH/config.yaml)
echo "SIM_PYTHON=$CONDA_PREFIX/bin/python" && conda deactivate
```

MuJoCo renders with EGL on the GPU (`scripts/eval_libero.py` sets `MUJOCO_GL=egl` unless it is set). FastWAM and
ImageWAM send numpy arrays to the simulator, so their env needs numpy 2 (as installed above); π0.5 sends plain floats.
For LIBERO-Plus install [LIBERO-plus](https://github.com/sylvestf/LIBERO-plus) (`4976dc3`) into
`third_party/LIBERO-plus` in place of LIBERO, and pass `--libero-plus`.
The reported results ran each model's simulator with its reference's own package versions (numpy and scipy versions
can change MuJoCo rollouts): FastWAM's for FastWAM, ImageWAM's for ImageWAM, openpi's LIBERO client for π0.5 and
SimVLA (SimVLA's client is openpi's, with robosuite 1.4.0), LeRobot's for SmolVLA.

**LeRobot** (Python 3.11), for SmolVLA: LeRobot v0.4.0 (`f25ac02`) with its pinned `requirements-ubuntu.txt` (torch
2.7.1, transformers 4.57.1, mujoco 3.3.7, robosuite 1.4.0, numpy 2.2.6) and its LIBERO fork. LeRobot's eval runs the
policy and LIBERO in one process, so SmolVLA's whole eval runs in this env (openram on `PYTHONPATH`, its dependencies
come with LeRobot's); the reported results used it, and its closed loop matches LeRobot's own eval bit for bit.

```bash
conda create -y -n lerobot python=3.11 && conda activate lerobot
git clone https://github.com/huggingface/lerobot third_party/lerobot && git -C third_party/lerobot checkout f25ac02
git clone https://github.com/huggingface/lerobot-libero third_party/lerobot-libero && \
    git -C third_party/lerobot-libero checkout 48929ba
git clone https://github.com/huggingface/egl_probe third_party/egl_probe && git -C third_party/egl_probe checkout eb5e5f8
C=$CONDA_PREFIX/constraints.txt  # v0.4.0's pins without its editable / git lines (installed from the checkouts)
grep -v -E '^(-e |egl-probe @|libero @)' third_party/lerobot/requirements-ubuntu.txt | sed -E 's/\[[^]]*\]==/==/' > $C
pip install -c $C torch torchvision cmake
pip install --no-build-isolation third_party/egl_probe
pip install -c $C -e "third_party/lerobot[smolvla]"
pip install -c $C "hydra-core>=1.2,<1.4" robomimic==0.2.0 robosuite==1.4.0 bddl==1.0.1 easydict thop matplotlib \
    cloudpickle opencv-python wandb future mujoco
pip install --no-deps -e third_party/lerobot-libero --config-settings editable_mode=compat
sed -i 's/torch.load(init_states_path)$/torch.load(init_states_path, weights_only=False)/' \
    third_party/lerobot-libero/libero/libero/benchmark/__init__.py
python -c "import libero.libero"   # once: LIBERO asks for its paths (or write $LIBERO_CONFIG_PATH/config.yaml)
echo "SIM_PYTHON=$CONDA_PREFIX/bin/python" && conda deactivate
```

**LeWM** (Python 3.12): le-wm's planning eval runs on stable-worldmodel's own envs and vectorized `World`, so the
whole eval (`scripts/eval_lewm.py`, openram on `PYTHONPATH`) runs in this env. The pinned versions are those le-wm's
README installed on its release day (`stable-worldmodel[train,env]==0.0.6`, `stable-pretraining==0.1.6`):

```bash
conda create -y -n lewm python=3.12 && conda activate lewm
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
pip install --no-deps -r scripts/lewm_ref_requirements.txt
echo "SIM_PYTHON=$CONDA_PREFIX/bin/python" && conda deactivate
```

**CALVIN** (Python 3.8): install [CALVIN](https://github.com/mees/calvin) (`fa03f01`) following its `install.sh`,
with `numpy==1.23.5` as ReconVLA's README pins it. PyBullet renders with EGL on `EGL_VISIBLE_DEVICES` (default: the
first of `CUDA_VISIBLE_DEVICES`).

## Development

```bash
uv run ruff check . && uv run ruff format --check . && uv run pyright && uv run pytest -q
```

GPU tests run when GPUs are present and skip otherwise. A new model is a folder under `openram/models/` that
exports `config_class`, `policy_class` and `processor_class`, passes `tests/test_modeling_common.py`, and ships a
recipe and a run script.

## Acknowledgements

OpenRAM ports code from [FastWAM](https://github.com/yuantianyuan01/FastWAM),
[ImageWAM](https://github.com/yuyangalin/ImageWAM), [ReconVLA](https://github.com/OpenHelix-Team/ReconVLA),
[openpi](https://github.com/Physical-Intelligence/openpi), [le-wm](https://github.com/lucas-maes/le-wm),
[stable-worldmodel](https://github.com/galilai-group/stable-worldmodel),
[LeRobot](https://github.com/huggingface/lerobot), [FLUX.2](https://github.com/black-forest-labs/flux2),
[Wan2.2](https://github.com/Wan-Video/Wan2.2), [transformers](https://github.com/huggingface/transformers) and
[diffusers](https://github.com/huggingface/diffusers); see `THIRD_PARTY_NOTICES.md`. Model weights and datasets keep
their own licenses.

## License

Apache License 2.0 (`LICENSE`).
