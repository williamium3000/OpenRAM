# Third-party notices

OpenRAM is released under the Apache License 2.0 (`LICENSE`). Parts of it are copied or ported from the projects
below; each such file names its source in a header comment (`# Copied from ...` / `# Ported from ...`). Their
licenses and copyright notices follow.

| Project | Commit | License | Used in |
|---|---|---|---|
| [FastWAM](https://github.com/yuantianyuan01/FastWAM) | 7faa711 | MIT | `openram/models/fast_wam`, `openram/models/backbone/wan`, `openram/envs/libero.py`, `openram/eval/libero.py`, `tests/trainer` |
| [ImageWAM](https://github.com/yuyangalin/ImageWAM) | 5d4a341 | MIT | `openram/models/image_wam`, `openram/eval/libero.py` (LIBERO-Plus protocol) |
| [ReconVLA](https://github.com/OpenHelix-Team/ReconVLA) | 047ccd9 | MIT | `openram/models/reconvla`, `openram/envs/calvin.py`, `openram/eval/calvin.py`, `openram/data/calvin.py`, `scripts/calvin_gaze_crops.py` |
| [openpi](https://github.com/Physical-Intelligence/openpi) | 215abfb | Apache-2.0 | `openram/models/pi05`, `openram/data/libero_openpi.py`, `openram/eval/libero.py` (openpi protocol) |
| [FLUX.2](https://github.com/black-forest-labs/flux2) | 50fe516 | Apache-2.0 | `openram/models/backbone/flux2` |
| [Wan2.2](https://github.com/Wan-Video/Wan2.2) (via FastWAM / DiffSynth-Studio) | | Apache-2.0 | `openram/models/backbone/wan` |
| [transformers](https://github.com/huggingface/transformers) | | Apache-2.0 | `openram/models/backbone/qwen3`, `openram/models/backbone/wan/text_encoder.py`, `openram/models/reconvla` (Qwen2, SigLIP), `openram/models/pi05`, `openram/models/lewm` (ViT), `openram/models/backbone/smolvlm`, `tests/trainer/test_schedule.py` |
| [le-wm](https://github.com/lucas-maes/le-wm) | bf04d3e | MIT | `openram/models/lewm`, `openram/eval/lewm.py` |
| [stable-worldmodel](https://github.com/galilai-group/stable-worldmodel) | 0.0.6 (release) | MIT | `openram/models/lewm` (CEM solver) |
| [LeRobot](https://github.com/huggingface/lerobot) | v0.4.0 (release) | Apache-2.0 | `openram/models/smolvla`, `openram/envs/libero.py` / `openram/eval/libero.py` (LeRobot protocol), `openram/trainer/trainer.py` (`lerobot_lr_multiplier`) |
| [SimVLA](https://github.com/LUOyk1999/SimVLA) | 32700d0 | Apache-2.0 | `openram/models/simvla`, `openram/data/libero_hdf5.py`, `openram/eval/libero.py` (SimVLA protocol) |
| [diffusers](https://github.com/huggingface/diffusers) | | Apache-2.0 | `openram/models/backbone/flux1` |
| [accelerate](https://github.com/huggingface/accelerate) | v1.12 (release) | Apache-2.0 | `tests/trainer/test_sampler.py` |
| [robosuite](https://github.com/ARISE-Initiative/robosuite) (via FastWAM) | | MIT | `openram/envs/libero.py` (`quat2axisangle`) |

ReconVLA's denoiser (`multimodal_denoiser/denoiser_dit.py`) is adapted there from facebookresearch/DiT (CC-BY-NC);
OpenRAM does not copy that file: `openram/models/reconvla/modeling_reconvla.py` reimplements the computation.

Not included, used at run time: the simulators (LIBERO: MIT, LIBERO-Plus, CALVIN: MIT, stable-worldmodel's envs for
LeWM: MIT) are installed separately;
`scripts/calvin_gaze_crops.py` imports ReconVLA's crop selection and ultralytics (AGPL-3.0) from a ReconVLA checkout.
Model weights and datasets are not part of this repository and keep their own licenses (for example: the π0.5
checkpoints, the Gemma Terms of Use; FLUX.2 [dev]'s autoencoder and ReconVLA's VAE (FLUX.1 [dev]'s), the FLUX
non-commercial licenses). Check each before use.

## Apache License 2.0

openpi, FLUX.2, Wan2.2, transformers, diffusers, accelerate, LeRobot and SimVLA are licensed under the Apache License, Version 2.0; its
full text is in `LICENSE`. Copyright in the copied code remains with the authors of each project.

## MIT License (FastWAM, ImageWAM, ReconVLA, robosuite, le-wm, stable-worldmodel)

Copyright (c) 2026 The FastWAM Authors
Copyright (c) 2026 Yuyang "Alice.L"
Copyright (c) 2025 Wenxuan Song, Ziyang Zhou, Han Zhao, Jiayi Chen, Pengxiang Ding, Haodong Yan, Yuxin Huang, Haodong Yan, Yuxin Huang, Feilong Tang, Donglin Wang, Haoang Li
Copyright (c) 2022 Stanford Vision and Learning Lab and UT Robot Perception and Learning Lab
Copyright (c) 2026 Lucas Maes
Copyright (c) 2026 GalilAI-group

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
