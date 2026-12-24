"""Evaluate a released FastWAM or ImageWAM LIBERO checkpoint through openram (policy, processor, LIBERO env adapter)
under the reference evals' protocol (both forks of eval_libero_single.py and their configs/sim_libero.yaml: seed 42,
replan every 10 actions, 50 trials per task, one observation per policy call; ImageWAM's documented wrapper
scripts/flux2/run_eval_flux2_libero.sh overrides these to 12 / 25 and renders with osmesa). Model-specific, in the loaders: FastWAM compiles the reference's regions
(`compile_action_infer: true`) and runs first-frame mode with an explicit `sigma_shift`; ImageWAM runs eager with its
configured shift. Run from ~/openram/repo with env.sh sourced:
  CUDA_VISIBLE_DEVICES=0 python scripts/eval_libero.py --model fast_wam --sigma-shift 1.0 \
      --ckpt ~/openram/models/yuanty/fastwam/libero_optional_idm_2cam224.pt --run-dir ~/openram/runs/<exp>
  CUDA_VISIBLE_DEVICES=0 python scripts/eval_libero.py --model image_wam \
      --ckpt ~/openram/models/yuyangalin/ImageWAM-FLUX.2-4B-LIBERO/model.pt --run-dir ~/openram/runs/<exp>
`--libero-plus` evaluates on LIBERO-Plus instead, as ImageWAM's scripts/flux2/run_eval_flux2_libero_plus.sh: its 20%
task sample, one trial per task (FastWAM keeps its own replan 10; ImageWAM's wrapper: --replan-steps 12), in the sim
env `<SIM_ENVS>_plus` (scripts/setup_libero_plus.sh), with per-category results. ImageWAM's LIBERO-Plus wrapper also
sets `model.qwen_context_len=128` (the released 4B config and the LIBERO wrapper: 512), so --text-len defaults to 128
there; no LIBERO-Plus prompt exceeds 81 tokens, so this only changes the padded length (docs/models/image_wam.md).
`--model pi05` evaluates openpi's PyTorch conversion of the released `pi05_libero` (or our trainer's export), bf16, in
envs/pi05 (openpi's torch build), simulator in openpi's client env; its policy side is its own (replan 5, raw float64
env actions: continuous gripper, fresh noise per call: one generator per episode). The env side defaults to the WAMs' (seed 42, 30 no-op steps, 400 / 700 max steps,
50 trials); `--preset openpi` selects openpi's own (seed 7, 10 no-op steps, 220 / 280 / 300 / 520; docs/models/pi05.md):
  CUDA_VISIBLE_DEVICES=2 ~/openram/envs/pi05/bin/python scripts/eval_libero.py --model pi05 --preset openpi \
      --ckpt ~/openram/models/openpi-assets/checkpoints/pi05_libero_pytorch --run-dir ~/openram/runs/<exp>
`--model vla0` evaluates VLA-0 (the released `ankgoyal/vla0-libero/model_last` or our export; docs/models/vla0.md) with
its eval: `--preset vla0` (openpi's env side + a fresh env every 5 episodes), replan 1 (the policy ensembles), raw env
actions (gripper binarized), 256x256 frames, simulator in envs/vla0_ref (the reference's packages):
  CUDA_VISIBLE_DEVICES=0 python scripts/eval_libero.py --model vla0 --preset vla0 \
      --ckpt ~/openram/models/ankgoyal/vla0-libero/model_last --run-dir ~/openram/runs/<exp>
`--model starvla` evaluates a released StarVLA run directory (QwenOFT on Qwen3-VL, e.g.
`StarVLA/Qwen3-VL-OFT-LIBERO-4in1`; base VLM `--base-vlm`; WanOFT: `--base-vlm` = the Wan2.2-TI2V-5B-Diffusers
folder) or our export with StarVLA's LIBERO eval (docs/models/starvla.md): openpi's env side (`--preset openpi`, one
env per task), the model's 8-action chunk run open loop (replan 8), 256x256 frames (the processor resizes to 224 as the client), bf16 (the server's `.to(bfloat16)`),
simulator in envs/starvla_libero (its client's packages); run in envs/starvla_parity for the reference's kernels:
  CUDA_VISIBLE_DEVICES=0 OPENRAM_ROOT=~/openram PYTHONPATH=. ~/openram/envs/starvla_parity/bin/python \
      scripts/eval_libero.py --model starvla --preset openpi --ckpt ~/openram/models/StarVLA/Qwen3-VL-OFT-LIBERO-4in1 \
      --base-vlm ~/openram/models/Qwen/Qwen3-VL-4B-Instruct --run-dir ~/openram/runs/<exp>
`--model smolvla` evaluates `HuggingFaceVLA/smolvla_libero` (`--base-vlm` = the SmolVLM2 folder, for the tokenizer) or our
export with LeRobot v0.4.0's LIBERO eval (docs/models/smolvla.md): `--preset lerobot` (seed 1000 + trial per episode,
its reset, 10 no-op steps, 280 / 280 / 300 / 520), a policy call every step, 256x256 frames, raw float32 env actions,
fresh noise per call (one generator per episode), TF32 matmuls; simulator and policy in envs/smolvla_ref:
  CUDA_VISIBLE_DEVICES=0 OPENRAM_ROOT=~/openram PYTHONPATH=. ~/openram/envs/smolvla_ref/bin/python scripts/eval_libero.py \
      --model smolvla --preset lerobot --ckpt ~/openram/models/HuggingFaceVLA/smolvla_libero \
      --base-vlm ~/openram/models/HuggingFaceTB/SmolVLM2-500M-Video-Instruct --run-dir ~/openram/runs/<exp>
`--model vla0_smol` evaluates `Robot-Learning-Collective/VLA-0-Smol` (`--base-vlm` = the SmolVLM2 folder, for the
tokenizer) or our export with its lerobot-experiments fork's LIBERO eval (docs/models/vla0_smol.md): `--preset lerobot`
(the fork's env side = LeRobot v0.4.0's), a policy call every env step ensembled over the last 8 chunks (the blog's
protocol), fp16 autocast + TF32 + cudnn benchmark (lerobot-eval with `use_amp`), raw float32 env actions, the state
rebuilt in the fork's float32 path (`VLA0SmolProcessor._state`); simulator and policy in envs/vla0smol_ref. Pass
`--batch-policy` (the reference evals 50 envs per batched forward; one call per observation needs ~4.5 s of greedy
decoding, batching 20 brings it to ~0.3 s):
  CUDA_VISIBLE_DEVICES=0 OPENRAM_ROOT=~/openram PYTHONPATH=. ~/openram/envs/vla0smol_ref/bin/python scripts/eval_libero.py \
      --model vla0_smol --preset lerobot --batch-policy --ckpt ~/openram/models/Robot-Learning-Collective/VLA-0-Smol \
      --base-vlm ~/openram/models/HuggingFaceTB/SmolVLM2-500M-Video-Instruct --run-dir ~/openram/runs/<exp>
`--model simvla` evaluates `YuankaiLuo/SimVLA-LIBERO` (`--base-vlm` = the SmolVLM folder; the norm stats of SimVLA's
repo) or our export with SimVLA's LIBERO eval (docs/models/simvla.md): `--preset simvla` (openpi's env side with max
steps 800 / 800 / 800 / 900), replan 5, the client's 224x224 frames, raw env actions, fresh noise per call (one
generator per episode), float32; simulator in envs/simvla_libero, policy in envs/simvla_ref:
  CUDA_VISIBLE_DEVICES=0 OPENRAM_ROOT=~/openram PYTHONPATH=. ~/openram/envs/simvla_ref/bin/python scripts/eval_libero.py \
      --model simvla --preset simvla --ckpt ~/openram/models/YuankaiLuo/SimVLA-LIBERO \
      --base-vlm ~/openram/models/HuggingFaceTB/SmolVLM-500M-Instruct --run-dir ~/openram/runs/<exp>
`--model gr00t` evaluates a released `nvidia/GR00T-N1.7-LIBERO/<suite>` checkpoint (`--base-vlm` = the Cosmos-Reason2-2B
folder) or our export with GR00T's own eval (`openram.eval.gr00t_libero`: their env side in-process, 5 async envs
batched per call, 8 of 16 actions per call, 720 steps, no init states; seeded with --seed, default 0; 10 episodes per
task as their README), bf16, everything in envs/gr00t_ref (their package and LIBERO; docs/models/gr00t.md):
  CUDA_VISIBLE_DEVICES=0 OPENRAM_ROOT=~/openram PYTHONPATH=. ~/openram/envs/gr00t_ref/bin/sim-python scripts/eval_libero.py \
      --model gr00t --ckpt ~/openram/models/nvidia/GR00T-N1.7-LIBERO/libero_10 --suites libero_10 \
      --base-vlm ~/openram/models/nvidia/Cosmos-Reason2-2B --run-dir ~/openram/runs/<exp>
`--model cosmos_policy` evaluates a converted `nvidia/Cosmos-Policy-LIBERO-Predict2-2B` (`convert_release`) or our
export with Cosmos Policy's LIBERO eval (`--preset cosmos`: env seed 0 with its per-step reseeding, 10 no-op steps,
220 / 280 / 300 / 520, 256x256 renders; the 16-action chunk run open loop, raw float64 env actions; `--seed` is its
`--seed`, the sampler noise, default 195; LIBERO.md: 195 / 196 / 197), bf16 with TF32, simulator in envs/cosmos_ref
(docs/models/cosmos_policy.md):
  CUDA_VISIBLE_DEVICES=0 OPENRAM_ROOT=~/openram PYTHONPATH=. ~/openram/envs/cosmos_parity/bin/python \
      scripts/eval_libero.py --model cosmos_policy --preset cosmos --seed 195 \
      --ckpt ~/openram/runs/cosmos_convert/policy --run-dir ~/openram/runs/<exp>
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
from pathlib import Path
from typing import Any

import torch

from openram.eval import gr00t_libero, libero
from openram.models.backbone.wan.vae import WanVAE
from openram.models.fast_wam.configuration_fast_wam import FastWAMConfig
from openram.models.fast_wam.convert_fast_wam_checkpoint import released_norm_stats, released_policy_state_dict
from openram.models.fast_wam.modeling_fast_wam import FastWAMCore, FastWAMPolicy, mot_layer
from openram.models.fast_wam.processing_fast_wam import FastWAMProcessor
from openram.models.image_wam.configuration_image_wam import ImageWAMConfig
from openram.models.image_wam.convert_image_wam_checkpoint import released_norm_stats as image_wam_norm_stats
from openram.models.image_wam.convert_image_wam_checkpoint import released_policy_state_dict as image_wam_state_dict
from openram.models.image_wam.modeling_image_wam import ImageWAMPolicy
from openram.models.image_wam.processing_image_wam import ImageWAMProcessor

SEED = 42  # both references: configs/train.yaml `seed`
# Simulator env per model: each reference's own (numpy / scipy versions change MuJoCo results on AVX-512 CPUs).
# envs/libero is FastWAM's pins (scripts/setup_libero.sh); envs/imagewam_eval is ImageWAM's (setup_imagewam_eval.sh);
# envs/pi05_libero openpi's LIBERO client (setup_pi05_ref.sh); envs/vla0_ref VLA-0's (setup_vla0_ref.sh).
# LIBERO-Plus: + "_plus". Replan: configs/sim_libero.yaml; openpi's examples/libero/main.py; VLA-0 ensembles every step.
SIM_ENVS = {"fast_wam": "libero", "image_wam": "imagewam_eval", "pi05": "pi05_libero", "vla0": "vla0_ref",
            "starvla": "starvla_libero", "smolvla": "smolvla_ref", "simvla": "simvla_libero",
            "lingbot_va": "starvla_libero", "cosmos_policy": "cosmos_ref", "vla_jepa": "starvla_libero",
            "vla0_smol": "vla0smol_ref"}  # fmt: skip
REPLAN = {"fast_wam": 10, "image_wam": 10, "pi05": 5, "vla0": 1, "starvla": 8, "smolvla": 1, "simvla": 5,
          "lingbot_va": 16, "cosmos_policy": 16, "vla_jepa": 7, "vla0_smol": 1}  # fmt: skip
COSMOS_NOISE_SEED = 195  # its LIBERO.md command's first --seed
LINGBOT_SEED, LINGBOT_STEPS_WAIT, LINGBOT_MAX_STEPS = 42, 5, {"libero_10": 795}  # its client: 5 no-ops, timestep < 800


def compile_like_reference(core: FastWAMCore) -> None:
    """Compile what the reference eval compiles (`compile_action_infer: true`, fastwam.py:1100-1150): the video layers
    of the prefill (its `prepare` stays eager) and one action denoising step; the Euler updates stay eager. Like the
    reference, marks a CUDA-graph step before each call and clones the cache the graph owns. Inductor skips CUDA graphs
    for the action step (our `ActionDiT.prepare` builds its RoPE table on the CPU): slower, numerically identical."""
    blocks = core.video_expert.blocks

    def layers(x, t_mod, ctx, freqs, mask):
        cache = []
        for blk in blocks:
            (x,), kv = mot_layer([blk], [x], [t_mod], [freqs], [ctx], mask)
            cache.append(kv)
        return cache

    layers_c = torch.compile(layers, mode="reduce-overhead", fullgraph=True)
    velocity_c = torch.compile(core.action_velocity, mode="reduce-overhead", fullgraph=True)

    # Copied from openram.models.fast_wam.modeling_fast_wam.FastWAMCore.prefill_video, with the layers compiled
    def prefill_video(first_latent, context, mask):
        timestep = torch.zeros(first_latent.shape[:1], dtype=first_latent.dtype, device=first_latent.device)
        x, _, t_mod, ctx, freqs, _ = core.video_expert.prepare(first_latent, timestep, context)
        torch.compiler.cudagraph_mark_step_begin()
        return [(k.clone(), v.clone()) for k, v in layers_c(x, t_mod, ctx, freqs, mask)]

    def action_velocity(*args):
        torch.compiler.cudagraph_mark_step_begin()
        return velocity_c(*args)

    core.prefill_video = prefill_video  # type: ignore[method-assign]
    core.action_velocity = action_velocity  # type: ignore[method-assign]


def load_fast_wam(ckpt: str, sigma_shift: float) -> tuple[FastWAMPolicy, FastWAMProcessor, dict]:
    """The released checkpoint as our policy + processor, compiled as the reference eval; and the inference params."""
    models = os.environ["DIFFSYNTH_MODEL_BASE_PATH"]
    config = FastWAMConfig(action_infer_shift=sigma_shift)
    with torch.device("meta"):
        policy = FastWAMPolicy(config)
    policy.vae = WanVAE(config.vae_dim, config.vae_dec_dim)  # real: its latent mean/std buffers are not in the file
    policy.load_state_dict(released_policy_state_dict(ckpt, models), strict=True, assign=True)
    policy.to_dtype(torch.bfloat16).to("cuda").eval()
    compile_like_reference(policy.core)
    stats = ckpt.replace(".pt", "_dataset_stats.json")
    tokenizer = f"{models}/Wan-AI/Wan2.1-T2V-1.3B/google/umt5-xxl/tokenizer.json"
    processor = FastWAMProcessor(config, released_norm_stats(stats, "libero"), tokenizer_file=tokenizer)
    params = {
        "ckpt": ckpt, "norm_stats": stats, "policy": "fast_wam", "action_infer_mode": "first_frame",
        "dtype": "bfloat16", "action_infer_shift": sigma_shift, "num_inference_steps": config.num_inference_steps,
        "action_horizon": config.action_horizon, "compile": "as the reference's compile_action_infer",
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }  # fmt: skip
    return policy, processor, params


def load_fast_wam_trained(path: str, sigma_shift: float) -> tuple[FastWAMPolicy, FastWAMProcessor, dict]:
    """A policy exported by our trainer (`runs/<exp>/policy/step_*`), compiled and run as the released one."""
    policy = FastWAMPolicy.from_pretrained(path, dtype=torch.bfloat16, device="cuda")
    policy.config = dataclasses.replace(policy.config, action_infer_shift=sigma_shift)
    compile_like_reference(policy.core)
    params = {
        "ckpt": path, "policy": "fast_wam", "action_infer_mode": "first_frame", "dtype": "bfloat16",
        "action_infer_shift": sigma_shift, "num_inference_steps": policy.config.num_inference_steps,
        "action_horizon": policy.config.action_horizon, "compile": "as the reference's compile_action_infer",
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }  # fmt: skip
    return policy, FastWAMProcessor.from_pretrained(path), params


def load_image_wam(ckpt: str, text_len: int) -> tuple[ImageWAMPolicy, ImageWAMProcessor, dict]:
    """The released checkpoint (`model.pt` next to its `dataset_stats.json`) as our policy + processor (eager, as the
    reference eval), prompts padded / truncated to `text_len` tokens; and the inference params."""
    models = os.environ["DIFFSYNTH_MODEL_BASE_PATH"]
    config = ImageWAMConfig(text_len=text_len)
    with torch.device("meta"):
        policy = ImageWAMPolicy(config)
    policy.load_state_dict(image_wam_state_dict(ckpt, models, config), strict=True, assign=True)
    policy.to_dtype(torch.bfloat16).to("cuda").eval()
    stats = str(Path(ckpt).parent / "dataset_stats.json")
    tokenizer = f"{models}/Qwen/Qwen3-4B/tokenizer.json"
    processor = ImageWAMProcessor(config, image_wam_norm_stats(stats, "libero"), tokenizer_file=tokenizer)
    params = {
        "ckpt": ckpt, "norm_stats": stats, "policy": "image_wam", "dtype": "bfloat16",
        "action_shift": config.action_shift, "num_inference_steps": config.num_inference_steps,
        "action_horizon": config.action_horizon, "text_len": text_len, "compile": "none (as the reference eval)",
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }  # fmt: skip
    return policy, processor, params


def load_image_wam_trained(path: str, text_len: int) -> tuple[ImageWAMPolicy, ImageWAMProcessor, dict]:
    """A policy exported by our trainer (`runs/<exp>/policy/step_*`), run as the released one (eager); prompts padded /
    truncated to `text_len` tokens (only the processor reads it)."""
    policy = ImageWAMPolicy.from_pretrained(path, dtype=torch.bfloat16, device="cuda")
    policy.config = dataclasses.replace(policy.config, text_len=text_len)
    stats = ImageWAMProcessor.from_pretrained(path).stats
    processor = ImageWAMProcessor(policy.config, stats, tokenizer_file=Path(path) / "tokenizer.json")
    params = {
        "ckpt": path, "policy": "image_wam", "dtype": "bfloat16", "action_shift": policy.config.action_shift,
        "num_inference_steps": policy.config.num_inference_steps, "action_horizon": policy.config.action_horizon,
        "text_len": text_len, "compile": "none (as the reference eval)",
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }  # fmt: skip
    return policy, processor, params


def load_pi05(ckpt: str) -> tuple[Any, Any, dict]:
    """openpi's PyTorch conversion of a released checkpoint (its directory), or our trainer's export, bf16 with openpi's
    float32 set (`Pi05Policy.to_dtype`), eager; and the inference params."""
    from openram.models.pi05 import Pi05Policy, Pi05Processor
    from openram.models.pi05.convert_pi05_checkpoint import load_openpi_policy

    if (Path(ckpt) / "processor_config.json").is_file():  # our export
        policy = Pi05Policy.from_pretrained(ckpt, dtype=torch.bfloat16, device="cuda")
        processor = Pi05Processor.from_pretrained(ckpt)
    else:
        policy = load_openpi_policy(ckpt)
        tokenizer = f"{os.environ['OPENRAM_ROOT']}/models/big_vision/paligemma_tokenizer.json"
        processor = Pi05Processor(policy.config, tokenizer_file=tokenizer)
    params = {"ckpt": ckpt, "policy": "pi05", "dtype": "bfloat16 (openpi's float32 set kept)",
              "num_inference_steps": policy.config.num_inference_steps, "torch": torch.__version__,
              "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}  # fmt: skip
    return policy, processor, params


def load_vla0(ckpt: str) -> tuple[Any, Any, dict]:
    """The released checkpoint's `model_last/` (HF format) or our export, bf16, eager."""
    from openram.models.auto import AutoPolicy, AutoProcessor
    from openram.models.vla0.convert_vla0_checkpoint import load_policy, load_processor

    if (Path(ckpt) / "model.safetensors.index.json").is_file():
        policy, processor = load_policy(ckpt), load_processor(ckpt)
    else:
        policy, processor = AutoPolicy.from_pretrained(ckpt), AutoProcessor.from_pretrained(ckpt)
    params = {"ckpt": ckpt, "policy": "vla0", "dtype": "bfloat16", "ensemble": policy.config.ensemble}
    return policy.to("cuda").eval(), processor, params


def load_starvla(ckpt: str, base_vlm: str | None, fast: str | None = None) -> tuple[Any, Any, dict]:
    """A released StarVLA run directory (with the base VLM folder) or our export, cast to bf16 as the reference
    server (`.to(torch.bfloat16)`: RoPE inv_freq included), eager. `fast`: QwenFast's FAST tokenizer folder."""
    from openram.models.auto import AutoPolicy, AutoProcessor
    from openram.models.starvla.convert_starvla_checkpoint import load_policy, load_processor

    if (Path(ckpt) / "checkpoints").is_dir():
        if base_vlm is None:
            raise ValueError("a released StarVLA run needs --base-vlm")
        policy, processor = load_policy(ckpt, base_vlm), load_processor(ckpt, base_vlm, fast)
    else:
        policy, processor = AutoPolicy.from_pretrained(ckpt), AutoProcessor.from_pretrained(ckpt)
    from openram.models.starvla import StarVLAConfig

    c = policy.config
    assert isinstance(c, StarVLAConfig)
    params = {"ckpt": ckpt, "policy": "starvla", "head": c.head, "dtype": "bfloat16 (whole model)",
              "backbone": type(c.backbone).__name__, "attn": getattr(c.backbone, "attn_implementation", "sdpa"),
              "torch": torch.__version__}  # fmt: skip
    return policy.to(torch.bfloat16).to("cuda").eval(), processor, params


def load_vla_jepa(ckpt: str) -> tuple[Any, Any, dict]:
    """A converted VLA-JEPA run (convert_vla_jepa_checkpoint) or our export, cast to bf16 as the reference server
    (`--use_bf16`: RoPE inv_freq included), flash-attention 2."""
    from openram.models.auto import AutoPolicy, AutoProcessor
    from openram.models.vla_jepa import VLAJEPAConfig

    policy, processor = AutoPolicy.from_pretrained(ckpt), AutoProcessor.from_pretrained(ckpt)
    c = policy.config
    assert isinstance(c, VLAJEPAConfig)
    params = {"ckpt": ckpt, "policy": "vla_jepa", "dtype": "bfloat16 (whole model)",
              "attn": c.backbone.attn_implementation, "torch": torch.__version__}  # fmt: skip
    return policy.to(torch.bfloat16).to("cuda").eval(), processor, params


def load_smolvla(ckpt: str, base_vlm: str | None) -> tuple[Any, Any, dict]:
    """The released lerobot checkpoint (with the SmolVLM2 folder for the tokenizer) or our export, in its stored dtypes
    (bf16, float32 projections); TF32 matmuls and cudnn benchmark, as lerobot-eval sets them process-wide."""
    from openram.models.auto import AutoPolicy, AutoProcessor
    from openram.models.smolvla.convert_smolvla_checkpoint import load_policy, load_processor

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    if (Path(ckpt) / "policy_preprocessor.json").is_file():
        if base_vlm is None:
            raise ValueError("a released SmolVLA checkpoint needs --base-vlm")
        policy, processor = load_policy(ckpt), load_processor(ckpt, base_vlm)
    else:
        policy, processor = AutoPolicy.from_pretrained(ckpt), AutoProcessor.from_pretrained(ckpt)
    params = {"ckpt": ckpt, "policy": "smolvla", "dtype": "bf16 + float32 projections", "tf32": True,
              "num_steps": policy.config.num_steps, "torch": torch.__version__}  # fmt: skip
    return policy.to("cuda").eval(), processor, params


class WristAsImage2:
    """The canonical eval observation names the wrist camera `wrist_image`; the VLA-0-Smol dataset (and so its
    processor's `cameras`) calls it `image2`."""

    def __init__(self, inner: Any):
        self.inner = inner

    def __call__(self, samples: list[dict[str, Any]], mode: str) -> dict[str, torch.Tensor]:
        key = "observation.images.wrist_image"
        return self.inner([s | {"observation.images.image2": s[key]} if key in s else s for s in samples], mode)

    def postprocess_actions(self, actions: torch.Tensor, samples: list[dict[str, Any]]) -> torch.Tensor:
        return self.inner.postprocess_actions(actions, samples)


def load_vla0_smol(ckpt: str, base_vlm: str | None) -> tuple[Any, Any, dict]:
    """The released lerobot-experiments checkpoint (with the SmolVLM2 folder for the tokenizer) or our export, float32
    run under fp16 autocast (`config.amp`, the reference's `use_amp` eval); TF32 matmuls and cudnn benchmark as
    lerobot-eval. The blog's protocol: a chunk generated every env step, ensembled over the last 8 (`config.ensemble`;
    the released config.json evals the chunk open loop instead — its README overrides as here)."""
    from openram.models.auto import AutoPolicy, AutoProcessor
    from openram.models.vla0_smol.convert_vla0_smol_checkpoint import load_policy, load_processor

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    if (Path(ckpt) / "train_config.json").is_file():
        if base_vlm is None:
            raise ValueError("a released VLA-0-Smol checkpoint needs --base-vlm")
        policy, processor = load_policy(ckpt), load_processor(ckpt, base_vlm)
    else:
        policy, processor = AutoPolicy.from_pretrained(ckpt), AutoProcessor.from_pretrained(ckpt)
    policy.config = dataclasses.replace(policy.config, ensemble=8)
    policy.token_texts = processor.token_texts()
    params = {"ckpt": ckpt, "policy": "vla0_smol", "dtype": "float32 + fp16 autocast", "tf32": True,
              "ensemble": policy.config.ensemble, "amp": policy.config.amp, "torch": torch.__version__}  # fmt: skip
    return policy.to("cuda").eval(), WristAsImage2(processor), params


def load_simvla(ckpt: str, base_vlm: str | None) -> tuple[Any, Any, dict]:
    """The released checkpoint (with SimVLA's norm_stats/libero_norm.json and the SmolVLM folder for the tokenizer) or
    our export, float32 as the reference server."""
    from openram.models.auto import AutoPolicy, AutoProcessor
    from openram.models.simvla.convert_simvla_checkpoint import load_policy, load_processor

    if (Path(ckpt) / "state.json").is_file():
        if base_vlm is None:
            raise ValueError("a released SimVLA checkpoint needs --base-vlm")
        norm = f"{os.environ['OPENRAM_ROOT']}/third_party/SimVLA/32700d0/norm_stats/libero_norm.json"
        policy, processor = load_policy(ckpt, norm), load_processor(ckpt, norm, base_vlm)
    else:
        policy, processor = AutoPolicy.from_pretrained(ckpt), AutoProcessor.from_pretrained(ckpt)
    params = {"ckpt": ckpt, "policy": "simvla", "dtype": "float32", "torch": torch.__version__,
              "num_inference_steps": policy.config.num_inference_steps}  # fmt: skip
    return policy.to("cuda").eval(), processor, params


def load_lingbot_va(ckpt: str) -> tuple[Any, Any, dict]:
    """The released diffusers-layout folder (`robbyant/lingbot-va-posttrain-libero-long`) or our export, bf16."""
    from openram.models.auto import AutoPolicy, AutoProcessor
    from openram.models.lingbot_va.convert_lingbot_va_checkpoint import load_release
    from openram.models.lingbot_va.processing_lingbot_va import LingBotVAProcessor

    if (Path(ckpt) / "transformer").is_dir():
        policy = load_release(ckpt).to_dtype(torch.bfloat16)
        processor = LingBotVAProcessor(policy.config, tokenizer_file=Path(ckpt) / "tokenizer/tokenizer.json")
    else:
        policy, processor = AutoPolicy.from_pretrained(ckpt, dtype=torch.bfloat16), AutoProcessor.from_pretrained(ckpt)
    c = policy.config
    params = {"ckpt": ckpt, "policy": "lingbot_va", "dtype": "bf16", "torch": torch.__version__,
              "num_inference_steps": c.num_inference_steps, "action_num_inference_steps": c.action_num_inference_steps,
              "guidance_scale": c.guidance_scale}  # fmt: skip
    return policy.to("cuda").eval(), processor, params


def load_cosmos_policy(ckpt: str, noise_seed: int) -> tuple[Any, Any, dict]:
    """A converted release or our export, bf16, the sampler noise from `noise_seed` (the reference's --seed); TF32 on
    (its model loader) and deterministic cuDNN (its DETERMINISTIC eval)."""
    from openram.models.auto import AutoPolicy, AutoProcessor

    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    policy, processor = AutoPolicy.from_pretrained(ckpt, dtype=torch.bfloat16), AutoProcessor.from_pretrained(ckpt)
    policy.config = dataclasses.replace(policy.config, noise_seed=noise_seed)
    params = {"ckpt": ckpt, "policy": "cosmos_policy", "dtype": "bf16", "tf32": True, "noise_seed": noise_seed,
              "num_steps": policy.config.num_steps, "torch": torch.__version__}  # fmt: skip
    return policy.to("cuda").eval(), processor, params


def load_gr00t(ckpt: str, base_vlm: str | None) -> tuple[Any, Any, dict]:
    """A released GR00T N1.7 checkpoint (with the base VLM folder) or our export, bf16 as stored."""
    from openram.models.auto import AutoPolicy, AutoProcessor
    from openram.models.gr00t.convert_gr00t_checkpoint import load_policy, load_processor

    if (Path(ckpt) / "embodiment_id.json").is_file():
        if base_vlm is None:
            raise ValueError("a released GR00T checkpoint needs --base-vlm")
        policy, processor = load_policy(ckpt, base_vlm), load_processor(ckpt, base_vlm)
    else:
        policy, processor = AutoPolicy.from_pretrained(ckpt), AutoProcessor.from_pretrained(ckpt)
    params = {"ckpt": ckpt, "policy": "gr00t", "dtype": "bfloat16", "torch": torch.__version__}
    return policy.to_dtype(torch.bfloat16).to("cuda").eval(), processor, params


def libero_plus_tasks() -> dict[tuple[str, int], str]:
    path = f"{os.environ['OPENRAM_ROOT']}/third_party/LIBERO-plus/libero/libero/benchmark/task_classification.json"
    return libero.libero_plus_tasks(json.loads(Path(path).read_text()))


def evaluate(policy, processor, params: dict, args: argparse.Namespace, tasks: list, categories: dict | None) -> dict:
    if args.model == "pi05":
        size = (policy.config.vision.image_size,) * 2
    elif args.model == "vla0":
        size = (policy.config.frame_size,) * 2
    elif args.model in ("starvla", "smolvla", "cosmos_policy", "vla0_smol", "vla_jepa"):
        size = (256, 256)  # the client's render size / LeRobot's; the processor / model resizes
    elif args.model == "simvla":
        size = (224, 224)  # the client's resize_with_pad of the 256x256 renders (PIL bilinear)
    else:
        size = policy.config.image_size
    return libero.evaluate(
        policy, processor, tasks=tasks,
        num_trials=args.num_trials, seed=args.seed, replan_steps=args.replan_steps, image_size=size,
        num_workers=args.num_workers, python=f"{os.environ['OPENRAM_ROOT']}/envs/{args.sim_env}/bin/sim-python",
        batch_policy=args.batch_policy,
        run_dir=args.run_dir, params=params | {"libero_plus": categories is not None}, categories=categories,
        num_steps_wait=args.num_steps_wait, max_steps=args.max_steps, raw_actions=args.model in ("pi05", "vla0", "smolvla", "simvla", "lingbot_va", "cosmos_policy", "vla0_smol"),
        episodes_per_env=args.episodes_per_env, noise_per_episode=args.model in ("pi05", "smolvla", "simvla"),
        device_noise=args.model in ("starvla", "lingbot_va"), lerobot=args.preset == "lerobot",
        lingbot=args.preset == "lingbot", reseed=args.preset == "cosmos",
    )  # fmt: skip


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--model",
        choices=[
            "fast_wam",
            "image_wam",
            "pi05",
            "vla0",
            "starvla",
            "smolvla",
            "simvla",
            "lingbot_va",
            "gr00t",
            "cosmos_policy",
            "vla_jepa",
            "vla0_smol",
        ],
        required=True,
    )
    ap.add_argument("--ckpt", required=True, help="a released .pt, or our trainer's policy/step_* export")
    ap.add_argument("--sigma-shift", type=float, help="fast_wam: 1.0 for optional_idm, 5.0 for uncond")
    ap.add_argument(
        "--base-vlm",
        help="starvla / smolvla / vla0_smol / simvla / gr00t: the base VLM folder of a released checkpoint",
    )
    ap.add_argument("--fast-tokenizer", help="starvla: a released QwenFast run's FAST tokenizer folder")
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--suites", nargs="+", default=["libero_spatial", "libero_object", "libero_goal", "libero_10"])
    ap.add_argument("--task-ids", type=int, nargs="+", help="a subset of every suite's tasks (LIBERO only)")
    ap.add_argument("--libero-plus", action="store_true", help="LIBERO-Plus: its sampled tasks of --suites")
    ap.add_argument("--num-trials", type=int, help="default: 50 (LIBERO-Plus: 1)")
    ap.add_argument("--text-len", type=int, help="image_wam: prompt tokens (default 512, LIBERO-Plus 128)")
    ap.add_argument("--replan-steps", type=int, help="default: REPLAN (ImageWAM's wrapper: 12); vla0 / vla0_smol "
                    "ensemble one action per call, so values > 1 execute 1 anyway")  # fmt: skip
    ap.add_argument("--seed", type=int, help=f"env seed and per-call noise seed (default {SEED})")
    ap.add_argument("--num-steps-wait", type=int, help=f"no-op steps after reset (default {libero.NUM_STEPS_WAIT})")
    ap.add_argument("--max-steps", nargs="+", metavar="SUITE=N", help="max policy steps per suite (default: SUITES)")
    ap.add_argument("--preset", choices=["openpi", "vla0", "lerobot", "simvla", "lingbot", "cosmos"], help="openpi's env side instead of the defaults: seed 7, 10 "
                    "no-op steps, its max steps (not with --seed / --num-steps-wait / --max-steps); vla0: the same, with "
                    "a fresh env every 5 episodes (its launch: one process per task and 5 init states); lerobot: "
                    "LeRobot v0.4.0's (seed 1000 + trial, its reset, 280 / 280 / 300 / 520); simvla: openpi's with "
                    "800 / 800 / 800 / 900; lingbot: LingBot-VA's client (128x128 renders, every step's frames to the "
                    "policy, 5 no-ops, timestep < 800, a fresh env per episode, seeded with 42 unless --seed); cosmos: Cosmos Policy's (env "
                    "seed 0 reseeded every step, 10 no-ops, openpi's max steps; --seed = its sampler noise seed)")  # fmt: skip
    ap.add_argument("--episodes-per-env", type=int, help="a fresh (re-seeded) env every N episodes of a task")
    ap.add_argument("--num-workers", type=int, default=20)
    ap.add_argument("--batch-policy", action="store_true",
                    help="batch every ready observation into one policy call (vla0_smol: the reference evals 50 envs "
                         "per forward; only for policies without per-call noise — NOT fast_wam / image_wam, whose "
                         "flow noise would silently differ)")  # fmt: skip
    ap.add_argument("--sim-env", help="conda env (with sim-python) the simulator workers run in; default: SIM_ENVS")
    return ap


def main() -> None:
    ap = parser()
    args = ap.parse_args()
    if args.model == "fast_wam" and args.sigma_shift is None:
        ap.error("--model fast_wam needs --sigma-shift")
    if args.model == "gr00t":  # its own protocol (openram.eval.gr00t_libero)
        if args.preset or args.libero_plus or any(x is not None for x in (args.replan_steps, args.num_steps_wait,
                                                                         args.max_steps, args.episodes_per_env)):  # fmt: skip
            ap.error("--model gr00t runs GR00T's protocol: only --suites / --task-ids / --num-trials / --seed")
        tasks = [(s, i) for s in args.suites for i in args.task_ids or range(libero.SUITES[s][0])]
        policy, processor, params = load_gr00t(args.ckpt, args.base_vlm)
        result = gr00t_libero.evaluate(policy, processor, tasks=tasks, num_trials=args.num_trials or 10,
                                       seed=0 if args.seed is None else args.seed, run_dir=args.run_dir,
                                       params=params)  # fmt: skip
        print(json.dumps({k: result[k] for k in ("suites", "average", "wall_time_s")}, indent=1))
        return
    args.num_trials = args.num_trials or (1 if args.libero_plus else 50)
    args.sim_env = args.sim_env or SIM_ENVS[args.model] + ("_plus" if args.libero_plus else "")
    os.environ.setdefault("MUJOCO_GL", "egl")  # the simulator workers (which inherit it) render on the GPU
    args.replan_steps = args.replan_steps or REPLAN[args.model]
    explicit = (args.seed, args.num_steps_wait, args.max_steps)
    if args.preset == "lerobot":
        if any(x is not None for x in explicit):
            ap.error("--preset lerobot sets --seed / --num-steps-wait / --max-steps")
        args.seed, args.num_steps_wait = libero.LEROBOT_SEED, libero.LEROBOT_STEPS_WAIT
        args.max_steps = libero.LEROBOT_MAX_STEPS
    elif args.preset == "simvla":
        if any(x is not None for x in explicit):
            ap.error("--preset simvla sets --seed / --num-steps-wait / --max-steps")
        args.seed, args.num_steps_wait = libero.OPENPI_SEED, libero.OPENPI_STEPS_WAIT
        args.max_steps = libero.SIMVLA_MAX_STEPS
    elif args.preset == "lingbot":  # (--seed: another seed than its client's 42, for a repeated eval)
        if args.num_steps_wait is not None or args.max_steps is not None:
            ap.error("--preset lingbot sets --num-steps-wait / --max-steps")
        args.seed = LINGBOT_SEED if args.seed is None else args.seed
        args.num_steps_wait, args.max_steps = LINGBOT_STEPS_WAIT, LINGBOT_MAX_STEPS
        args.episodes_per_env = 1
    elif args.preset == "cosmos":
        if args.model != "cosmos_policy" or args.num_steps_wait is not None or args.max_steps is not None:
            ap.error("--preset cosmos is --model cosmos_policy's; it sets --num-steps-wait / --max-steps")
        args.noise_seed = COSMOS_NOISE_SEED if args.seed is None else args.seed
        args.seed, args.num_steps_wait, args.max_steps = 0, 10, libero.OPENPI_MAX_STEPS
    elif args.preset in ("openpi", "vla0"):
        if any(x is not None for x in explicit):
            ap.error("--preset openpi sets --seed / --num-steps-wait / --max-steps")
        args.seed, args.num_steps_wait = libero.OPENPI_SEED, libero.OPENPI_STEPS_WAIT
        args.max_steps = libero.OPENPI_MAX_STEPS
        args.episodes_per_env = 5 if args.preset == "vla0" else args.episodes_per_env
    else:
        args.seed = SEED if args.seed is None else args.seed
        args.num_steps_wait = libero.NUM_STEPS_WAIT if args.num_steps_wait is None else args.num_steps_wait
        args.max_steps = args.max_steps and {k: int(v) for k, v in (x.split("=") for x in args.max_steps)}
    if args.model == "pi05":
        loaded = load_pi05(args.ckpt)
    elif args.model == "vla0":
        loaded = load_vla0(args.ckpt)
    elif args.model == "starvla":
        loaded = load_starvla(args.ckpt, args.base_vlm, args.fast_tokenizer)
    elif args.model == "vla_jepa":
        loaded = load_vla_jepa(args.ckpt)
    elif args.model == "smolvla":
        loaded = load_smolvla(args.ckpt, args.base_vlm)
    elif args.model == "vla0_smol":
        loaded = load_vla0_smol(args.ckpt, args.base_vlm)
    elif args.model == "simvla":
        loaded = load_simvla(args.ckpt, args.base_vlm)
    elif args.model == "lingbot_va":
        loaded = load_lingbot_va(args.ckpt)
    elif args.model == "cosmos_policy":
        if args.preset != "cosmos":
            ap.error("--model cosmos_policy runs with --preset cosmos")
        loaded = load_cosmos_policy(args.ckpt, args.noise_seed)
    elif args.model == "image_wam":
        load = load_image_wam_trained if Path(args.ckpt).is_dir() else load_image_wam  # our export / released .pt
        loaded = load(args.ckpt, args.text_len or (128 if args.libero_plus else 512))
    elif Path(args.ckpt).is_dir():  # our trainer's export
        loaded = load_fast_wam_trained(args.ckpt, args.sigma_shift)
    else:
        loaded = load_fast_wam(args.ckpt, args.sigma_shift)
    if args.libero_plus:
        categories = {t: c for t, c in libero_plus_tasks().items() if t[0] in args.suites}
        tasks = list(categories)
    else:
        categories = None
        tasks = [(s, i) for s in args.suites for i in args.task_ids or range(libero.SUITES[s][0])]
    result = evaluate(*loaded, args, tasks, categories)
    keys = ("suites", "average", "categories", "category_average", "wall_time_s")
    print(json.dumps({k: result[k] for k in keys if k in result}, indent=1))


if __name__ == "__main__":
    main()
