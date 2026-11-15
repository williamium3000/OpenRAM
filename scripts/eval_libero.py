"""Evaluate a released FastWAM or ImageWAM LIBERO checkpoint through actionkit (policy, processor, LIBERO env adapter)
under the reference evals' protocol (both forks of eval_libero_single.py and their configs/sim_libero.yaml: seed 42,
replan every 10 actions, 50 trials per task, one observation per policy call; ImageWAM's documented wrapper
scripts/flux2/run_eval_flux2_libero.sh overrides these to 12 / 25 and renders with osmesa). Model-specific, in the loaders: FastWAM compiles the reference's regions
(`compile_action_infer: true`) and runs first-frame mode with an explicit `sigma_shift`; ImageWAM runs eager with its
configured shift. Run from ~/actionkit/repo with env.sh sourced:
  CUDA_VISIBLE_DEVICES=0 python scripts/eval_libero.py --model fast_wam --sigma-shift 1.0 \
      --ckpt ~/actionkit/models/yuanty/fastwam/libero_optional_idm_2cam224.pt --run-dir ~/actionkit/runs/<exp>
  CUDA_VISIBLE_DEVICES=0 python scripts/eval_libero.py --model image_wam \
      --ckpt ~/actionkit/models/yuyangalin/ImageWAM-FLUX.2-4B-LIBERO/model.pt --run-dir ~/actionkit/runs/<exp>
`--libero-plus` evaluates on LIBERO-Plus instead, as ImageWAM's scripts/flux2/run_eval_flux2_libero_plus.sh: its 20%
task sample, one trial per task (FastWAM keeps its own replan 10; ImageWAM's wrapper: --replan-steps 12), in the sim
env `<SIM_ENVS>_plus` (scripts/setup_libero_plus.sh), with per-category results. ImageWAM's LIBERO-Plus wrapper also
sets `model.qwen_context_len=128` (the released 4B config and the LIBERO wrapper: 512), so --text-len defaults to 128
there; no LIBERO-Plus prompt exceeds 81 tokens, so this only changes the padded length (docs/models/image_wam.md).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
from pathlib import Path

import torch

from actionkit.eval import libero
from actionkit.models.backbone.wan.vae import WanVAE
from actionkit.models.fast_wam.configuration_fast_wam import FastWAMConfig
from actionkit.models.fast_wam.convert_fast_wam_checkpoint import released_norm_stats, released_policy_state_dict
from actionkit.models.fast_wam.modeling_fast_wam import FastWAMCore, FastWAMPolicy, mot_layer
from actionkit.models.fast_wam.processing_fast_wam import FastWAMProcessor
from actionkit.models.image_wam.configuration_image_wam import ImageWAMConfig
from actionkit.models.image_wam.convert_image_wam_checkpoint import released_norm_stats as image_wam_norm_stats
from actionkit.models.image_wam.convert_image_wam_checkpoint import released_policy_state_dict as image_wam_state_dict
from actionkit.models.image_wam.modeling_image_wam import ImageWAMPolicy
from actionkit.models.image_wam.processing_image_wam import ImageWAMProcessor

SEED = 42  # both references: configs/train.yaml `seed`
# Simulator env per model: each reference's own (numpy / scipy versions change MuJoCo results on AVX-512 CPUs).
# envs/libero is FastWAM's pins (scripts/setup_libero.sh); envs/imagewam_eval is ImageWAM's (setup_imagewam_eval.sh).
SIM_ENVS = {"fast_wam": "libero", "image_wam": "imagewam_eval"}  # LIBERO-Plus: the same + "_plus"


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

    # Copied from actionkit.models.fast_wam.modeling_fast_wam.FastWAMCore.prefill_video, with the layers compiled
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


def libero_plus_tasks() -> dict[tuple[str, int], str]:
    path = f"{os.environ['AK_ROOT']}/third_party/LIBERO-plus/libero/libero/benchmark/task_classification.json"
    return libero.libero_plus_tasks(json.loads(Path(path).read_text()))


def evaluate(policy, processor, params: dict, args: argparse.Namespace, tasks: list, categories: dict | None) -> dict:
    return libero.evaluate(
        policy, processor, tasks=tasks,
        num_trials=args.num_trials, seed=SEED, replan_steps=args.replan_steps, image_size=policy.config.image_size,
        num_workers=args.num_workers, python=f"{os.environ['AK_ROOT']}/envs/{args.sim_env}/bin/sim-python",
        run_dir=args.run_dir, params=params | {"libero_plus": categories is not None}, categories=categories,
    )  # fmt: skip


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["fast_wam", "image_wam"], required=True)
    ap.add_argument("--ckpt", required=True, help="a released .pt, or (fast_wam) our trainer's policy/step_* export")
    ap.add_argument("--sigma-shift", type=float, help="fast_wam: 1.0 for optional_idm, 5.0 for uncond")
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--suites", nargs="+", default=["libero_spatial", "libero_object", "libero_goal", "libero_10"])
    ap.add_argument("--task-ids", type=int, nargs="+", help="a subset of every suite's tasks (LIBERO only)")
    ap.add_argument("--libero-plus", action="store_true", help="LIBERO-Plus: its sampled tasks of --suites")
    ap.add_argument("--num-trials", type=int, help="default: 50 (LIBERO-Plus: 1)")
    ap.add_argument("--text-len", type=int, help="image_wam: prompt tokens (default 512, LIBERO-Plus 128)")
    ap.add_argument("--replan-steps", type=int, default=10, help="configs/sim_libero.yaml (ImageWAM's wrapper: 12)")
    ap.add_argument("--num-workers", type=int, default=20)
    ap.add_argument("--sim-env", help="conda env (with sim-python) the simulator workers run in; default: SIM_ENVS")
    return ap


def main() -> None:
    ap = parser()
    args = ap.parse_args()
    if args.model == "fast_wam" and args.sigma_shift is None:
        ap.error("--model fast_wam needs --sigma-shift")
    args.num_trials = args.num_trials or (1 if args.libero_plus else 50)
    args.sim_env = args.sim_env or SIM_ENVS[args.model] + ("_plus" if args.libero_plus else "")
    if args.model == "image_wam":
        loaded = load_image_wam(args.ckpt, args.text_len or (128 if args.libero_plus else 512))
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
