"""Closed-loop LIBERO parity: a reference eval (FastWAM @7faa711 or ImageWAM @5d4a341, its own functions) vs ours on
the same episodes (`--model`).

Both sides log, per replan: the model image input (sha1 + sum), normalized proprio, raw model actions (normalized) and
the executed env actions; per episode: success and policy steps. `compare` reports the per-episode success / steps
table and, per episode, the first divergence (replan, field, max diff).

`--libero-plus`: LIBERO-Plus (sim envs <env>_plus, scripts/setup_libero_plus.sh), on the first sampled task
(`openram.eval.libero.libero_plus_tasks`, = ImageWAM's run_libero_manager.create_task_file) of each perturbation
category in each suite, one trial each. ImageWAM runs with its LIBERO-Plus wrapper's model overrides
(run_eval_flux2_libero_plus.sh: `model.qwen_context_len` = --text-len, default 128 as there). FastWAM has no
LIBERO-Plus eval; its reference here is its own eval with the one change ImageWAM's fork of it makes for LIBERO-Plus:
init states from `get_task_init_states` (perturbed tasks have no init-state file of their own; `fast_wam_reference`).
On the server, from ~/openram/repo:
  ref  (the reference's env with LIBERO: envs/libero for fast_wam*, envs/imagewam_eval for image_wam):
                        CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. ~/openram/envs/<env>/bin/sim-python \\
                            scripts/parity/libero_closed_loop.py ref --model .. --out ref.pt [--suites ..] [--task-ids ..]
  ours (openram env): CUDA_VISIBLE_DEVICES=3 PYTHONPATH=. python scripts/parity/libero_closed_loop.py ours --out ours.pt [same]
  compare:              python scripts/parity/libero_closed_loop.py compare --a ref*.pt --b ours*.pt
Prefix PYTHONPATH with scripts/parity/no_msaa for deterministic rendering (see its sitecustomize.py).
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

MODELS = os.path.expanduser("~/openram/models")
FAST_WAM = {  # model: released checkpoint, reference task config, sigma_shift (FastWAM README eval commands)
    "fast_wam": ("libero_optional_idm_2cam224", "libero_optional_idm_2cam224_1e-4", 1.0),
    "fast_wam_uncond": ("libero_uncond_2cam224", "libero_uncond_2cam224_1e-4", 5.0),
}
IMAGE_WAM_CKPT = f"{MODELS}/yuyangalin/ImageWAM-FLUX.2-4B-LIBERO/model.pt"
PLUS_CLASSIFICATION = os.path.expanduser(
    "~/openram/third_party/LIBERO-plus/libero/libero/benchmark/task_classification.json"
)


def sha(t: torch.Tensor) -> str:
    return hashlib.sha1(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def plus_categories(args) -> dict[tuple[str, int], str]:
    """LIBERO-Plus: the first sampled task of each category in each suite -> its category."""
    from openram.eval.libero import libero_plus_tasks

    first: dict = {}
    for (suite, i), c in libero_plus_tasks(json.loads(Path(PLUS_CLASSIFICATION).read_text())).items():
        if suite in args.suites:
            first.setdefault((suite, c), ((suite, i), c))
    return dict(sorted(first.values()))


def tasks(args) -> list[tuple[str, int]]:
    if args.libero_plus:
        return list(plus_categories(args))
    return [(s, i) for s in args.suites for i in args.task_ids or range(10)]


def fast_wam_reference(args):
    """FastWAM's eval_single_process up to its task loop -> (eval module, cfg, model, run_task)."""
    from hydra import compose, initialize_config_dir
    from hydra.utils import instantiate

    root = f"{os.environ['OPENRAM_ROOT']}/third_party/FastWAM"
    sys.path[:0] = [root, f"{root}/experiments/libero"]
    from experiments.libero import eval_libero_single as ref
    from fastwam.utils.pytorch_utils import set_global_seed
    from libero.libero import benchmark

    name, task, shift = FAST_WAM[args.model]
    ckpt = f"{MODELS}/yuanty/fastwam/{name}.pt"
    overrides = [
        f"task={task}", f"ckpt={ckpt}", f"EVALUATION.num_trials={args.num_trials}",
        f"EVALUATION.dataset_stats_path={ckpt.replace('.pt', '_dataset_stats.json')}", f"EVALUATION.sigma_shift={shift}",
        f"EVALUATION.replan_steps={args.replan_steps}", f"EVALUATION.output_dir={Path(args.out).with_suffix('')}",
    ]  # fmt: skip
    if args.model == "fast_wam":  # the optional-IDM checkpoint, in its first-frame mode
        overrides.append("+EVALUATION.action_infer_mode=first_frame")
    with initialize_config_dir(config_dir=f"{root}/configs", version_base="1.3"):
        cfg = compose("sim_libero.yaml", overrides=overrides)
    set_global_seed(int(cfg.seed), get_worker_init_fn=False)
    model = instantiate(cfg.model, model_dtype=torch.bfloat16, device="cuda")
    ref._load_model_checkpoint(model, str(cfg.ckpt))
    model = model.to("cuda").eval()
    processor = instantiate(cfg.data.train.processor).eval()
    processor.set_normalizer_from_stats(ref.load_dataset_stats_from_json(str(ref._resolve_dataset_stats_path(cfg))))

    action_horizon = int(cfg.data.train.num_frames) - 1
    input_h, input_w = (int(x) for x in cfg.data.train.video_size)

    def run_task(suite: str, task_id: int) -> None:
        if not args.libero_plus:
            ref._run_task_to_file(
                cfg=cfg, suite_name=suite, task_id=task_id, model=model, processor=processor,
                action_horizon=action_horizon, input_w=input_w, input_h=input_h, model_device="cuda",
                output_root=Path(cfg.EVALUATION.output_dir), worker_id=None,
            )  # fmt: skip
            return
        # LIBERO-Plus: `_run_task_to_file` with its init states loaded as ImageWAM's fork of this eval loads them
        # (`task_suite.get_task_init_states`, eval_libero_single.py:918 there; FastWAM's own path-based torch.load
        # finds no file for perturbed tasks), and without its result file.
        cfg.EVALUATION.task_suite_name, cfg.EVALUATION.task_id = suite, task_id
        out = Path(cfg.EVALUATION.output_dir) / suite
        (out / "videos").mkdir(parents=True, exist_ok=True)
        task_suite = benchmark.get_benchmark_dict()[suite]()
        ref.run_single_task(
            task=task_suite.get_task(task_id), initial_states=task_suite.get_task_init_states(task_id), model=model,
            processor=processor, cfg=cfg, video_dir=out / "videos", predicted_video_dir=out / "predicted_videos",
            action_horizon=action_horizon, input_w=input_w, input_h=input_h, model_device="cuda",
        )  # fmt: skip

    return ref, cfg, model, run_task


def image_wam_reference(args):
    """ImageWAM's eval_single_process with the model / data overrides of its scripts/flux2/run_eval_flux2_libero.sh (the
    documented eval of the released checkpoint; with --libero-plus, of run_eval_flux2_libero_plus.sh), replan steps /
    trials from --replan-steps / --num-trials (the wrappers: 12 / 25, LIBERO-Plus 12 / 1), the renderer of the caller
    (the wrappers: osmesa), and Qwen3 from the local copy -> (eval module, cfg, model, run_task)."""
    from accelerate import PartialState
    from hydra import compose, initialize_config_dir
    from hydra.utils import instantiate

    third_party = f"{os.environ['OPENRAM_ROOT']}/third_party"
    root, flux2 = f"{third_party}/ImageWAM", f"{third_party}/flux2"
    sys.path[:0] = [root, f"{root}/src", f"{flux2}/src", flux2, f"{root}/experiments/libero"]
    from experiments.libero import eval_libero_single as ref
    from imagewam.utils.pytorch_utils import set_global_seed
    from libero.libero import benchmark

    overrides = [
        "task=libero_flux2_klein_4b_base_imagewam", f"ckpt={IMAGE_WAM_CKPT}",
        f"EVALUATION.dataset_stats_path={Path(IMAGE_WAM_CKPT).parent / 'dataset_stats.json'}",
        f"model.flux2_src_path={flux2}",
        f"model.flux2_model_path={MODELS}/black-forest-labs/FLUX.2-klein-base-4B/flux-2-klein-base-4b.safetensors",
        f"model.ae_model_path={MODELS}/black-forest-labs/FLUX.2-dev/ae.safetensors", "model.variant=klein-base-4b",
        f"model.qwen3_model_spec={MODELS}/Qwen/Qwen3-4B", "model.load_text_encoder=true",
        "model.pack_proprio_after_text=true", "EVALUATION.action_horizon=16", f"EVALUATION.replan_steps={args.replan_steps}",
        "model.proprio_dim=8", "data.train.qwen_text_cache_format=qwen3_flux2",
        f"EVALUATION.num_trials={args.num_trials}", f"EVALUATION.output_dir={Path(args.out).with_suffix('')}",
    ]  # fmt: skip
    if args.libero_plus:  # run_eval_flux2_libero_plus.sh (its LoRA override `enabled=false` is the default)
        overrides.append(f"model.qwen_context_len={args.text_len}")
    else:  # run_eval_flux2_libero.sh (the model's qwen_context_len stays 512)
        overrides.append("data.train.qwen_context_len=512")
    with initialize_config_dir(config_dir=f"{root}/configs", version_base="1.3"):
        cfg = compose("sim_libero_omnigen2.yaml", overrides=overrides)
    PartialState().config = cfg
    set_global_seed(int(cfg.seed), get_worker_init_fn=False)
    model = instantiate(ref._resolve_model_cfg(cfg), model_dtype=torch.bfloat16, device="cuda")
    ref._load_model_checkpoint(model, str(cfg.ckpt))
    model = model.to("cuda").eval()
    processor = instantiate(cfg.data.train.processor).eval()
    processor.set_normalizer_from_stats(ref.load_dataset_stats_from_json(str(ref._resolve_dataset_stats_path(cfg))))

    def run_task(suite: str, task_id: int) -> None:  # the body of its task loop
        cfg.EVALUATION.task_suite_name, cfg.EVALUATION.task_id = suite, task_id
        out = Path(cfg.EVALUATION.output_dir) / suite
        (out / "videos").mkdir(parents=True, exist_ok=True)
        task_suite = benchmark.get_benchmark_dict()[suite]()
        ref.run_single_task(
            task=task_suite.get_task(task_id), initial_states=task_suite.get_task_init_states(task_id), model=model,
            processor=processor, cfg=cfg, video_dir=out / "videos", predicted_video_dir=out / "predicted_videos",
            action_horizon=int(cfg.EVALUATION.action_horizon), input_w=int(cfg.data.train.video_size[1]),
            input_h=int(cfg.data.train.video_size[0]), model_device="cuda",
        )  # fmt: skip

    return ref, cfg, model, run_task


def run_ref(args) -> dict:
    """The reference eval, task by task, with logging wrapped around its own functions."""
    ref, cfg, model, run_task = (image_wam_reference if args.model == "image_wam" else fast_wam_reference)(args)
    log: dict = {"replans": [], "episodes": {}, "steps": {}}
    current: dict = {}
    obs_to_input, predict, run_episode = ref._obs_to_model_input, ref._predict_action_chunk, ref.run_single_episode
    infer = model.infer_action

    def logged_obs_to_input(*a, **k):
        x, proprio, imgs = obs_to_input(*a, **k)
        log["replans"].append({"episode": current["episode"], "image_sha": sha(x), "image_sum": x.float().sum().item(),
                               "proprio": proprio.cpu().clone()})  # fmt: skip
        return x, proprio, imgs

    @functools.wraps(infer)  # _predict_action_chunk inspects its signature (action_infer_mode, compile_action_infer)
    def logged_infer(*a, **k):
        out = infer(*a, **k)
        log["replans"][-1]["raw"] = out["action"].float().clone()
        return out

    def logged_predict(*a, **k):
        action, imgs, frames = predict(*a, **k)
        log["replans"][-1]["env"] = np.array(action[: int(cfg.EVALUATION.replan_steps)], dtype=np.float32)
        return action, imgs, frames

    def logged_episode(env, initial_state, task_description, model, processor, cfg, episode_idx, **k):
        current["episode"] = (str(cfg.EVALUATION.task_suite_name), int(cfg.EVALUATION.task_id), episode_idx)
        out = run_episode(env, initial_state, task_description, model, processor, cfg, episode_idx, **k)
        log["episodes"][current["episode"]] = out[0]
        log["steps"][current["episode"]] = len(out[1])  # replay images: one per policy step
        return out

    ref._obs_to_model_input, ref._predict_action_chunk, ref.run_single_episode = (
        logged_obs_to_input, logged_predict, logged_episode,
    )  # fmt: skip
    model.infer_action = logged_infer
    for suite, task_id in tasks(args):
        run_task(suite, task_id)
        n = sum(v for (s, t, _), v in log["episodes"].items() if (s, t) == (suite, task_id))
        print(suite, task_id, n, flush=True)
    return log


def run_ours(args) -> dict:
    from openram.envs.libero import env_action
    from openram.eval import libero
    from scripts.eval_libero import SEED, SIM_ENVS, evaluate, load_fast_wam, load_image_wam

    sim_env = SIM_ENVS["image_wam" if args.model == "image_wam" else "fast_wam"]
    args.sim_env = args.sim_env or sim_env + ("_plus" if args.libero_plus else "")
    if args.model == "image_wam":
        policy, processor, params = load_image_wam(IMAGE_WAM_CKPT, args.text_len)
    else:
        name, _, shift = FAST_WAM[args.model]
        policy, processor, params = load_fast_wam(f"{MODELS}/yuanty/fastwam/{name}.pt", shift)
    log: dict = {"replans": [], "episodes": {}, "steps": {}}

    class Logged:
        def __call__(self, samples, mode):
            out = processor(samples, mode)
            log["replans"].append({"episode": samples[0]["meta.episode"], "image_sha": sha(out["image"]),
                                   "image_sum": out["image"].float().sum().item(), "proprio": out["proprio"].clone()})  # fmt: skip
            return out

        def postprocess_actions(self, actions, samples):
            out = processor.postprocess_actions(actions, samples)
            log["replans"][-1] |= {
                "raw": actions[0].float().cpu(),
                "env": env_action(out[0, : args.replan_steps].cpu().numpy()),
            }
            return out

    run_dir = Path(args.out).with_suffix("")
    categories = plus_categories(args) if args.libero_plus else None
    defaults = {"seed": SEED, "num_steps_wait": libero.NUM_STEPS_WAIT, "max_steps": None, "episodes_per_env": None,
                "preset": None}  # what scripts/eval_libero.py's `main` sets without a preset  # fmt: skip
    evaluate(
        policy,
        Logged(),
        params,
        argparse.Namespace(**defaults | vars(args) | {"run_dir": run_dir}),
        tasks(args),
        categories,
    )
    for line in (run_dir / "metrics.jsonl").read_text().splitlines():
        e = json.loads(line)
        log["episodes"][(e["suite"], e["task_id"], e["trial"])] = e["success"]
        log["steps"][(e["suite"], e["task_id"], e["trial"])] = e["steps"]
    return log


def load(paths: list[str]) -> dict:
    """Shards of one side, merged."""
    log: dict = {"replans": [], "episodes": {}, "steps": {}}
    for p in paths:
        shard = torch.load(p, weights_only=False)
        log["replans"] += shard["replans"]
        log["episodes"] |= shard["episodes"]
        log["steps"] |= shard.get("steps", {})  # older logs have none
    return log


def first_divergence(ra: list[dict], rb: list[dict]) -> tuple[int, str, float] | None:
    """(replan, field, max |a - b|) of the first difference; images compare by sha1 (the value is |sum a - sum b|)."""
    for i, (x, y) in enumerate(zip(ra, rb, strict=False)):
        if x["image_sha"] != y["image_sha"]:
            return i, "image (sum diff)", abs(x["image_sum"] - y["image_sum"])
        for field in ("proprio", "raw", "env"):
            d = float(np.abs(np.asarray(x[field], np.float64) - np.asarray(y[field], np.float64)).max())
            if d > 0:
                return i, field, d
    return None if len(ra) == len(rb) else (min(len(ra), len(rb)), "number of replans", abs(len(ra) - len(rb)))


def compare(a_paths: list[str], b_paths: list[str]) -> None:
    a, b = load(a_paths), load(b_paths)
    common = sorted(set(a["episodes"]) & set(b["episodes"]))
    per: dict = {}
    for name, log in (("a", a), ("b", b)):
        for r in log["replans"]:
            per.setdefault((name, tuple(r["episode"])), []).append(r)
    first = {e: d for e in common if (d := first_divergence(per.get(("a", e), []), per.get(("b", e), [])))}
    same = sum(a["episodes"][e] == b["episodes"][e] for e in common)
    steps = sum(a["steps"].get(e, -1) == b["steps"].get(e, -2) for e in common)
    print(f"{len(common)} common episodes ({len(a['episodes'])} / {len(b['episodes'])}), success identical "
          f"{same}/{len(common)}, steps identical {steps}/{len(common)}, "
          f"trajectory identical {len(common) - len(first)}/{len(common)}")  # fmt: skip
    for e in common:
        print(
            f"  {e}: success {a['episodes'][e]} / {b['episodes'][e]}, steps {a['steps'].get(e)} / {b['steps'].get(e)}"
        )
    fields = [f for _, f, _ in first.values()]
    print("  first divergence by field:", {f: fields.count(f) for f in set(fields)},
          "median replan:", float(np.median([i for i, _, _ in first.values()])) if first else None)  # fmt: skip
    for e, (i, field, d) in sorted(first.items())[:20]:
        print(
            f"  {e}: first divergence at replan {i}, {field} {d:.3g}; success {a['episodes'][e]} / {b['episodes'][e]}"
        )
    for name, log in (("a", a), ("b", b)):
        suites: dict = {}
        for (s, _, _), v in log["episodes"].items():
            suites.setdefault(s, []).append(v)
        print(f"  {name}: " + ", ".join(f"{s} {sum(v)}/{len(v)}" for s, v in sorted(suites.items())))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("side", choices=["ref", "ours", "compare"])
    ap.add_argument("--model", choices=[*FAST_WAM, "image_wam"], default="fast_wam")
    ap.add_argument("--a", nargs="+", help="compare: log shards of one side")
    ap.add_argument("--b", nargs="+", help="compare: log shards of the other side")
    ap.add_argument("--out")
    ap.add_argument("--suites", nargs="+", default=["libero_spatial", "libero_object", "libero_goal", "libero_10"])
    ap.add_argument("--task-ids", type=int, nargs="+")
    ap.add_argument("--libero-plus", action="store_true")
    ap.add_argument("--text-len", type=int, help="image_wam: prompt tokens; default 512 (LIBERO-Plus: 128)")
    ap.add_argument("--num-trials", type=int, help="default: 50 (LIBERO-Plus: 1)")
    ap.add_argument("--replan-steps", type=int, default=10)
    ap.add_argument("--sim-env", help="ours: conda env the simulator workers run in; default: SIM_ENVS")
    ap.add_argument("--num-workers", type=int, default=10)
    args = ap.parse_args()
    if args.side == "compare":
        compare(args.a, args.b)
        return
    args.num_trials = args.num_trials or (1 if args.libero_plus else 50)
    args.text_len = args.text_len or (128 if args.libero_plus else 512)
    log = run_ref(args) if args.side == "ref" else run_ours(args)
    torch.save(log, args.out)


if __name__ == "__main__":
    main()
