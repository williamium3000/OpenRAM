"""LIBERO env adapter parity: actionkit's adapter + FastWAM processor vs the FastWAM reference eval's own functions
(experiments/libero/eval_libero_single.py @7faa711) on the same simulator observations. Two steps, on the server:

1. dump, in the LIBERO env (it has FastWAM and LIBERO, like the reference eval env):
     CUDA_VISIBLE_DEVICES=3 ~/actionkit/envs/libero/bin/sim-python scripts/parity/libero_env.py dump --out <file.pt>
   Runs reference episodes (its env, reset, wait steps, action conversion) with random normalized action chunks and
   stores, per replan: the reference's model inputs (`_obs_to_model_input`), state, resized cameras, denormalized and
   executed actions, and our `canonical_obs` / `env_action`. Then replays the same actions through our `LiberoEnv`
   and stores its observations (same process, so MuJoCo is deterministic).
2. compare, in the actionkit env: python scripts/parity/libero_env.py compare --dump <file.pt>
   Runs our processor (`mode="infer"`, `postprocess_actions`) on our observations and compares everything.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch

from actionkit.envs import libero

TASKS = [(s, i) for s in ("libero_spatial", "libero_object", "libero_goal", "libero_10") for i in range(10)]
TRIALS, CHUNKS, REPLAN = (0, 1), 2, 10
TASK_CONFIG = "libero_optional_idm_2cam224_1e-4"
STATS = os.path.expanduser("~/actionkit/models/yuanty/fastwam/libero_optional_idm_2cam224_dataset_stats.json")


def dump(out: str) -> None:
    from hydra import compose, initialize_config_dir
    from hydra.utils import instantiate

    root = f"{os.environ['AK_ROOT']}/third_party/FastWAM"
    sys.path[:0] = [root, f"{root}/experiments/libero"]
    from experiments.libero import eval_libero_single as ref
    from fastwam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json
    from libero.libero import benchmark, get_libero_path

    with initialize_config_dir(config_dir=f"{root}/configs", version_base="1.3"):
        cfg = compose("sim_libero.yaml", overrides=[f"task={TASK_CONFIG}"])
    processor = instantiate(cfg.data.train.processor).eval()
    processor.set_normalizer_from_stats(load_dataset_stats_from_json(STATS))
    height, width = cfg.data.train.video_size
    rng = np.random.default_rng(0)
    records = []
    for suite, task_id in TASKS:
        task = benchmark.get_benchmark_dict()[suite]().get_task(task_id)
        init_states = torch.load(  # eval_libero_single.py:733
            Path(get_libero_path("init_states")) / task.problem_folder / task.init_states_file, weights_only=False
        )
        # reference episodes: run_single_episode (eval_libero_single.py:464) with random normalized chunks
        env, description = ref.get_libero_env(task, ref.LIBERO_ENV_RESOLUTION, cfg.seed)
        chunks = []
        for trial in TRIALS:
            env.reset()
            obs = env.set_init_state(init_states[trial])
            for _ in range(cfg.EVALUATION.num_steps_wait):
                obs, _, _, _ = env.step(ref.get_libero_dummy_action())
            for _ in range(CHUNKS):
                ours = libero.canonical_obs({k: np.copy(v) for k, v in obs.items()}, (224, 224))
                state = ref._extract_sim_state({k: np.copy(v) for k, v in obs.items()})
                x, proprio, imgs = ref._obs_to_model_input(obs, cfg, processor, width, height, "cuda", torch.bfloat16)
                normalized = torch.from_numpy(rng.uniform(-1.05, 1.05, (32, 7))).to(torch.bfloat16)
                denorm = ref._denormalize_action(normalized, processor)[0]
                action = denorm.copy()  # eval_libero_single.py:444-447, verbatim
                action[..., -1] = action[..., -1] * 2 - 1
                action = ref.invert_gripper_action(action)
                action[..., -1] = np.sign(action[..., -1])
                chunks.append(denorm[:REPLAN])
                records.append({
                    "suite": suite, "task_id": task_id, "trial": trial, "task": description,
                    "ref_image": x.cpu(), "ref_proprio": proprio.cpu(), "ref_state": state,
                    "ref_cameras": [ref._center_crop_resize(imgs[k], 224, 224) for k in ("image", "wrist_image")],
                    "normalized": normalized, "ref_denorm": denorm, "ref_action": action,
                    "ours": ours,
                })  # fmt: skip
                for a in action[:REPLAN].tolist():
                    obs, _, _, _ = env.step(a)
        env.close()
        # the same actions through our env: same construction, seed, reset, init state and wait steps?
        ours_env = libero.LiberoEnv(
            suite, task_id, seed=cfg.seed, image_size=(224, 224), max_steps=10**6,
            num_steps_wait=cfg.EVALUATION.num_steps_wait,
        )  # fmt: skip
        replay = []
        for trial in TRIALS:
            obs = ours_env.reset(trial)
            for i in range(CHUNKS):
                replay.append(obs)
                obs, _, _ = ours_env.step(chunks[trial * CHUNKS + i])
        ours_env.close()
        for r, obs in zip(records[-len(replay) :], replay, strict=True):
            r["ours_env"] = obs
        print(suite, task_id, description, flush=True)
    torch.save(records, out)


def compare(path: str) -> None:
    from actionkit.modeling_utils import randn_tensor
    from actionkit.models.fast_wam.configuration_fast_wam import FastWAMConfig
    from actionkit.models.fast_wam.convert_fast_wam_checkpoint import released_norm_stats
    from actionkit.models.fast_wam.processing_fast_wam import FastWAMProcessor

    models = os.environ["DIFFSYNTH_MODEL_BASE_PATH"]
    tokenizer = f"{models}/Wan-AI/Wan2.1-T2V-1.3B/google/umt5-xxl/tokenizer.json"
    processor = FastWAMProcessor(FastWAMConfig(), released_norm_stats(STATS, "libero"), tokenizer_file=tokenizer)
    diffs: dict[str, list[float]] = {}

    def check(name: str, ours, ref) -> None:  # max |ours - ref| per record
        ours, ref = (torch.as_tensor(np.asarray(x)).float() for x in (ours, ref))
        diffs.setdefault(name, []).append((ours - ref).abs().max().item())

    for r in torch.load(path, weights_only=False):
        ours, replay = r["ours"], r["ours_env"]
        for cam, ref_cam in zip(("image", "wrist_image"), r["ref_cameras"], strict=True):
            check("camera uint8 (ours vs reference PIL resize)", ours[f"observation.images.{cam}"][0], ref_cam)
            check(
                "camera uint8 (our LiberoEnv replay)",
                replay[f"observation.images.{cam}"],
                ours[f"observation.images.{cam}"],
            )
        check("state", ours["observation.state"][0], r["ref_state"])
        check("state (our LiberoEnv replay)", replay["observation.state"], ours["observation.state"])
        sample = {k: torch.from_numpy(v) if isinstance(v, np.ndarray) else v for k, v in ours.items()} | {
            "task": r["task"]
        }
        inputs = processor([sample], mode="infer")
        check("proprio (normalized)", inputs["proprio"], r["ref_proprio"])
        image = inputs["image"]
        assert image.dtype == torch.bfloat16  # FastWAMPolicy's `.to(bf16)` is then a no-op
        check("image (our processor, bf16)", image.float(), r["ref_image"].float())
        check("image bits (our processor)", image.view(torch.int16), r["ref_image"].view(torch.int16))
        denorm = processor.postprocess_actions(r["normalized"][None].cuda(), [sample])[0].cpu().numpy()
        check("denormalized actions", denorm, r["ref_denorm"])
        check("env actions", libero.env_action(denorm), r["ref_action"])
    # noise: ours (randn_tensor, CPU generator) vs the reference's infer_action draw (fastwam.py:1026-1031)
    ours_noise = randn_tensor(
        (1, 32, 7), generator=torch.Generator().manual_seed(42), device="cuda", dtype=torch.bfloat16
    )
    ref_noise = torch.randn((1, 32, 7), generator=torch.Generator(device="cpu").manual_seed(42), device="cpu",
                            dtype=torch.float32).to(device="cuda", dtype=torch.bfloat16)  # fmt: skip
    check("noise (seed 42)", ours_noise.view(torch.int16).cpu(), ref_noise.view(torch.int16).cpu())
    for name, d in diffs.items():
        print(f"{name:50s} max {max(d):.6g} over {len(d)}{'  BIT-EQUAL' if max(d) == 0 else ''}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["dump", "compare"])
    ap.add_argument("--out")
    ap.add_argument("--dump")
    args = ap.parse_args()
    dump(args.out) if args.step == "dump" else compare(args.dump)
