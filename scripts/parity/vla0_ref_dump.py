"""VLA-0 reference fixtures: the authors' own LIBERO eval (`roboverse.evals.libero.eval.eval_run` with their
`QwenActor`, released `ankgoyal/vla0-libero`), instrumented without changing what it computes.

Settings: the README's (`action_horizon 1`, `ensemble_prediction 8`, greedy), eager (no `torch.compile`), and MSAA off
(run with PYTHONPATH=scripts/parity/no_msaa): the setting in which the reference reproduces itself byte for byte
(docs/models/vla0.md, smoke run). Each <suite>:<task_id> runs its episodes 0..n-1 like one process of their
`--task_id_count 10` launch: `np.random.seed(7)`, a fresh env seeded 7, the episodes in order.

Per episode, `<out>/<suite>_<task_id>_<episode>.pt` = {"task", "instruction", "success", "steps", "calls": [...]}; per
policy call: sha1 of the raw agentview / wrist renders (the env's obs, before any flip), of `pixel_values`, and per
decoding step of the raw last-position logits (float32, as `generate` sees them) and of the scores after the repetition
penalty (= what the allow-list processor receives); `input_ids`, `image_grid_thw`, the generated ids, the text, the parsed
chunk `out_ori_act` [8, 7]; per episode every env action sent (10 settle no-ops, then one per call: after
ensembling and the gripper binarization). With --full
(episodes listed as suite:task_id:episode), also the raw renders and `pixel_values` of every call, and the full logits /
scores of decoding steps 0-3 (+ the last step's scores) of the first 2 calls.
Run in envs/vla0_ref from the vla0 checkout (its relative config paths and the `Qwen` link):
  cd ~/openram/third_party/vla0 && CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$HOME/openram/repo/scripts/parity/no_msaa \\
    ~/openram/envs/vla0_ref/bin/sim-python ~/openram/repo/scripts/parity/vla0_ref_dump.py --out DIR \\
    --tasks libero_spatial:0 libero_10:1 --episodes 5 --full libero_spatial:0:0
"""

import argparse
import hashlib
import os
import time
from pathlib import Path

import numpy as np
import torch

CKPT = os.path.expanduser("~/openram/models/ankgoyal/vla0-libero/model_last.pth")


def sha(x) -> str:
    a = x.detach().cpu().contiguous().view(torch.uint8).numpy() if torch.is_tensor(x) else np.ascontiguousarray(x)
    return hashlib.sha1(a.tobytes()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--tasks", nargs="+", required=True, help="suite:task_id")
    p.add_argument("--episodes", type=int, default=5)
    p.add_argument("--full", nargs="*", default=[], help="suite:task_id:episode with full tensors")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    from libero.libero import benchmark
    from roboverse.evals.libero import eval as E
    from roboverse.main import get_cfg
    from rv_train.train import get_pretrained_model

    model, cfg = get_pretrained_model(CKPT, 0, torch_compile=False)
    model.eval()
    rv_cfg = get_cfg(cfg.DATALOADER.ROBOVERSE.cfg_path, cfg.DATALOADER.ROBOVERSE.cfg_opts)
    hf = model.model  # Qwen2_5_VLForConditionalGeneration
    rec: dict = {}

    # ---- hooks (record only) -----------------------------------------------------------------------------------------
    orig_inputs = model.get_qwen_inputs

    def get_qwen_inputs(*a, **kw):
        model_inputs, examples = orig_inputs(*a, **kw)
        rec["call"].update(
            input_ids=model_inputs["input_ids"].cpu(),
            image_grid_thw=model_inputs["image_grid_thw"].cpu(),
            pixel_values_sha=sha(model_inputs["pixel_values"]),
        )
        if rec["full"]:
            rec["call"]["pixel_values"] = model_inputs["pixel_values"].cpu()
        return model_inputs, examples

    model.get_qwen_inputs = get_qwen_inputs

    def logits_hook(_module, _inputs, output):
        row = output.logits[:, -1, :].float()
        c = rec["call"]
        c["logits_sha"].append(sha(row))
        if c["keep"] and len(c["logits_sha"]) <= 4:
            c["logits"].append(row.cpu())

    hf.register_forward_hook(logits_hook)

    orig_generate = hf.generate

    def generate(**kw):
        ids = orig_generate(**kw)
        rec["call"]["generated_ids"] = ids[0, kw["input_ids"].shape[1] :].cpu()
        return ids

    hf.generate = generate
    allow = model.logits_processor

    def logits_processor(input_ids, scores):
        c = rec["call"]
        c["scores_sha"].append(sha(scores))
        if c["keep"] and len(c["scores_sha"]) <= 4:
            c["scores"].append(scores.cpu())
        c["last_scores"] = scores.cpu() if c["keep"] else None
        return allow(input_ids, scores)

    model.logits_processor = logits_processor

    def model_act(**obs):
        with torch.no_grad():
            o = model(**obs, generate_temperature=0.0, get_loss=False, get_action=True)
        c = rec["call"]
        c.update(text=o["pred_action_txt"][0], out_ori_act=o["out_ori_act"][0].clone())
        return o

    orig_obs = E.libero_to_rv_obs

    def libero_to_rv_obs(obs, instr, cfg_):
        n = len(rec["calls"])
        c = {"agentview_sha": sha(obs["agentview_image"]), "wrist_sha": sha(obs["robot0_eye_in_hand_image"]),
             "logits_sha": [], "scores_sha": [], "logits": [], "scores": [], "keep": rec["full"] and n < 2}  # fmt: skip
        if rec["full"]:
            c |= {"agentview": obs["agentview_image"].copy(), "wrist": obs["robot0_eye_in_hand_image"].copy()}
        rec["calls"].append(c)
        rec["call"] = c
        return orig_obs(obs, instr, cfg_)

    E.libero_to_rv_obs = libero_to_rv_obs

    class Env:  # records the executed actions
        def __init__(self, env):
            self.env = env

        def __getattr__(self, name):
            return getattr(self.env, name)

        def step(self, action):
            rec["env_actions"].append(list(action))  # 10 settle no-ops, then one per policy call
            return self.env.step(action)

    # ---- episodes ------------------------------------------------------------------------------------------------------
    for t in args.tasks:
        suite, task_id = t.split(":")
        task = benchmark.get_benchmark_dict()[suite]().get_task(int(task_id))
        np.random.seed(7)  # eval(): np.random.seed(seed), then the env with env.seed(seed)
        env, init_states, max_steps, instr = E.init_libero_env(
            verse_config=rv_cfg, task_name=task.name, seed=7, act_space="original", task_suite_name=suite
        )
        env = Env(env)
        for i in range(args.episodes):
            rec.update(calls=[], env_actions=[], full=f"{suite}:{task_id}:{i}" in args.full)
            start = time.time()
            success, frames = E.eval_run(
                env=env, model=model_act, cfg=rv_cfg, language_instruction=instr, init_state=init_states[i],
                max_steps=max_steps, frame_skip=10, action_horizon=1, log_file_name="", save_all_data=False,
                ensemble_prediction=8, ensemble_version=1, ensemble_2_weight=0.5,
            )  # fmt: skip
            for c in rec["calls"]:
                c.pop("keep")
                if c.get("last_scores") is None:
                    c.pop("last_scores", None)
            torch.save(
                {"suite": suite, "task_id": int(task_id), "task": task.name, "episode": i, "instruction": instr,
                 "success": bool(success), "steps": len(frames), "seconds": time.time() - start,
                 "calls": rec["calls"], "env_actions": rec["env_actions"]},
                out / f"{suite}_{task_id}_{i}.pt",
            )  # fmt: skip
            print(
                f"{suite} {task_id} {i} success={success} steps={len(frames)} {time.time() - start:.0f}s", flush=True
            )
        env.close()
    print("DUMP_DONE", flush=True)


if __name__ == "__main__":
    main()
