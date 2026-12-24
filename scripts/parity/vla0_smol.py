"""VLA-0-Smol open-loop parity: our port (`openram.models.vla0_smol`) vs lerobot-experiments@8e71efb on the released
`Robot-Learning-Collective/VLA-0-Smol` (docs/models/vla0_smol.md).

Reference (third_party/lerobot-experiments, installed in envs/vla0smol_ref): `VLA0Policy.from_pretrained(ckpt)` with
`vlm_checkpoint` = the local SmolVLM2 folder, its pre / post-processors from the checkpoint (device cuda), the
rollout's `preprocess_observation` of a raw env observation (both 256x256 cameras, uint8; the float64 state), the
task, `generate_actions` (greedy + xgrammar) and `select_action` + unnormalize; TF32 matmuls and cudnn benchmark
as lerobot-eval sets them. Ours: `load_policy` / `load_processor`, the canonical sample, `predict_action`,
`postprocess_actions`. Checks (`torch.equal`): prompt ids, pixel_values, the generated token ids, the normalized
chunk [1, 8, 7], and the executed action [7].
One A100, in envs/vla0smol_ref:
  CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 PYTHONPATH=. ~/openram/envs/vla0smol_ref/bin/python scripts/parity/vla0_smol.py
"""

import dataclasses
import os
import sys
from pathlib import Path

import numpy as np
import torch

OPENRAM = Path(os.path.expanduser("~/openram"))
CKPT = OPENRAM / "models/Robot-Learning-Collective/VLA-0-Smol"
SMOLVLM2 = OPENRAM / "models/HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
TASKS = (
    "pick up the black bowl between the plate and the ramekin and place it on the plate",
    "put the bowl on the plate",
    "open the top drawer and put the bowl inside",
    "LIBERO_With_Underscores_demo",
)


def views(seed: int) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:256, 0:256] / 256.0
    out = []
    for k in range(2):
        base = np.stack([np.sin(6 * x + k + seed), np.cos(5 * y - k), np.sin(4 * (x + y) + seed)], -1)
        out.append(np.clip(127.5 * (base + 1) + rng.normal(0, 20, (256, 256, 3)), 0, 255).astype(np.uint8))
    return out


def observations() -> list[tuple[list[np.ndarray], np.ndarray, str]]:
    rng = np.random.default_rng(0)
    state = lambda: np.concatenate([rng.normal(0, 0.1, 3) + np.array([0, 0, 0.9]), rng.normal(0, 1, 3), [0.02, -0.02]])  # noqa: E731
    return [(views(i), state(), TASKS[i % len(TASKS)]) for i in range(4)]


def reference(obs):
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.envs.utils import preprocess_observation
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.vla0_smol.modeling_vla0_smol import VLA0SmolPolicy

    cfg = PreTrainedConfig.from_pretrained(str(CKPT))
    cfg.vlm_checkpoint, cfg.device = str(SMOLVLM2), "cuda"
    policy = VLA0SmolPolicy.from_pretrained(str(CKPT), config=cfg)
    policy.eval()
    pre, post = make_pre_post_processors(cfg, pretrained_path=str(CKPT),
                                         preprocessor_overrides={"device_processor": {"device": "cuda"}})  # fmt: skip
    model = policy.model
    out = []
    for images, state, task in obs:
        policy.reset()
        batch = preprocess_observation({"pixels": {"image": images[0][None], "image2": images[1][None]},
                                        "agent_pos": state[None]})  # fmt: skip
        batch = pre(batch | {"task": [task]})
        with torch.inference_mode():
            imgs = model.prepare_images(dict(batch))
            tokens, _ = model.create_input_tokens(states=batch["observation.state"], images=imgs,
                                                  lang_text=batch["task"], actions=None)  # fmt: skip
            chunk = model.generate_actions(dict(batch))  # (`predict_action_chunk` raises NotImplementedError)
            policy.reset()
            action = post(policy.select_action(dict(batch)))
        out.append((tokens["input_ids"].cpu(), tokens["pixel_values"].cpu(), chunk.cpu(), action[0].cpu()))
    del policy
    torch.cuda.empty_cache()
    return out


def ours(obs):
    from openram.models.vla0_smol.convert_vla0_smol_checkpoint import load_policy, load_processor

    policy = load_policy(CKPT).to("cuda").eval()
    # the ref side above calls `generate_actions` directly, outside eval_main's autocast
    policy.config = dataclasses.replace(policy.config, amp=False)
    processor = load_processor(CKPT, SMOLVLM2)
    policy.token_texts = processor.token_texts()
    out = []
    for images, state, task in obs:
        sample = {
            "observation.images.image": torch.from_numpy(images[0])[None].to("cuda"),
            "observation.images.image2": torch.from_numpy(images[1])[None].to("cuda"),
            "observation.state": torch.from_numpy(state.astype(np.float32))[None].to("cuda"),
            "task": task,
        }
        inputs = {k: v.to("cuda") for k, v in processor([sample], mode="infer").items()}
        ids = inputs["input_ids"][0][inputs["attention_mask"][0].bool()][None]
        chunk = policy.predict_action(inputs, generator=None).actions
        action = processor.postprocess_actions(chunk, [sample])[0, 0]
        out.append((ids.cpu(), inputs["pixel_values"].cpu(), chunk.cpu(), action.cpu()))
    return out


def main() -> int:
    torch.backends.cudnn.benchmark = True  # lerobot_eval.eval_main
    torch.backends.cuda.matmul.allow_tf32 = True
    obs = observations()
    ref, got = reference(obs), ours(obs)
    ok = True
    names = ("prompt_ids", "pixels", "chunk", "action")
    for i, (r, g) in enumerate(zip(ref, got, strict=True)):
        same = [a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b) for a, b in zip(r, g, strict=True)]
        ok &= all(same)
        diffs = [f"{n} {'identical' if s else 'DIFFERENT'}"
                 + ("" if s else f" (shape {tuple(a.shape)} vs {tuple(b.shape)}, max |d| "
                    + (f"{(a.float() - b.float()).abs().max():.3e})" if a.shape == b.shape else "n/a)"))
                 for n, s, a, b in zip(names, same, r, g, strict=True)]  # fmt: skip
        print(f"obs {i}: " + ", ".join(diffs), flush=True)
    print("PARITY_PASS" if ok else "PARITY_FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
