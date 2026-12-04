"""SmolVLA open-loop parity: our port (`openram.models.smolvla`) vs lerobot v0.4.0 as `lerobot-eval` runs it, on the
released `HuggingFaceVLA/smolvla_libero` (docs/models/smolvla.md).

Reference (third_party/lerobot/f25ac02, installed in envs/smolvla_ref): `SmolVLAPolicy.from_pretrained(ckpt)` with
`vlm_model_name` = the local SmolVLM2 folder, its pre / post-processors from the checkpoint (device cuda), the rollout's
`preprocess_observation` of a raw env observation (both 256x256 cameras, rotated, uint8; the float64 state), the task,
`select_action(batch, noise=...)` with `n_action_steps 1`; TF32 matmuls and cudnn benchmark as lerobot-eval sets them.
Noise: a CPU `torch.Generator(seed)` draw [1, 50, 32] on both sides (the reference's own is `torch.normal` on CUDA).
Ours: `load_policy` / `load_processor`, the canonical sample, `predict_action(generator=...)`, `postprocess_actions`.
Checks (`torch.equal`): the prefix embeddings, the whole normalized chunk [1, 50, 7], and the executed action [7].
One A100, in envs/smolvla_ref:
  CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 PYTHONPATH=. ~/openram/envs/smolvla_ref/bin/python scripts/parity/smolvla.py
"""

import os
import sys
from pathlib import Path

import numpy as np
import torch

OPENRAM = Path(os.path.expanduser("~/openram"))
CKPT = OPENRAM / "models/HuggingFaceVLA/smolvla_libero"
SMOLVLM2 = OPENRAM / "models/HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
TASKS = (
    "pick up the black bowl between the plate and the ramekin and place it on the plate",
    "put the bowl on the plate",
    "open the top drawer and put the bowl inside",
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


def noise(seed: int) -> torch.Tensor:
    return torch.randn((1, 50, 32), generator=torch.Generator().manual_seed(seed)).to("cuda")


def reference(obs):
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.envs.utils import preprocess_observation
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    cfg = PreTrainedConfig.from_pretrained(str(CKPT))
    cfg.vlm_model_name, cfg.device = str(SMOLVLM2), "cuda"
    policy = SmolVLAPolicy.from_pretrained(str(CKPT), config=cfg)
    overrides = {"device_processor": {"device": "cuda"}, "tokenizer_processor": {"tokenizer_name": str(SMOLVLM2)}}
    pre, post = make_pre_post_processors(cfg, pretrained_path=str(CKPT), preprocessor_overrides=overrides)
    out = []
    for i, (images, state, task) in enumerate(obs):
        policy.reset()
        batch = preprocess_observation({"pixels": {"image": images[0][None], "image2": images[1][None]},
                                        "agent_pos": state[None]})  # fmt: skip
        batch = pre(batch | {"task": [task]})
        with torch.inference_mode():
            prefix = policy.model.embed_prefix(*policy.prepare_images(batch), batch["observation.language.tokens"],
                                               batch["observation.language.attention_mask"],
                                               policy.prepare_state(batch))[0]  # fmt: skip
            chunk = policy.predict_action_chunk(dict(batch), noise=noise(i))
            policy.reset()
            action = post(policy.select_action(dict(batch), noise=noise(i)))
        out.append((prefix.cpu(), chunk.cpu(), action[0].cpu()))
    del policy
    torch.cuda.empty_cache()
    return out


def ours(obs):
    from openram.models.smolvla.convert_smolvla_checkpoint import load_policy, load_processor

    policy = load_policy(CKPT).to("cuda").eval()
    processor = load_processor(CKPT, SMOLVLM2)
    out = []
    for i, (images, state, task) in enumerate(obs):
        sample = {
            "observation.images.image": torch.from_numpy(images[0])[None],
            "observation.images.wrist_image": torch.from_numpy(images[1])[None],
            "observation.state": torch.from_numpy(state.astype(np.float32))[None],
            "task": task,
        }
        inputs = {k: v.to("cuda") for k, v in processor([sample], mode="infer").items()}
        with torch.no_grad():
            prefix = policy.embed_prefix(inputs)[0]
        chunk = policy.predict_action(inputs, generator=torch.Generator().manual_seed(i)).actions
        action = processor.postprocess_actions(chunk, [sample])[0, 0]
        out.append((prefix.cpu(), chunk.cpu(), action))
    return out


def main() -> int:
    torch.backends.cudnn.benchmark = True  # lerobot_eval.eval_main
    torch.backends.cuda.matmul.allow_tf32 = True
    obs = observations()
    ref, got = reference(obs), ours(obs)
    ok = True
    for i, (r, g) in enumerate(zip(ref, got, strict=True)):
        same = [a.dtype == b.dtype and torch.equal(a, b) for a, b in zip(r, g, strict=True)]
        ok &= all(same)
        diffs = [f"{n} {'identical' if s else 'DIFFERENT'} (max |d| {(a.float() - b.float()).abs().max():.3e})"
                 for n, s, a, b in zip(("prefix", "chunk", "action"), same, r, g, strict=True)]  # fmt: skip
        print(f"obs {i}: " + ", ".join(diffs))
    print("PARITY_PASS" if ok else "PARITY_FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
