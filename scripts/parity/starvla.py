"""StarVLA QwenOFT parity: our port (`openram.models.starvla`) vs the reference as its LIBERO eval runs it, on the
released `StarVLA/Qwen3-VL-OFT-LIBERO-4in1` (docs/models/starvla.md).

Reference (starVLA @ f18fbc2, imported from third_party/starVLA/f18fbc2 with that directory as the working directory,
as its server): `baseframework.from_pretrained(ckpt)`, `.to(torch.bfloat16)`, `.to("cuda").eval()` (server_policy.py
with --use_bf16); the client resizes each 256x256 view to 224 with cv2 INTER_AREA and calls
`predict_action(examples=[{"image": [agentview, wrist], "lang": task}])` (one observation per call); the client then
un-normalizes (`ModelClient.unnormalize_actions` + the float32 casts of eval_libero.py).
Ours: `load_policy` + `.to(torch.bfloat16)` (the same cast, RoPE inv_freq included), the processor on canonical samples
with the 256x256 views, `predict_action`, `postprocess_actions`.
Checks (`torch.equal` / `np.array_equal`): the normalized chunk [1, 8, 7] and the canonical actions, over a few
LIBERO-like observations and tasks. One A100 (~25 GB), in envs/starvla_parity:
  CUDA_VISIBLE_DEVICES=7 HF_HUB_OFFLINE=1 PYTHONPATH=. ~/openram/envs/starvla_parity/bin/python scripts/parity/starvla.py
"""

import gc
import os
import sys
from pathlib import Path

import numpy as np
import torch

OPENRAM = Path(os.path.expanduser("~/openram"))
REF = OPENRAM / "third_party/starVLA/f18fbc2"
RUN = OPENRAM / "models/StarVLA/Qwen3-VL-OFT-LIBERO-4in1"
BASE = OPENRAM / "models/Qwen/Qwen3-VL-4B-Instruct"
TASKS = (
    "pick up the black bowl between the plate and the ramekin and place it on the plate",
    "put the bowl on the plate",
    "open the top drawer and put the bowl inside",
)


def views(seed: int) -> list[np.ndarray]:
    """Two 256x256 uint8 views (agentview-like, wrist-like): smooth structure plus noise."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:256, 0:256] / 256.0
    out = []
    for k in range(2):
        base = np.stack([np.sin(6 * x + k + seed), np.cos(5 * y - k), np.sin(4 * (x + y) + seed)], -1)
        out.append(np.clip(127.5 * (base + 1) + rng.normal(0, 20, (256, 256, 3)), 0, 255).astype(np.uint8))
    return out


def reference(observations: list[tuple[list[np.ndarray], str]]) -> list[tuple[np.ndarray, np.ndarray]]:
    import cv2

    cwd = os.getcwd()
    os.chdir(REF)
    sys.path.insert(0, str(REF))
    from examples.LIBERO.eval_files.model2libero_interface import ModelClient
    from starVLA.model.framework.base_framework import baseframework
    from starVLA.model.tools import read_mode_config

    ckpt = next((RUN / "checkpoints").glob("steps_*_pytorch_model.pt"))
    vla = baseframework.from_pretrained(str(ckpt)).to(torch.bfloat16).to("cuda").eval()
    _, norm_stats = read_mode_config(ckpt)
    stats = next(iter(norm_stats.values()))["action"]
    out = []
    for images, task in observations:
        images = [cv2.resize(im, (224, 224), interpolation=cv2.INTER_AREA) for im in images]
        normalized = vla.predict_action(examples=[{"image": images, "lang": task}])["normalized_actions"]
        raw = ModelClient.unnormalize_actions(normalized_actions=normalized[0].copy(), action_norm_stats=stats)
        out.append((normalized, raw.astype(np.float32)))  # eval_libero.py: np.asarray(..., dtype=np.float32)
    del vla
    gc.collect()
    torch.cuda.empty_cache()
    os.chdir(cwd)
    return out


def ours(observations: list[tuple[list[np.ndarray], str]]) -> list[tuple[np.ndarray, np.ndarray]]:
    from openram.models.starvla.convert_starvla_checkpoint import load_policy, load_processor

    policy = load_policy(RUN, BASE).to(torch.bfloat16).to("cuda").eval()
    processor = load_processor(RUN, BASE)
    out = []
    for images, task in observations:
        sample = {
            "observation.images.image": torch.from_numpy(images[0])[None],
            "observation.images.wrist_image": torch.from_numpy(images[1])[None],
            "task": task,
        }
        inputs = {k: v.to("cuda") for k, v in processor([sample], mode="infer").items()}
        actions = policy.predict_action(inputs).actions
        canonical = processor.postprocess_actions(actions, [sample])[0].numpy()
        out.append((actions.cpu().numpy(), canonical))
    return out


def main() -> int:
    observations = [(views(i), TASKS[i % len(TASKS)]) for i in range(4)]
    ref, got = reference(observations), ours(observations)
    ok = True
    for i, ((rn, rr), (gn, gc_)) in enumerate(zip(ref, got, strict=True)):
        # the client's gripper output (0 / 1 before its binarization) = our canonical gripper
        same_n = rn.dtype == gn.dtype and np.array_equal(rn, gn)
        same_a = np.array_equal(rr, gc_)
        ok &= same_n and same_a
        print(f"obs {i}: normalized {'identical' if same_n else 'DIFFERENT'} (max |d| {np.abs(rn - gn).max():.3e}), "
              f"actions {'identical' if same_a else 'DIFFERENT'} (max |d| {np.abs(rr - gc_).max():.3e})")  # fmt: skip
    print("PARITY_PASS" if ok else "PARITY_FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
