"""StarVLA QwenOFT parity: our port (`openram.models.starvla`) vs the reference as its LIBERO eval runs it, on the
released `StarVLA/Qwen3-VL-OFT-LIBERO-4in1` (docs/models/starvla.md).

Reference (starVLA @ STARVLA_REF, default f18fbc2, imported from third_party/starVLA/<commit> with that directory as
the working directory, as its server; the client side always f18fbc2's, see `client_side`): `baseframework.from_pretrained(ckpt)`, `.to(torch.bfloat16)`, `.to("cuda").eval()` (server_policy.py
with --use_bf16); the client resizes each 256x256 view to 224 with cv2 INTER_AREA and calls
`predict_action(examples=[{"image": [agentview, wrist], "lang": task}])` (one observation per call); the client then
un-normalizes (`ModelClient.unnormalize_actions` + the float32 casts of eval_libero.py).
Ours: `load_policy` + `.to(torch.bfloat16)` (the same cast, RoPE inv_freq included), the processor on canonical samples
with the 256x256 views, `predict_action`, `postprocess_actions`.
Checks (`torch.equal` / `np.array_equal`): the normalized chunk [1, 8, 7] and the canonical actions, over a few
LIBERO-like observations and tasks; flow heads (QwenGR00T) draw their noise from the default CUDA generator, seeded
alike on both sides before each call. One A100 (~25 GB), in envs/starvla_parity:
  CUDA_VISIBLE_DEVICES=7 HF_HUB_OFFLINE=1 PYTHONPATH=. ~/openram/envs/starvla_parity/bin/python scripts/parity/starvla.py
Another released run: STARVLA_RUN=Qwen2.5-VL-OFT-LIBERO-4in1 STARVLA_REF=2318d9d STARVLA_BASE=Qwen2.5-VL-3B-Instruct.
"""

import gc
import inspect
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

OPENRAM = Path(os.path.expanduser("~/openram"))
# the released run, the starVLA commit before its upload, its base VLM (docs/models/starvla.md)
REF = OPENRAM / "third_party/starVLA" / os.environ.get("STARVLA_REF", "f18fbc2")
RUN = OPENRAM / "models/StarVLA" / os.environ.get("STARVLA_RUN", "Qwen3-VL-OFT-LIBERO-4in1")
BASE = OPENRAM / "models/Qwen" / os.environ.get("STARVLA_BASE", "Qwen3-VL-4B-Instruct")
CLIENT = OPENRAM / "third_party/starVLA/f18fbc2"  # every run's LIBERO client / server tooling (see `client_side`)


def purge(*packages: str) -> None:
    """Forget the imported modules of these top-level packages (the starVLA checkouts share package names)."""
    for name in [n for n in sys.modules if n.split(".")[0] in packages]:
        del sys.modules[name]


def client_side() -> Any:
    """f18fbc2's LIBERO client module (`ModelClient`: min / max un-normalization; 2318d9d's client used q01 / q99
    against min_max training targets, docs/models/starvla.md), imported before REF's framework."""
    sys.path.insert(0, str(CLIENT))
    from examples.LIBERO.eval_files import model2libero_interface

    sys.path.remove(str(CLIENT))
    purge("starVLA", "examples", "deployment")
    return model2libero_interface


def reference_predict(vla: Any, images: list, lang: str) -> dict:
    """REF's `predict_action` for one observation, in either signature: f18fbc2 `examples=[{"image", "lang"}]`;
    2318d9d `batch_images` / `instructions`, given the PIL images f18fbc2's `to_pil_preserve` makes of the arrays."""
    from PIL import Image

    if "examples" in inspect.signature(vla.predict_action).parameters:
        return vla.predict_action(examples=[{"image": images, "lang": lang}])
    pil = [im if isinstance(im, Image.Image) else Image.fromarray(np.asarray(im)) for im in images]
    return vla.predict_action(batch_images=[pil], instructions=[lang])


SEED = 7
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

    client = client_side()
    cwd = os.getcwd()
    os.chdir(REF)
    sys.path.insert(0, str(REF))
    from starVLA.model.framework.base_framework import baseframework

    ckpt = next((RUN / "checkpoints").glob("steps_*_pytorch_model.pt"))
    vla = baseframework.from_pretrained(str(ckpt)).to(torch.bfloat16).to("cuda").eval()
    _, norm_stats = client.read_mode_config(ckpt)
    stats = next(iter(norm_stats.values()))["action"]
    out = []
    for images, task in observations:
        images = [cv2.resize(im, (224, 224), interpolation=cv2.INTER_AREA) for im in images]
        torch.cuda.manual_seed(SEED)  # the flow heads' noise: the default CUDA generator (none drawn by QwenOFT)
        normalized = reference_predict(vla, images, task)["normalized_actions"]
        raw = client.ModelClient.unnormalize_actions(normalized_actions=normalized[0].copy(), action_norm_stats=stats)
        out.append((normalized, raw.astype(np.float32)))  # eval_libero.py: np.asarray(..., dtype=np.float32)
    del vla
    gc.collect()
    torch.cuda.empty_cache()
    os.chdir(cwd)
    return out


def ours(observations: list[tuple[list[np.ndarray], str]]) -> list[tuple[np.ndarray, np.ndarray]]:
    from openram.models.starvla.convert_starvla_checkpoint import load_policy, load_processor

    policy = load_policy(RUN, BASE).to(torch.bfloat16).to("cuda").eval()
    processor = load_processor(RUN, BASE, OPENRAM / "models/physical-intelligence/fast")  # (FAST: QwenFast)
    out = []
    for images, task in observations:
        sample = {
            "observation.images.image": torch.from_numpy(images[0])[None],
            "observation.images.wrist_image": torch.from_numpy(images[1])[None],
            "task": task,
        }
        inputs = {k: v.to("cuda") for k, v in processor([sample], mode="infer").items()}
        torch.cuda.manual_seed(SEED)
        actions = policy.predict_action(inputs).actions  # no generator: the default CUDA one, as the reference
        canonical = processor.postprocess_actions(actions, [sample])[0].numpy()
        # QwenFast: model-space actions = the generated ids; the chunk is their decoding (float64, as theirs)
        normalized = processor.decode_fast(actions) if policy.config.head == "fast" else actions.cpu().numpy()
        out.append((normalized, canonical))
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
