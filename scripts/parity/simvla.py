"""SimVLA open-loop parity: our port (`openram.models.simvla`) vs the reference as its LIBERO server runs it, on the
released `YuankaiLuo/SimVLA-LIBERO` (docs/models/simvla.md).

Reference (LUOyk1999/SimVLA @32700d0, third_party/SimVLA/32700d0): its server's `load_model` (`SmolVLMVLA.from_pretrained`
with the local SmolVLM folder, `.to("cuda").eval()`, float32; the norm stats of its repo) and `infer(observation)` (the 224x224 frames the client
sends, the 8-dim state, the prompt) with the noise `generate_actions` draws replaced by a CPU `torch.Generator(seed)`
draw (its `torch.randn(..., device="cuda")` is unseeded). Ours: `load_policy` / `load_processor`, the same frames as
canonical samples, `predict_action(generator=torch.Generator().manual_seed(seed))`, `postprocess_actions`.
Checks (`torch.equal`): the VLM features [1, 122, 960] and the actions [10, 7] float32, over a few observations.
One A100, in envs/simvla_ref:
  CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 PYTHONPATH=. ~/openram/envs/simvla_ref/bin/python scripts/parity/simvla.py
"""

import os
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

OPENRAM = Path(os.path.expanduser("~/openram"))
REF = OPENRAM / "third_party/SimVLA/32700d0"
CKPT = OPENRAM / "models/YuankaiLuo/SimVLA-LIBERO"
SMOLVLM = OPENRAM / "models/HuggingFaceTB/SmolVLM-500M-Instruct"
NORM = REF / "norm_stats/libero_norm.json"
TASKS = (
    "pick up the black bowl between the plate and the ramekin and place it on the plate",
    "put the bowl on the plate",
    "open the top drawer and put the bowl inside",
)


def views(seed: int) -> list[np.ndarray]:
    """Two 224x224 uint8 views (the client's resize of the 256x256 renders): smooth structure plus noise."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:256, 0:256] / 256.0
    out = []
    for k in range(2):
        base = np.stack([np.sin(6 * x + k + seed), np.cos(5 * y - k), np.sin(4 * (x + y) + seed)], -1)
        im = np.clip(127.5 * (base + 1) + rng.normal(0, 20, (256, 256, 3)), 0, 255).astype(np.uint8)
        out.append(np.array(Image.fromarray(im).resize((224, 224), resample=Image.Resampling.BILINEAR)))
    return out


def observations() -> list[tuple[list[np.ndarray], np.ndarray, str]]:
    rng = np.random.default_rng(0)
    state = lambda: np.concatenate([rng.normal(0, 0.1, 3) + np.array([0, 0, 0.9]), rng.normal(0, 1, 3), [0.02, -0.02]])  # noqa: E731
    return [(views(i), state(), TASKS[i % len(TASKS)]) for i in range(4)]


RANDN = torch.randn  # (reference() patches torch.randn)


def noise(seed: int) -> torch.Tensor:
    return RANDN((1, 10, 7), generator=torch.Generator().manual_seed(seed))


def reference(obs) -> list[tuple[torch.Tensor, np.ndarray]]:
    sys.path.insert(0, str(REF))
    sys.path.insert(0, str(REF / "evaluation/libero"))
    import serve_smolvlm_libero as serve  # pyright: ignore[reportMissingImports]
    from models.modeling_smolvlm_vla import SmolVLMVLA  # pyright: ignore[reportMissingImports]
    from models.processing_smolvlm_vla import SmolVLMVLAProcessor  # pyright: ignore[reportMissingImports]

    # serve.load_model, with the local SmolVLM folder for the config's Hub id
    serve.model = SmolVLMVLA.from_pretrained(str(CKPT), smolvlm_model_path=str(SMOLVLM)).to("cuda").eval()
    serve.processor = SmolVLMVLAProcessor.from_pretrained(str(SMOLVLM))
    serve.model.action_space.load_norm_stats(str(NORM))
    out = []
    for i, (images, state, task) in enumerate(obs):
        randn = torch.randn
        torch.randn = lambda *a, i=i, **k: noise(i).to(k["device"])  # generate_actions' draw
        try:
            actions = serve.infer({"observation/image": images[0], "observation/wrist_image": images[1],
                                   "observation/state": state, "prompt": task})["actions"]  # fmt: skip
        finally:
            torch.randn = randn
        pixels, mask = serve.preprocess_images(images[0], images[1])
        ids = serve.processor.encode_language([task])["input_ids"].cuda()
        with torch.no_grad():
            feats = serve.model.forward_vlm_efficient(pixels.cuda(), mask.cuda(), ids)["vlm_features"]
        out.append((feats.cpu(), actions))
    serve.model = None
    torch.cuda.empty_cache()
    return out


def ours(obs) -> list[tuple[torch.Tensor, np.ndarray]]:
    from openram.models.simvla.convert_simvla_checkpoint import load_policy, load_processor

    policy = load_policy(CKPT, NORM).to("cuda").eval()
    processor = load_processor(CKPT, NORM, SMOLVLM)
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
            feats = policy.encode_vlm(inputs["pixel_values"], inputs["input_ids"])
        actions = policy.predict_action(inputs, generator=torch.Generator().manual_seed(i)).actions
        out.append((feats.cpu(), processor.postprocess_actions(actions, [sample])[0].numpy()))
    return out


def main() -> int:
    obs = observations()
    ref, got = reference(obs), ours(obs)
    ok = True
    for i, ((rf, ra), (gf, ga)) in enumerate(zip(ref, got, strict=True)):
        same_f, same_a = torch.equal(rf, gf), ra.dtype == ga.dtype and np.array_equal(ra, ga)
        ok &= same_f and same_a
        print(f"obs {i}: vlm features {'identical' if same_f else 'DIFFERENT'} (max |d| {(rf - gf).abs().max():.3e}), "
              f"actions {'identical' if same_a else 'DIFFERENT'} (max |d| {np.abs(ra - ga).max():.3e})")  # fmt: skip
    print("PARITY_PASS" if ok else "PARITY_FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
