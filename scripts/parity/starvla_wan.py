"""StarVLA WanOFT parity, open loop: our port (`openram.models.starvla`, `WanWMConfig`) vs the reference as its LIBERO
eval runs it, on the released `StarVLA/WM4A-Wan2d2-OFT-LIBERO-4in1` (docs/models/starvla.md), every intermediate.

Reference: starVLA @ 36f7c19 (the checkpoint's training commit, its wandb metadata) on diffusers 0.37.1 (the run's
version; envs/diffusers_0.37.1 is put first on the path) with that directory as the working directory (its config's
`base_wm` is relative: playground/Pretrained_models/Wan-AI/Wan2.2-TI2V-5B-Diffusers -> models/Wan-AI/...), as its
server: `baseframework.from_pretrained(ckpt)`, `.to(torch.bfloat16)`, `.to("cuda").eval()`; the client's cv2 INTER_AREA
resize to 224 and `predict_action(examples=[{"image": [agentview, wrist], "lang": task}])`, then the client's
un-normalization (scripts/parity/starvla.py). Ours: `load_policy` + `.to(torch.bfloat16)`, the processor on the
256x256 views, `predict_action`, `postprocess_actions`. The VAE posterior sample draws from the default CUDA generator,
seeded alike before each call. Forward hooks record, on both sides: the UMT5 ids / mask / output, the VAE encoder's
(patchified) input and posterior parameters, the DiT's latents, text / time embeddings, patch embedding and all 30
block outputs (with the last one's strides: the pooling reduces over them), the query projection, the head output,
the normalized chunk and the canonical actions; each must be identical (`torch.equal`, dtypes included).
One A100 (~30 GB), envs/starvla_parity:
  CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 PYTHONPATH=. ~/openram/envs/starvla_parity/bin/python scripts/parity/starvla_wan.py
"""

import gc
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from starvla import OPENRAM, SEED, TASKS, client_side, views  # pyright: ignore[reportMissingImports]

REF = OPENRAM / "third_party/starVLA/36f7c19"
RUN = OPENRAM / "models/StarVLA/WM4A-Wan2d2-OFT-LIBERO-4in1"
BASE = OPENRAM / "models/Wan-AI/Wan2.2-TI2V-5B-Diffusers"
DIFFUSERS = OPENRAM / "envs/diffusers_0.37.1"


class Recorder:
    """Forward (pre-)hooks storing named tensors (CPU copies) per call."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def new_call(self) -> None:
        self.calls.append({})

    def put(self, name: str, value: Any) -> None:
        if isinstance(value, torch.Tensor):
            self.calls[-1][name] = value.detach().cpu()
            if name == "block29":
                self.calls[-1]["block29.stride"] = value.stride()
        else:
            self.calls[-1][name] = value

    def output(self, module: torch.nn.Module, name: str, pick=lambda o: o) -> None:
        module.register_forward_hook(lambda m, a, o: self.put(name, pick(o)))

    def input(self, module: torch.nn.Module, name: str, pick=lambda a, k: a[0]) -> None:
        module.register_forward_pre_hook(lambda m, a, k: self.put(name, pick(a, k)), with_kwargs=True)


def reference(observations: list[tuple[list[np.ndarray], str]]) -> tuple[list[tuple], Recorder]:
    import cv2

    sys.path.insert(0, str(DIFFUSERS))
    client = client_side()
    cwd = os.getcwd()
    os.chdir(REF)
    sys.path.insert(0, str(REF))
    import diffusers
    from starVLA.model.framework.base_framework import baseframework

    assert diffusers.__version__ == "0.37.1", diffusers.__version__
    ckpt = next((RUN / "checkpoints").glob("steps_*_pytorch_model.pt"))
    vla = baseframework.from_pretrained(str(ckpt)).to(torch.bfloat16).to("cuda").eval()
    rec, bb = Recorder(), vla.backbone

    def text_inputs(a, k):
        rec.put("text_mask", k["attention_mask"])
        return k["input_ids"]

    rec.input(bb.text_encoder, "text_ids", text_inputs)
    rec.output(bb.text_encoder, "text_out", lambda o: o.last_hidden_state)
    rec.input(bb.vae.encoder, "vae_in")
    rec.output(bb.vae.quant_conv, "posterior")
    tr = bb.transformer
    rec.input(tr, "latents", lambda a, k: k["hidden_states"])
    rec.output(tr.patch_embedding, "patch")
    rec.output(tr.condition_embedder, "temb", lambda o: o[0])
    rec.output(tr.condition_embedder, "t_proj", lambda o: o[1])
    rec.output(tr.condition_embedder, "text_emb", lambda o: o[2])
    for i, block in enumerate(tr.blocks):
        rec.output(block, f"block{i}")
    rec.output(vla.action_query_proj, "queries")
    rec.output(vla.action_model.model, "head")
    _, norm_stats = client.read_mode_config(ckpt)
    stats = next(iter(norm_stats.values()))["action"]
    out = []
    for images, task in observations:
        images = [cv2.resize(im, (224, 224), interpolation=cv2.INTER_AREA) for im in images]
        rec.new_call()
        torch.cuda.manual_seed(SEED)
        normalized = vla.predict_action(examples=[{"image": images, "lang": task}])["normalized_actions"]
        raw = client.ModelClient.unnormalize_actions(normalized_actions=normalized[0].copy(), action_norm_stats=stats)
        out.append((normalized, raw.astype(np.float32)))  # eval_libero.py: np.asarray(..., dtype=np.float32)
    del vla, bb, tr
    gc.collect()
    torch.cuda.empty_cache()
    os.chdir(cwd)
    return out, rec


def ours(observations: list[tuple[list[np.ndarray], str]]) -> tuple[list[tuple], Recorder]:
    from openram.models.starvla.convert_starvla_checkpoint import load_policy, load_processor

    policy = load_policy(RUN, BASE).to(torch.bfloat16).to("cuda").eval()
    processor = load_processor(RUN, BASE)
    rec, bb = Recorder(), policy.backbone

    def text_inputs(a, k):
        rec.put("text_mask", a[1])
        return a[0]

    rec.input(bb.text_encoder, "text_ids", text_inputs)
    rec.output(bb.text_encoder, "text_out")
    rec.input(bb.vae.encoder, "vae_in")
    rec.output(bb.vae.conv1, "posterior")
    dit = bb.dit
    rec.input(dit.patch_embedding, "latents")
    rec.output(dit.patch_embedding, "patch")
    rec.output(dit.time_embedding, "temb")
    rec.output(dit.time_projection, "t_proj")
    rec.output(dit.text_embedding, "text_emb")
    for i, block in enumerate(dit.blocks):
        rec.output(block, f"block{i}")
    rec.output(policy.query_proj, "queries")
    rec.output(policy.head, "head")
    out = []
    for images, task in observations:
        sample = {
            "observation.images.image": torch.from_numpy(images[0])[None],
            "observation.images.wrist_image": torch.from_numpy(images[1])[None],
            "task": task,
        }
        inputs = {k: v.to("cuda") for k, v in processor([sample], mode="infer").items()}
        rec.new_call()
        torch.cuda.manual_seed(SEED)
        actions = policy.predict_action(inputs).actions
        out.append((actions.cpu().numpy(), processor.postprocess_actions(actions, [sample])[0].numpy()))
    return out, rec


def same(a: Any, b: Any) -> bool:
    if isinstance(a, torch.Tensor):
        return a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)
    return a == b


def main() -> int:
    observations = [(views(i), TASKS[i % len(TASKS)]) for i in range(4)]
    (ref, rrec), (got, grec) = reference(observations), ours(observations)
    ok = True
    for i, ((rn, rr), (gn, ga)) in enumerate(zip(ref, got, strict=True)):
        r, g = rrec.calls[i], grec.calls[i]
        r["head"] = r["head"].view(g["head"].shape)  # (the reference's head runs on [B * chunk, D])
        r["queries"] = r["queries"].view(g["queries"].shape)
        names = [n for n in r if n in g]
        missing = sorted(set(r) ^ set(g))
        diffs = [n for n in names if not same(r[n], g[n])]
        same_n = rn.dtype == gn.dtype and np.array_equal(rn, gn)
        same_a = np.array_equal(rr, ga)
        ok &= same_n and same_a and not diffs and not missing
        print(f"obs {i}: {len(names) - len(diffs)} / {len(names)} intermediates identical; normalized "
              f"{'identical' if same_n else 'DIFFERENT'} (max |d| {np.abs(rn - gn).max():.3e}), actions "
              f"{'identical' if same_a else 'DIFFERENT'} (max |d| {np.abs(rr - ga).max():.3e})")  # fmt: skip
        for n in diffs:
            a, b = r[n], g[n]
            detail = f"{a} vs {b}"
            if isinstance(a, torch.Tensor) and a.shape == b.shape:
                d = (a.float() - b.float()).abs()
                detail = f"{a.dtype}/{b.dtype}, max |d| {d.max():.3e}, {int((d > 0).sum())} / {d.numel()} differ"
            elif isinstance(a, torch.Tensor):
                detail = f"shapes {tuple(a.shape)} vs {tuple(b.shape)}"
            print(f"  {n}: {detail}")
        if missing:
            print(f"  recorded on one side only: {missing}")
    print("PARITY_PASS" if ok else "PARITY_FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
