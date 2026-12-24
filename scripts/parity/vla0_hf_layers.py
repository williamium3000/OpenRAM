"""Where do two transformers releases diverge on VLA-0? One prefill of the released model on the reference's recorded
inputs (first call of a `vla0_ref_dump.py --full` episode), saving every component's output, matched by module class
(stable across releases): patch embedding, each ViT block, the merger, each decoder layer, the final norm, the logits.
  dump:    CUDA_VISIBLE_DEVICES=0 ~/openram/envs/<env>/bin/python scripts/parity/vla0_hf_layers.py dump <fixture.pt> <out.pt>
  compare: python scripts/parity/vla0_hf_layers.py compare a.pt b.pt
"""

import os
import sys

import torch

PATH = os.path.expanduser("~/openram/models/ankgoyal/vla0-libero/model_last")
CLASSES = ("PatchEmbed", "VisionBlock", "PatchMerger", "DecoderLayer", "RMSNorm")


def dump(fixture: str, out: str) -> None:
    import transformers
    from transformers import Qwen2_5_VLForConditionalGeneration

    c = torch.load(fixture, weights_only=False)["calls"][0]
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(PATH, torch_dtype=torch.bfloat16).cuda().eval()
    rec: list[tuple[str, torch.Tensor]] = []  # (component, output) in call order
    for name, m in model.named_modules():
        kind = next((k for k in CLASSES if type(m).__name__.endswith(k)), None)
        if kind == "RMSNorm" and not (name.endswith(".norm") and "visual" not in name):
            continue  # only the language model's final norm
        if kind is not None:
            m.register_forward_hook(
                lambda _m, _i, o, kind=kind: rec.append((kind, (o[0] if isinstance(o, tuple) else o).float().cpu()))
            )
    inputs = {
        "input_ids": c["input_ids"].cuda(),
        "attention_mask": torch.ones_like(c["input_ids"]).cuda(),
        "pixel_values": c["pixel_values"].cuda(),
        "image_grid_thw": c["image_grid_thw"].cuda(),
    }
    with torch.no_grad():
        logits = model(**inputs).logits[:, -1].float().cpu()
    seen: dict[str, int] = {}
    named = {}
    for kind, v in rec:
        named[f"{kind}{seen.get(kind, 0)}"] = v
        seen[kind] = seen.get(kind, 0) + 1
    torch.save({"transformers": transformers.__version__, "outputs": named, "logits": logits}, out)


def compare(a: str, b: str) -> None:
    x, y = torch.load(a), torch.load(b)
    print(x["transformers"], "vs", y["transformers"])
    for k in [*x["outputs"], "logits"]:
        u = x["outputs"].get(k) if k != "logits" else x["logits"]
        v = y["outputs"].get(k) if k != "logits" else y["logits"]
        if v is None or u.shape != v.shape:
            print(f"{k}: missing or shape {None if v is None else tuple(v.shape)} vs {tuple(u.shape)}")
            continue
        d = (u - v).abs()
        print(
            f"{k}: identical"
            if torch.equal(u, v)
            else f"{k}: max |diff| {d.max():.3g}, {(d > 0).float().mean():.1%} differ"
        )


if __name__ == "__main__":
    {"dump": dump, "compare": compare}[sys.argv[1]](*sys.argv[2:])
