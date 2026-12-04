"""Qwen2.5-VL parity: our port (`openram.models.backbone.qwen2_5_vl`) vs transformers 4.57.0 as StarVLA runs it
(starVLA/model/modules/vlm/QWen2_5.py @ 2318d9d: `Qwen2_5_VLForConditionalGeneration.from_pretrained(attn_implementation=
"flash_attention_2", torch_dtype="auto")`, `AutoProcessor` with left padding; `build_qwenvl_inputs`: per sample one
user turn (images, then the text), `apply_chat_template(tokenize=False, add_generation_prompt=True)`,
`qwen_vl_utils.process_vision_info`, `processor(text=..., images=..., padding=True)`; the forward under
`torch.autocast("cuda", bfloat16)` with `output_hidden_states=True`).

Inputs: 2 LIBERO-like 224x224 RGB views per sample and a QwenOFT-style prompt; a batch of 2 (different prompt lengths:
left padding: the decoder's unpad + varlen flash path), a batch of 1 and a batch of 2 with the same prompt (no padding:
`flash_attn_func`). Two weight states: as loaded (train; RoPE inv_freq float32) and after StarVLA's eval cast
`.to(torch.bfloat16)`. Ours runs without autocast. Every check is `torch.equal`: input_ids, attention_mask,
pixel_values, image_grid_thw, every element of hidden_states. Also checks that hidden_states[-1] is the final norm's
output (lm_head(hidden_states[-1]) == logits). One A100 (~16 GB):
  CUDA_VISIBLE_DEVICES=7 HF_HUB_OFFLINE=1 PYTHONPATH=. ~/openram/envs/starvla_parity/bin/python scripts/parity/qwen2_5_vl.py
"""

import gc
import os
import sys

import numpy as np
import torch
from PIL import Image
from qwen_vl_utils import process_vision_info  # pyright: ignore[reportMissingImports]
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration  # pyright: ignore[reportMissingImports]

from openram.models.backbone.qwen2_5_vl import Qwen2_5VLConfig, Qwen2_5VLProcessor, load_qwen2_5_vl

PATH = os.path.expanduser("~/openram/models/Qwen/Qwen2.5-VL-3B-Instruct")
SUFFIX = " Please predict the next 8 robot actions: <action>" + "🔍" * 8 + "<action>."  # QwenOFT, chunk_len 8
TASKS = (
    "put the bowl on the plate",
    "pick up the black bowl between the plate and the ramekin and place it on the plate",
)
KEYS = ("input_ids", "attention_mask", "pixel_values", "image_grid_thw")


# Copied from scripts/parity/qwen3_vl.py
def views(seed: int) -> list[np.ndarray]:
    """Two 224x224 uint8 views with smooth structure plus noise (agentview-like and wrist-like)."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:224, 0:224] / 224.0
    out = []
    for k in range(2):
        base = np.stack([np.sin(6 * x + k + seed), np.cos(5 * y - k), np.sin(4 * (x + y) + seed)], -1)
        img = 127.5 * (base + 1) + rng.normal(0, 20, (224, 224, 3))
        out.append(np.clip(img, 0, 255).astype(np.uint8))
    return out


def report(name: str, ok: bool, detail: str = "") -> bool:
    print(f"{'OK  ' if ok else 'FAIL'} {name} {detail}")
    return ok


def main() -> int:
    samples = [(views(i), TASKS[i] + SUFFIX) for i in range(2)]
    unpadded = [samples[0], (views(2), samples[0][1])]  # equal lengths: no padding
    batches = {"batch2": samples, "batch1": samples[:1], "batch2_unpadded": unpadded}

    # processor (StarVLA's build_qwenvl_inputs)
    hf_proc = AutoProcessor.from_pretrained(PATH)
    hf_proc.tokenizer.padding_side = "left"
    ours_proc = Qwen2_5VLProcessor(f"{PATH}/tokenizer.json", Qwen2_5VLConfig())
    hf_in, our_in, ok = {}, {}, True
    for name, b in batches.items():
        messages = [
            [{"role": "user", "content": [*({"type": "image", "image": Image.fromarray(v)} for v in imgs),
                                          {"type": "text", "text": text}]}]
            for imgs, text in b
        ]  # fmt: skip
        texts = [hf_proc.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in messages]
        image_inputs, video_inputs = process_vision_info(messages)
        hf_in[name] = dict(
            hf_proc(text=texts, images=image_inputs, videos=video_inputs, padding=True, return_tensors="pt")
        )
        our_in[name] = ours_proc([[torch.from_numpy(v) for v in imgs] for imgs, _ in b], [t for _, t in b])
        for k in KEYS:
            a, r = our_in[name][k], hf_in[name][k]
            ok &= report(
                f"{name} {k}", a.dtype == r.dtype and a.shape == r.shape and torch.equal(a, r), str(tuple(r.shape))
            )
    print(
        "batch2 lengths",
        hf_in["batch2"]["attention_mask"].sum(-1).tolist(),
        "grid",
        hf_in["batch2"]["image_grid_thw"][0].tolist(),
    )

    # reference network, then ours (one model on the GPU at a time)
    ref_hidden: dict = {}
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        PATH, attn_implementation="flash_attention_2", torch_dtype="auto"
    ).cuda()
    ref_inv = {
        "text": model.model.language_model.rotary_emb.inv_freq.cpu(),
        "vision": model.model.visual.rotary_pos_emb.inv_freq.cpu(),
    }
    for state in ("train", "eval"):
        if state == "eval":
            model = model.to(torch.bfloat16)
        for name in batches:
            inputs = {k: v.cuda() for k, v in hf_in[name].items()}
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(**inputs, output_hidden_states=True, return_dict=True)
                post_norm = torch.equal(model.lm_head(out.hidden_states[-1]), out.logits)
            ref_hidden[state, name] = [h.cpu() for h in out.hidden_states]
            ok &= report(
                f"ref {state} {name}: hidden_states[-1] is post-norm",
                post_norm,
                f"({len(out.hidden_states)} elements)",
            )
    del model, out
    gc.collect()
    torch.cuda.empty_cache()

    ours = load_qwen2_5_vl(PATH).cuda()
    ok &= report("inv_freq text", torch.equal(ours.language_model.rotary_emb.inv_freq.cpu(), ref_inv["text"]))
    ok &= report("inv_freq vision", torch.equal(ours.visual.rotary_pos_emb.inv_freq.cpu(), ref_inv["vision"]))
    for state in ("train", "eval"):
        if state == "eval":
            ours = ours.to(torch.bfloat16)
        for name in batches:
            with torch.inference_mode():
                hidden = ours(**{k: v.cuda() for k, v in our_in[name].items()})
            ref = ref_hidden[state, name]
            same = [torch.equal(a.cpu(), r) for a, r in zip(hidden, ref, strict=True)]
            bad = [i for i, s in enumerate(same) if not s]
            detail = f"{sum(same)}/{len(ref)} equal" + (f", first differing {bad[0]}" if bad else "")
            ok &= report(f"hidden_states {state} {name}", len(hidden) == len(ref) and not bad, detail)
            if bad:
                a, r = hidden[bad[0]].cpu().float(), ref[bad[0]].float()
                print(
                    f"     element {bad[0]}: {(a != r).float().mean():.2%} differ, max |diff| {(a - r).abs().max():.3g}"
                )
    print("ALL IDENTICAL" if ok else "MISMATCH")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
