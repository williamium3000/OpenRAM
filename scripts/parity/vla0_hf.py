"""Does a given transformers release reproduce the VLA-0 reference (transformers 4.51.3) bit for bit?

Feeds the exact raw renders recorded by `vla0_ref_dump.py --full` through HF's Qwen2.5-VL path as VLA-0 uses it (the
released `model_last/` in bf16 with the default attention, its slow image processor, the prompt string, `generate`
greedy with the checkpoint's generation config (repetition penalty 1.05) and a digit / space / <|im_end|> allow-list),
and compares with the fixture: (1) the processor (our rebuilt prompt and image through HF's processor): input ids,
pixel_values; (2) the model and `generate` fed the reference's own input ids / pixel_values: the float32
last-position logits and the post-penalty scores of every decoding step (sha1), the generated ids, the text and the
decoded chunk. Image path and prompt are rebuilt here
from the docs (not the reference code): flip 180°, center crop 224 of each 256² camera, tile [agentview | wrist];
the prompt has no "Picture 1: " (the reference's add_vision_id never reaches the chat template).
Run in any env with torch + the transformers under test (scripts/setup_vla0.sh builds one; envs/vla0 = 4.51.3 and
envs/vla0_tf5 = 5.23.0 were used, then deleted 2026-11-20), one GPU:
  CUDA_VISIBLE_DEVICES=0 ~/openram/envs/vla0_tf5/bin/python scripts/parity/vla0_hf.py ~/openram/runs/vla0_fix/ref/*.pt
"""

import hashlib
import json
import os
import sys

import numpy as np
import torch
import transformers
from PIL import Image
from transformers import LogitsProcessor, Qwen2_5_VLForConditionalGeneration, Qwen2_5_VLProcessor

PATH = os.path.expanduser("~/openram/models/ankgoyal/vla0-libero/model_last")
SYSTEM = (
    "Analyze the input image and predict robot actions for the next 8 timesteps. Each action has 7 dimensions. "
    "Output a single sequence of 56 integers (0-1000 each), representing the 8 timesteps sequentially. "
    "Provide only space separated numbers. Nothing else."
)
LO = torch.tensor([-0.9375, -0.9375, -0.9375, -0.2582142949104309, -0.375, -0.3675000071525574, -1.0])
HI = torch.tensor([0.9375, 0.9375, 0.9375, 0.3557142913341522, 0.375, 0.375, 1.0])


def sha(t: torch.Tensor) -> str:
    return hashlib.sha1(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


class AllowList(LogitsProcessor):
    def __init__(self, ids, rec):
        self.ids, self.rec = ids, rec

    def __call__(self, input_ids, scores):
        self.rec["scores"].append(sha(scores))
        mask = torch.full_like(scores, float("-inf"))
        mask[:, self.ids] = 0
        return scores + mask


def decode(text: str) -> torch.Tensor:
    """Text -> [8, 7] float32 chunk (the decode of docs/models/vla0.md, batch 1)."""
    try:
        n = torch.tensor([int(x) for x in text.strip().split(" ")], dtype=torch.float32)
        n = n[: len(n) - len(n) % 7].reshape(-1, 7)
        n = torch.cat([n, n[-1:].repeat(8 - len(n), 1)]) if len(n) < 8 else n[:8]
        return n / 1000 * (HI - LO) + LO
    except Exception:
        return ((LO + HI) / 2).repeat(8, 1)


def main():
    proc = Qwen2_5_VLProcessor.from_pretrained(PATH, min_pixels=224 * 224 * 2, max_pixels=224 * 224 * 2)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(PATH, torch_dtype=torch.bfloat16).cuda().eval()
    tok = proc.tokenizer
    allowed = [tok.encode(str(i), add_special_tokens=False)[0] for i in range(10)]
    allowed += [tok.encode(" ", add_special_tokens=False)[0], tok.eos_token_id]
    rec: dict = {"logits": [], "scores": []}
    model.register_forward_hook(lambda m, i, o: rec["logits"].append(sha(o.logits[:, -1, :].float())))
    summary = {"transformers": transformers.__version__, "image_processor": type(proc.image_processor).__name__}
    counts = dict.fromkeys(["calls", "input_ids", "pixel_values", "logits", "scores", "ids", "text", "chunk"], 0)
    first_diff = {}
    for f in sys.argv[1:]:
        ep = torch.load(f, weights_only=False)
        for k, c in enumerate(ep["calls"]):
            if "agentview" not in c:
                continue
            tiles = [np.ascontiguousarray(c[cam][::-1, ::-1])[16:240, 16:240] for cam in ("agentview", "wrist")]
            image = Image.fromarray(np.concatenate(tiles, axis=1))
            text = (
                f"<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n<|vision_start|><|image_pad|>"
                f"<|vision_end|>{ep['instruction']}<|im_end|>\n<|im_start|>assistant\n"
            )
            ours = proc(text=[text], images=[image], return_tensors="pt", padding=True)
            # the model is fed the reference's own inputs, so its comparison does not depend on the processor's
            inputs = {
                "input_ids": c["input_ids"].cuda(),
                "attention_mask": torch.ones_like(c["input_ids"]).cuda(),
                "pixel_values": c["pixel_values"].cuda(),
                "image_grid_thw": c["image_grid_thw"].cuda(),
            }
            rec["logits"].clear(), rec["scores"].clear()
            with torch.no_grad():
                out = model.generate(**inputs, logits_processor=[AllowList(allowed, rec)], do_sample=False,
                                     max_new_tokens=1024)  # fmt: skip
            ids = out[0, inputs["input_ids"].shape[1] :].cpu()
            gen_text = proc.batch_decode([ids], skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
            checks = {
                "input_ids": torch.equal(ours["input_ids"], c["input_ids"]),
                "pixel_values": sha(ours["pixel_values"]) == c["pixel_values_sha"],
                "logits": rec["logits"] == c["logits_sha"],
                "scores": rec["scores"] == c["scores_sha"],
                "ids": torch.equal(ids, c["generated_ids"]),
                "text": gen_text == c["text"],
                "chunk": torch.equal(decode(gen_text), c["out_ori_act"]),
            }
            counts["calls"] += 1
            for key, ok in checks.items():
                counts[key] += ok
                if not ok and key not in first_diff:
                    steps = None
                    if key in ("logits", "scores"):  # first differing decoding step (lists may differ in length)
                        steps = [i for i, (a, b) in enumerate(zip(rec[key], c[f"{key}_sha"], strict=False)) if a != b]
                    if key == "pixel_values":
                        d = (ours["pixel_values"] - c["pixel_values"]).abs()
                        first_diff["pixel_values_detail"] = {
                            "max_abs": d.max().item(),
                            "frac_differ": (d > 0).float().mean().item(),
                        }
                    first_diff[key] = {
                        "file": os.path.basename(f),
                        "call": k,
                        "first_step": steps[0] if steps else None,
                    }
    summary |= {"identical": counts, "first_diff": first_diff}
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
