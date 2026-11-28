"""Facts about the VLA-0 reference for docs/models/vla0.md (CPU only). Run in envs/vla0_ref from the vla0 clone:
  cd ~/openram/third_party/vla0 && ~/openram/envs/vla0_ref/bin/sim-python ~/openram/repo/scripts/vla0_ref_probe.py
1. model_last.pth: epoch, optimizer hyperparameters, step count and state dtypes (-> optimizer steps of the run).
2. Prompt: the reference's chat text, token counts, the image processor class, the label mask length (sysuser_len + 3)
   and whether every character of an action string is one token (the masking augmentation indexes characters).
3. Instructions: physical-intelligence/libero tasks vs LIBERO's `task.language` for the four suites.
"""

import json
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image

OPENRAM = os.path.expanduser("~/openram")
CKPT = f"{OPENRAM}/models/ankgoyal/vla0-libero"

ck = torch.load(f"{CKPT}/model_last.pth", map_location="cpu", weights_only=False, mmap=True)
opt = ck["optimizer_state"]
st = opt["state"]
first = st[min(st)]
print("ckpt keys", sorted(ck), "epoch", ck["epoch"], "model_state", type(ck["model_state"]).__name__)
print("param_groups", [{k: v for k, v in g.items() if k != "params"} for g in opt["param_groups"]])
print("n param tensors", sum(len(g["params"]) for g in opt["param_groups"]), "with state", len(st))
print("state keys", {k: (v.dtype, tuple(v.shape)) if torch.is_tensor(v) else v for k, v in first.items()})
print("steps", sorted({float(s["step"]) for s in st.values()}))
del ck

from qwen_vl_utils import process_vision_info  # noqa: E402
from rv_train.models.qwen.model import format_data  # noqa: E402
from transformers import GenerationConfig, Qwen2_5_VLProcessor  # noqa: E402

px = 224 * 224 * 2
proc = Qwen2_5_VLProcessor.from_pretrained(f"{CKPT}/model_last", min_pixels=px, max_pixels=px)
print(
    "image processor",
    type(proc.image_processor).__name__,
    "padding side",
    proc.tokenizer.padding_side,
    "eos",
    proc.tokenizer.eos_token,
    proc.tokenizer.eos_token_id,
)
print("generation_config", GenerationConfig.from_pretrained(f"{CKPT}/model_last").to_diff_dict())
system = (
    "Analyze the input image and predict robot actions for the next 8 timesteps. Each action has 7 dimensions. "
    "Output a single sequence of 56 integers (0-1000 each), representing the 8 timesteps sequentially. "
    "Provide only space separated numbers. Nothing else."
)
img = Image.fromarray(np.random.default_rng(0).integers(0, 256, (224, 448, 3), dtype=np.uint8))
instr = "put the bowl on the plate"
rng = np.random.default_rng(1)
action = " ".join(str(x) for x in rng.integers(0, 1001, 56))
ex = format_data(system, [img], instr, action)
for gen, conv in ((True, ex[:2]), (False, ex)):
    text = proc.apply_chat_template(conv, tokenize=False, add_generation_prompt=gen, add_vision_id=True)
    inp = proc(text=[text], images=[process_vision_info(conv)[0]], return_tensors="pt", padding=True)
    print(
        "generation prompt" if gen else "training sequence",
        repr(text.replace("<|image_pad|>", "")[:80]),
        "...",
        repr(text[-60:]),
        "tokens",
        inp["input_ids"].shape[1],
        "image tokens",
        int((inp["input_ids"] == 151655).sum()),
        "grid",
        inp["image_grid_thw"].tolist(),
        "pixel_values",
        tuple(inp["pixel_values"].shape),
        inp["pixel_values"].dtype,
    )
su = proc.apply_chat_template(ex[:2], tokenize=False, add_vision_id=True)
sul = proc(text=[su], images=[process_vision_info(ex[:2])[0]], return_tensors="pt")["input_ids"].shape[1] + 3
ids = inp["input_ids"][0]
print(
    "sysuser_len+3",
    sul,
    "decoded label start",
    repr(proc.decode(ids[sul : sul + 8])),
    "label tail",
    repr(proc.decode(ids[sul + len(action) :])),
    "action chars",
    len(action),
    "action tokens",
    len(proc.tokenizer(action, add_special_tokens=False)["input_ids"]),
)
for s in ("0", "1000", " ", "?", " 7"):
    print(repr(s), proc.tokenizer.encode(s, add_special_tokens=False))

from libero.libero import benchmark  # noqa: E402

meta = Path(f"{OPENRAM}/data/lerobot/physical-intelligence/libero/meta/tasks.jsonl")
tasks = [json.loads(line)["task"] for line in meta.read_text().splitlines()]
lang = {
    s: [t.language for t in benchmark.get_benchmark_dict()[s]().tasks]
    for s in ("libero_spatial", "libero_object", "libero_goal", "libero_10")
}
all_lang = [t for ts in lang.values() for t in ts]
print(
    "dataset tasks",
    len(tasks),
    "benchmark tasks",
    len(all_lang),
    "set equal",
    set(tasks) == set(all_lang),
    "missing in data",
    sorted(set(all_lang) - set(tasks)),
    "extra in data",
    sorted(set(tasks) - set(all_lang)),
)
