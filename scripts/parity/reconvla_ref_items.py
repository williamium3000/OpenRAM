"""Dump the reference's training items for scripts/parity/reconvla_ref_data.sh's output dir: their LazySupervisedDataset
(train_vla.py, set up as `train()` does for finetune.sh: qwen_2 template, pad aspect ratio, statistics.yaml) over the
produced training JSON, with each item's (subset window, frame), its crop file and the crop's recorded box.
Writes <out>/ref_items.pt. Runs in the reconvla_ref env with PYTHONPATH=<ReconVLA>/reconvla:
  python reconvla_ref_items.py <out>
"""

import json
import sys
from functools import partial
from pathlib import Path

import torch
import train_vla
import transformers
import yaml
from action_tokenizer import ActionTokenizer, encode_actions, encode_robot_obs
from recon import conversation as conversation_lib
from transformers import SiglipImageProcessor

OPENRAM = Path.home() / "openram"
out = Path(sys.argv[1])
ckpt = OPENRAM / "models/zzyzyzy/ReconVLA/pretrain-checkpoint-10388"
stats = str(OPENRAM / "third_party/ReconVLA/reconvla/statistics.yaml")

tokenizer = transformers.AutoTokenizer.from_pretrained(
    ckpt, model_max_length=32768, padding_side="right", use_fast=False
)
tokenizer.legacy = False
conversation_lib.default_conversation = conversation_lib.conv_templates["qwen_2"]
train_vla.action_to_lang = partial(encode_actions, statistics=None)
train_vla.robot_obs_lang = partial(encode_robot_obs, statistics=stats)
processor = SiglipImageProcessor.from_pretrained(OPENRAM / "models/google/siglip-so400m-patch14-384")
processor.crop_size = processor.size  # SiglipVisionTower.load_model
root = out / "processed/task_ABC_D/vla_processed_r5"
args = train_vla.DataArguments(data_path=str(out / "json/training_r5.json"), lazy_preprocess=True, image_folder=str(root),
                               target_image_folder=str(root), action_stat=stats, image_aspect_ratio="pad")  # fmt: skip
args.image_processor, args.is_multimodal, args.mm_use_im_start_end = processor, True, False
dataset = train_vla.LazySupervisedDataset(args.data_path, tokenizer, ActionTokenizer(tokenizer), args)

# calvin_json.py enumerates the sorted task folders, and in each the frames with a crop, ascending
keys, crops = [], {}
for folder in sorted((out / "crops/training").glob("*")):
    j = int(folder.name.split("_")[0])
    info = folder / "crop" / "crop_info.jsonl"
    boxes = {}
    if info.exists():
        for line in info.read_text().splitlines():
            r = json.loads(line)
            boxes[int(r["original_image"][6:13])] = [r["coordinates"][k] for k in ("x1", "y1", "x2", "y2")]
    start, end = yaml.safe_load((folder / "lang_ann/lang_ann.yaml").read_text())["indx"]
    for f in range(start, end + 1):
        for ext in (".jpg", ".png"):
            if (folder / "crop" / f"frame_{f:07d}{ext}").exists():
                keys.append((j, f))
                crops[(j, f)] = (str(folder / "crop" / f"frame_{f:07d}{ext}"), boxes.get(f))
                break
assert len(keys) == len(dataset), (len(keys), len(dataset))
items = []
for k, key in enumerate(keys):
    d = dataset[k]
    items.append({"window": key[0], "frame": key[1], "crop_file": crops[key][0], "box": crops[key][1],
                  "input_ids": d["input_ids"], "labels": d["labels"], "image": d["image"], "target_image": d["target_image"],
                  "json": dataset.list_data_dict[k]})  # fmt: skip
torch.save(items, out / "ref_items.pt")
print(f"REF_ITEMS {len(items)}")
