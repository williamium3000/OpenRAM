"""ReconVLA training-data parity: the reference's items (scripts/parity/reconvla_ref_data.sh) vs our CALVIN reader +
processor on the same (window, frame) samples.
1. With the reference's own crop as the gaze image (their cv2 JPEG, decoded as calvin_json.py does): prompt ids, labels,
   input and target pixels must be bit-identical.
2. With our deterministic boxes (scripts/calvin_gaze_crops.py; the dataset stores the crop as JPEG as theirs): how far
   the gaze boxes and the target pixels are from theirs (bit-equal where the box is).
Runs in the openram env:  python scripts/parity/reconvla_data.py <ref_out_dir> <our_boxes.json>
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from openram.data.calvin import CalvinDataset
from openram.models.reconvla import ReconVLAConfig, ReconVLAProcessor
from openram.models.reconvla.convert_reconvla_checkpoint import qwen2_tokenizer

OPENRAM = Path(os.path.expanduser("~/openram"))
SPLIT = OPENRAM / "data/calvin/task_ABC_D/training"


def iou(a, b) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix
    return ix / area if area else 1.0


def main() -> None:
    ref_dir, ours_file = Path(sys.argv[1]), Path(sys.argv[2])
    windows = [int(w) for w in (ref_dir / "windows.txt").read_text().split()]
    items = torch.load(ref_dir / "ref_items.pt")
    ours = json.loads(ours_file.read_text())
    tok = ref_dir / "tokenizer.json"
    qwen2_tokenizer(OPENRAM / "models/zzyzyzy/ReconVLA/pretrain-checkpoint-10388").save(str(tok))
    processor = ReconVLAProcessor(ReconVLAConfig(), tokenizer_file=tok)
    ds = CalvinDataset(SPLIT, ours)
    index = {key: k for k, key in enumerate(ds.items)}
    same = {
        k: 0
        for k in (
            "input_ids",
            "labels",
            "pixel_values",
            "target (their crop)",
            "target (our crop)",
            "target (our crop, same box)",
        )
    }
    ious, exact, missing, mae = [], 0, 0, []
    for it in items:
        w, f = windows[it["window"]], it["frame"]
        if (w, f) not in index:
            missing += 1
            continue
        s = ds[index[(w, f)]]
        theirs = np.array(Image.open(it["crop_file"]).convert("RGB"))
        mine = processor([s | {"observation.images.gaze": torch.from_numpy(theirs)[None]}], mode="train")
        same["input_ids"] += torch.equal(mine["input_ids"][0], it["input_ids"])
        same["labels"] += torch.equal(mine["labels"][0], it["labels"])
        same["pixel_values"] += torch.equal(mine["pixel_values"][0], it["image"])
        same["target (their crop)"] += torch.equal(mine["target_pixel_values"][0], it["target_image"])
        own = processor([s], mode="train")["target_pixel_values"][0]
        same["target (our crop)"] += torch.equal(own, it["target_image"])
        box = ours[str(w)][str(f)]
        same["target (our crop, same box)"] += box == it["box"] and torch.equal(own, it["target_image"])
        mae.append((own - it["target_image"]).abs().mean().item())
        if it["box"] is not None:
            exact += box == it["box"]
            ious.append(iou(box, it["box"]))
    n = len(items) - missing
    print(json.dumps({"items": len(items), "not in our dataset": missing, **{k: f"{v}/{n}" for k, v in same.items()},
                      "boxes identical": f"{exact}/{len(ious)}", "box IoU mean / min": [float(np.mean(ious)), float(np.min(ious))],
                      "target |diff| mean (our crop)": float(np.mean(mae))}, indent=1))  # fmt: skip


if __name__ == "__main__":
    main()
