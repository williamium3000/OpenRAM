"""Dump 10 LIBERO observations (current frame of both cameras, state, task) for the inference parity scripts.

Runs on the server in the actionkit env:
  python scripts/parity/dump_libero_inputs.py ~/actionkit/data/LIBERO-fastwam/lerobot_v30 ~/actionkit/runs/parity/libero_inputs.pt
Output: `image` uint8 [N, 3, 224, 448] (main | wrist, each resized to 224x224), `state` float32 [N, 8], `task`, `where`.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

from actionkit.data.lerobot import LeRobotDataset

SUITES = {"libero_spatial": 3, "libero_object": 3, "libero_goal": 2, "libero_10": 2}
CAMERAS = ("observation.images.image", "observation.images.wrist_image")


def main(root: str, out: str) -> None:
    g = torch.Generator().manual_seed(0)
    images, states, tasks, where = [], [], [], []
    for suite, n in SUITES.items():
        ds = LeRobotDataset(
            Path(root) / f"{suite}_no_noops_lerobot", dict.fromkeys((*CAMERAS, "observation.state"), (0,))
        )
        for i in torch.randint(len(ds), (n,), generator=g).tolist():
            item = ds[i]
            views = [item[c][0].permute(2, 0, 1)[None].float() for c in CAMERAS]  # [1, 3, 512, 512]
            views = [F.interpolate(v, size=(224, 224), mode="bilinear", antialias=True) for v in views]
            images.append(torch.cat(views, dim=3)[0].round().clamp(0, 255).to(torch.uint8))
            states.append(item["observation.state"][0])
            tasks.append(item["task"])
            where.append(f"{suite}:{i}")
    torch.save({"image": torch.stack(images), "state": torch.stack(states), "task": tasks, "where": where}, out)
    print(f"wrote {len(tasks)} samples to {out}")


if __name__ == "__main__":
    main(*sys.argv[1:])
