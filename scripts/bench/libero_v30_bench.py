"""Data-loading speed of a LeRobot v3.0 lossless-video copy of `physical-intelligence/libero` (CPU only):
- random access: ms per item (both cameras' current frame) at random frame indices through `LeRobotDataset`, one
  process (the first items open the 17 files x 2 cameras);
- DataLoader: samples/s of the trainers' sample paths, `LiberoOpenpiDataset` collated by π0.5's and VLA-0's processors
  (mode "train") in 8 workers, batch 32, shuffled.
The v2.0 PNG original was measured the same way before its reader was retired (DESIGN §3).
  python scripts/bench/libero_v30_bench.py <root> [<root> ...]
"""

from __future__ import annotations

import functools
import json
import os
import sys
import time
from pathlib import Path

import torch

from openram.data.lerobot import LeRobotDataset
from openram.data.libero_openpi import CAMERAS, LiberoOpenpiDataset
from openram.models.pi05 import Pi05Config, Pi05Processor
from openram.models.vla0.configuration_vla0 import VLA0Config
from openram.models.vla0.processing_vla0 import VLA0Processor

MODELS = Path(os.path.expanduser("~/openram/models"))


def random_access(root: str, n: int = 500) -> float:
    data = LeRobotDataset(root, {k: [0] for k in CAMERAS.values()})
    order = torch.randperm(len(data), generator=torch.Generator().manual_seed(0))[:n].tolist()
    t0 = time.perf_counter()
    for i in order:
        data[i]
    return (time.perf_counter() - t0) / n * 1e3


def loader_speed(root: str, config, processor, batches: int = 60, warmup: int = 10) -> float:
    loader = torch.utils.data.DataLoader(LiberoOpenpiDataset(root, config.data_requirements()), batch_size=32,
                                         shuffle=True, num_workers=8,
                                         collate_fn=functools.partial(processor, mode="train"))  # fmt: skip
    it = iter(loader)
    for _ in range(warmup):
        next(it)
    t0 = time.perf_counter()
    for _ in range(batches):
        next(it)
    return batches * 32 / (time.perf_counter() - t0)


def main(roots: list[str]) -> None:
    pi05, vla0 = Pi05Config(), VLA0Config()
    processors = {
        "pi05": (pi05, Pi05Processor(pi05, tokenizer_file=MODELS / "big_vision/paligemma_tokenizer.json")),
        "vla0": (vla0, VLA0Processor(vla0, tokenizer_file=MODELS / "ankgoyal/vla0-libero/model_last/tokenizer.json")),
    }
    for root in roots:
        row = {"root": root, "random_access_ms": round(random_access(root), 2)}
        row |= {f"{m}_samples_per_s": round(loader_speed(root, c, p), 1) for m, (c, p) in processors.items()}
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
