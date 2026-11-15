"""Per-embodiment normalization statistics: `{embodiment: {feature: {stat: tensor}}}`.

E.g. `stats["aloha"]["action"]["q01"]`. Which stats a processor uses is the processor's decision.
Stored flat in safetensors as "embodiment/feature/stat", float32.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from actionkit.data.lerobot import LeRobotDataset

NormStats = dict[str, dict[str, dict[str, torch.Tensor]]]


def save_norm_stats(path: str | Path, stats: NormStats) -> None:
    flat = {}
    for emb, feats in stats.items():
        for feat, named in feats.items():
            for name, value in named.items():
                if "/" in emb + feat + name:
                    raise ValueError(f"stats names must not contain '/': {emb}/{feat}/{name}")
                flat[f"{emb}/{feat}/{name}"] = value.detach().to("cpu", torch.float32).contiguous()
    save_file(flat, str(path))


def load_norm_stats(path: str | Path) -> NormStats:
    stats: NormStats = {}
    for key, value in load_file(str(path)).items():
        emb, feat, name = key.split("/")
        stats.setdefault(emb, {}).setdefault(feat, {})[name] = value
    return stats


def compute_min_max(roots: Sequence[str | Path], features: Sequence[str]) -> dict[str, dict[str, torch.Tensor]]:
    """Per-dim float32 min / max of `features` over every frame of the LeRobot datasets at `roots`, pooled (raw
    values: no feature transform is applied)."""
    columns = [LeRobotDataset(root, {f: [0] for f in features}).columns for root in roots]
    out = {}
    for f in features:
        values = torch.cat([c[f] for c in columns]).float()
        out[f] = {"min": values.amin(0), "max": values.amax(0)}
    return out
