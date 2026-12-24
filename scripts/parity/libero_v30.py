"""Equivalence gate of a LeRobot v3.0 lossless-video copy of `physical-intelligence/libero`
(scripts/convert_lerobot_v2_to_v30.py) against the v2.0 original (PNG in parquet):
- every data column: the v3.0 data files (concatenated) equal the v2.0 files without the images;
- every frame, both cameras: `LeRobotDataset` (torchcodec) vs `LeRobotV2Dataset` (PIL) items under the delta_indices
  of π0.5's data requirements (VLA-0's, state [0] and 8 action steps, are a subset): images, state / action
  windows, `is_pad`, task, episode / frame index.
PNGs decoded by PIL as the converter does: equality to the references' own decode is the data parity runs' job
(scripts/parity/{pi05,vla0}_data.py).
Prints and writes `<out>/result.json`; `mismatches` must be 0.
  python scripts/parity/libero_v30.py <v3.0 root> <out> [--workers 16]
"""

from __future__ import annotations

import argparse
import io
import json
import os
import time
from collections.abc import Mapping, Sequence
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from PIL import Image

from openram.data.lerobot import LeRobotDataset
from openram.data.libero_openpi import CAMERAS, delta_indices
from openram.models.pi05.configuration_pi05 import Pi05Config

V20 = Path(os.path.expanduser("~/openram/data/lerobot/physical-intelligence/libero"))
CHUNK = 2000
_pair: list = []


# Formerly data/lerobot_v2.py in the package (retired once this gate passed): the v2.0 reader, images decoded by PIL.
class LeRobotV2Dataset(torch.utils.data.Dataset):
    def __init__(self, root: str | Path, delta_indices: Mapping[str, Sequence[int]]):
        self.root = Path(root)
        info = json.loads((self.root / "meta" / "info.json").read_text())
        features = info["features"]
        for key in delta_indices:
            if key not in features:
                raise KeyError(f"{key!r} is not a feature of {self.root}: {sorted(features)}")
        self.delta_indices = {k: torch.tensor(list(v)) for k, v in delta_indices.items()}
        self.image_keys = [k for k in delta_indices if features[k]["dtype"] == "image"]
        lines = (self.root / "meta" / "episodes.jsonl").read_text().splitlines()
        self.episodes = sorted((json.loads(x) for x in lines if x), key=lambda e: e["episode_index"])
        self.files = [
            self.root / info["data_path"].format(episode_chunk=e["episode_index"] // info["chunks_size"],
                                                 episode_index=e["episode_index"])
            for e in self.episodes
        ]  # fmt: skip
        lengths = torch.tensor([e["length"] for e in self.episodes])
        self.ep_to = torch.cumsum(lengths, 0)
        self.ep_from = self.ep_to - lengths
        numeric = [k for k in delta_indices if k not in self.image_keys]
        tables = [pq.read_table(f, columns=[*numeric, "index"]) for f in self.files]
        index = np.concatenate([t["index"].to_numpy() for t in tables])
        if [t.num_rows for t in tables] != lengths.tolist() or not np.array_equal(index, np.arange(len(index))):
            raise ValueError(f"{self.root}: episode files disagree with episodes.jsonl or are not in frame order")
        self.columns = {
            k: torch.from_numpy(np.concatenate([np.stack(t[k].to_numpy(zero_copy_only=False)) for t in tables]))
            for k in numeric
        }
        self._group_rows = [
            np.cumsum([0] + [md.row_group(g).num_rows for g in range(md.num_row_groups)])
            for md in (pq.ParquetFile(f).metadata for f in self.files)
        ]
        self._cache: dict[tuple[int, int], Any] = {}

    def __len__(self) -> int:
        return int(self.ep_to[-1])

    def _images(self, key: str, episode: int, frames: torch.Tensor) -> torch.Tensor:
        out = []
        for f in frames.tolist():
            g = int(np.searchsorted(self._group_rows[episode], f, side="right")) - 1
            if (episode, g) not in self._cache:
                if len(self._cache) >= 4:
                    self._cache.pop(next(iter(self._cache)))
                file = pq.ParquetFile(self.files[episode])
                self._cache[(episode, g)] = file.read_row_group(g, columns=self.image_keys)
            png = self._cache[(episode, g)][key][f - int(self._group_rows[episode][g])].as_py()["bytes"]
            out.append(torch.from_numpy(np.array(Image.open(io.BytesIO(png)).convert("RGB"))))
        return torch.stack(out)

    def __getitem__(self, index: int) -> dict[str, Any]:
        episode = int(torch.searchsorted(self.ep_to, index, right=True))
        start, length = int(self.ep_from[episode]), int(self.ep_to[episode] - self.ep_from[episode])
        frame = index - start
        item: dict[str, Any] = {
            "episode_index": self.episodes[episode]["episode_index"],
            "frame_index": frame,
            "task": self.episodes[episode]["tasks"][0],
        }
        for key, offsets in self.delta_indices.items():
            frames = frame + offsets
            item[f"{key}.is_pad"] = (frames < 0) | (frames >= length)
            frames = frames.clamp(0, length - 1)
            item[key] = (
                self._images(key, episode, frames) if key in self.image_keys else self.columns[key][start + frames]
            )
        return item


def _init(root: str) -> None:
    pa.set_cpu_count(1)  # one thread per worker (as DataLoader workers): many processes each with an all-core
    torch.set_num_threads(1)  # pool read parquet ~200x slower and spin
    deltas = delta_indices(Pi05Config().data_requirements())  # both cameras, state, 10 action steps
    _pair[:] = [LeRobotV2Dataset(V20, deltas), LeRobotDataset(root, deltas)]


def _check(lo: int) -> tuple[int, dict[str, int], list[str]]:
    counts: dict[str, int] = {}
    examples: list[str] = []
    v20, v30 = _pair
    hi = min(lo + CHUNK, len(v20))
    for i in range(lo, hi):
        a, b = v20[i], v30[i]
        for k in sorted(set(a) | set(b)):
            same = k in a and k in b and (torch.equal(a[k], b[k]) if torch.is_tensor(a[k]) else a[k] == b[k])
            if not same:
                counts[k] = counts.get(k, 0) + 1
                if len(examples) < 20:
                    examples.append(f"frame {i}: {k}")
    return hi - lo, counts, examples


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("out", type=Path)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    t0 = time.time()
    info = json.loads((V20 / "meta" / "info.json").read_text())
    numeric = [k for k, v in info["features"].items() if v["dtype"] != "image"]
    v20 = pa.concat_tables(pq.read_table(p, columns=numeric) for p in sorted(V20.glob("data/chunk-*/*.parquet")))
    v30 = pa.concat_tables(pq.read_table(p) for p in sorted(Path(args.root).glob("data/chunk-*/file-*.parquet")))
    columns_equal = v20.equals(v30)
    print(f"data columns {v30.column_names}: {v20.num_rows} / {v30.num_rows} rows, equal {columns_equal}", flush=True)

    frames, counts, examples = 0, {}, []
    with Pool(args.workers, _init, (args.root,)) as pool:
        for n, c, e in pool.imap_unordered(_check, range(0, v20.num_rows, CHUNK)):
            frames += n
            examples += e
            for k, v in c.items():
                counts[k] = counts.get(k, 0) + v
            print(f"{frames} / {v20.num_rows} frames, mismatches {sum(counts.values())}", flush=True)
    result = {"root": args.root, "frames": frames, "cameras": sorted(CAMERAS.values()), "columns_equal": columns_equal,
              "mismatches": sum(counts.values()) + (not columns_equal), "by_key": counts, "examples": examples[:20],
              "seconds": round(time.time() - t0)}  # fmt: skip
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "result.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
