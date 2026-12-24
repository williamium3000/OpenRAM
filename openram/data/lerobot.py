"""LeRobot v3.0 reader addressed by integer frame index (plan §6, DESIGN §3).

`LeRobotDataset(root, delta_indices)[i]` returns, for the frame i (global index), every requested key at the
integer offsets `delta_indices[key]` within the same episode. Offsets outside the episode repeat the edge
frame and are flagged in `<key>.is_pad`. Video frames are decoded by frame index, never by float timestamp
(lerobot #5187, #4976). Mapping the raw dataset keys to a canonical sample is a small per-dataset function.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch


def _read_parquets(directory: Path, columns: list[str] | None = None) -> pa.Table:
    return pa.concat_tables(
        [pq.read_table(p, columns=columns) for p in sorted(directory.glob("chunk-*/file-*.parquet"))]
    )


class LeRobotDataset(torch.utils.data.Dataset):
    def __init__(self, root: str | Path, delta_indices: Mapping[str, Sequence[int]]):
        self.root = Path(root)
        self.info = json.loads((self.root / "meta" / "info.json").read_text())
        self.fps = self.info["fps"]
        features = self.info["features"]
        for key in delta_indices:
            if key not in features:
                raise KeyError(f"{key!r} is not a feature of {self.root}: {sorted(features)}")
        self.delta_indices = {k: torch.tensor(list(v)) for k, v in delta_indices.items()}
        self.video_keys = [k for k in delta_indices if features[k]["dtype"] == "video"]
        self.image_keys = [k for k in delta_indices if features[k]["dtype"] == "image"]

        self.episodes = _read_parquets(self.root / "meta" / "episodes").to_pydict()
        tabular = [k for k in delta_indices if k not in self.video_keys and k not in self.image_keys]
        # frame_index is always read: `concat_tables` of zero-column tables loses num_rows
        data = _read_parquets(self.root / "data", columns=list({*tabular, "frame_index"}))
        self.columns = {k: torch.from_numpy(np.stack(data[k].to_numpy(zero_copy_only=False))) for k in tabular}
        self._images = {k: self._image_column(k, data.num_rows) for k in self.image_keys}
        self.ep_from = torch.tensor(self.episodes["dataset_from_index"])
        self.ep_to = torch.tensor(self.episodes["dataset_to_index"])
        self._check_episodes(data.num_rows)
        self._decoders: dict[Path, Any] = {}

    def _check_episodes(self, num_rows: int) -> None:
        ep = self.episodes
        for i, e in enumerate(ep["episode_index"]):
            ok = self.ep_to[i] - self.ep_from[i] == ep["length"][i] and self.ep_to[i] <= num_rows
            for key in self.video_keys:
                start, end = (
                    ep[f"videos/{key}/from_timestamp"][i] * self.fps,
                    ep[f"videos/{key}/to_timestamp"][i] * self.fps,
                )
                ok = ok and abs(start - round(start)) < 1e-3 and round(end) - round(start) == ep["length"][i]
            if not ok:
                raise ValueError(f"episode {e}: metadata is inconsistent with its length / data / video span")

    def __len__(self) -> int:
        return int(self.ep_to[-1])

    def _image_column(self, key: str, num_rows: int) -> pa.ChunkedArray:
        """The feature's encoded (PNG) bytes for every frame, in data-file order, memory-mapped. Built once beside the
        data: an `image` feature's parquet files hold one ~50 MB row group each, so random access would decompress one
        per sample (the reference's `datasets` library builds the same uncompressed arrow cache)."""
        import fcntl

        cache = self.root / "cache" / f"{key}.arrow"
        cache.parent.mkdir(exist_ok=True)
        with open(cache.parent / f"{key}.lock", "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)  # concurrent ranks: one builds, the others wait and map it
            column = self._mapped(cache) if cache.exists() else None
            if column is None or len(column) != num_rows:  # missing, or the frame count changed under it
                schema = pa.schema([("bytes", pa.binary())])
                tmp = cache.parent / f"{key}.tmp{os.getpid()}"
                with pa.OSFile(str(tmp), "wb") as f, pa.ipc.new_file(f, schema) as writer:
                    for p in sorted((self.root / "data").glob("chunk-*/file-*.parquet")):
                        chunk = pq.read_table(p, columns=[key])[key].combine_chunks()
                        writer.write_batch(pa.record_batch([chunk.field("bytes")], schema=schema))
                os.replace(tmp, cache)
                column = self._mapped(cache)
        if len(column) != num_rows:
            raise ValueError(f"{cache}: {len(column)} frames cached, {num_rows} in the data")
        return column

    @staticmethod
    def _mapped(cache: Path) -> pa.ChunkedArray:
        return pa.ipc.open_file(pa.memory_map(str(cache))).read_all()["bytes"]

    def _decode_images(self, key: str, rows: torch.Tensor) -> torch.Tensor:
        from torchvision.io import decode_image

        column = self._images[key]
        frames = [decode_image(torch.frombuffer(bytearray(column[int(r)].as_py()), dtype=torch.uint8)) for r in rows]
        return torch.stack(frames).permute(0, 2, 3, 1)  # [T, H, W, 3] uint8

    def _decode(self, key: str, episode: int, frames: torch.Tensor) -> torch.Tensor:
        from torchcodec.decoders import VideoDecoder  # pyright: ignore[reportPrivateImportUsage]

        ep = self.episodes
        path = self.root / self.info["video_path"].format(
            video_key=key,
            chunk_index=ep[f"videos/{key}/chunk_index"][episode],
            file_index=ep[f"videos/{key}/file_index"][episode],
        )
        if path not in self._decoders:
            self._decoders[path] = VideoDecoder(str(path))
        start = round(ep[f"videos/{key}/from_timestamp"][episode] * self.fps)
        batch = self._decoders[path].get_frames_at(indices=(start + frames).tolist())
        return batch.data.permute(0, 2, 3, 1)  # [T, H, W, 3] uint8

    def __getitem__(self, index: int) -> dict[str, Any]:
        episode = int(torch.searchsorted(self.ep_to, index, right=True))
        start, length = int(self.ep_from[episode]), int(self.ep_to[episode] - self.ep_from[episode])
        frame = index - start
        item: dict[str, Any] = {
            "episode_index": self.episodes["episode_index"][episode],
            "frame_index": frame,
            "task": self.episodes["tasks"][episode][0],
        }
        for key, offsets in self.delta_indices.items():
            frames = frame + offsets
            item[f"{key}.is_pad"] = (frames < 0) | (frames >= length)
            frames = frames.clamp(0, length - 1)
            item[key] = (
                self._decode(key, episode, frames)
                if key in self.video_keys
                else self._decode_images(key, start + frames)
                if key in self.image_keys
                else self.columns[key][start + frames]
            )
        return item
