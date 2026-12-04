"""Convert a LeRobot v2.x dataset to the LeRobot v3.0 layout `openram.data.lerobot.LeRobotDataset` reads, every
image key as one lossless video per file. Sources: v2.0 with PNG images inside its parquet files
(`physical-intelligence/libero`, decoded by PIL) or v2.1 with one video per episode (`IPEC-COMMUNITY/libero_*`, AV1;
decoded with PyAV as StarVLA's `torchvision_av` reader: `to_ndarray(format="rgb24")`, row i = the frame whose pts is
nearest to its `timestamp`, the first on a tie). Writes:
- data/chunk-*/file-*.parquet: the source columns without the images, `--episodes-per-file` episodes back to back;
- videos/<key>/chunk-*/file-*.<ext>: the same episodes' frames back to back, encoded as RGB;
- meta/episodes/chunk-000/file-000.parquet (where each episode lies), meta/tasks.parquet, meta/info.json (v3.0, the
  codec and pixel format in each video feature's `info`), the source's other meta/*.json copied verbatim, and
  meta/unreadable_frames.json: [video key, episode, frame index] of the rows the reader cannot decode (stored black,
  or as decoded when the reader fails only past the row's own frame: StarVLA 2318d9d's reader stops there).
Lossless only with an RGB pixel format: libx264 in yuv444p is off by up to 2, yuv420p far more.
  python scripts/convert_lerobot_v2_to_v30.py <v2.x root> <v3.0 root> [--codec ffv1] [--workers 8]
"""

from __future__ import annotations

import argparse
import io
import json
import shutil
import subprocess
from collections.abc import Iterable, Iterator
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

CODECS = {  # both decode bit for bit (DESIGN §3); FFV1 is smaller and faster to read at random
    "ffv1": {"args": ["-c:v", "ffv1", "-pix_fmt", "gbrp", "-g", "1"], "ext": "mkv", "codec": "ffv1", "pix_fmt": "gbrp"},
    "x264rgb": {"args": ["-c:v", "libx264rgb", "-qp", "0", "-pix_fmt", "rgb24", "-bf", "0", "-g", "16"], "ext": "mp4",
                "codec": "h264", "pix_fmt": "rgb24"},
}  # fmt: skip
DATA_PATH = "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"


def encode(frames: Iterable[np.ndarray], path: Path, height: int, width: int, fps: int, codec: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}"]
    cmd += ["-r", str(fps), "-i", "-", *CODECS[codec]["args"], "-threads", "2", str(path)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    for frame in frames:
        proc.stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())
    proc.stdin.close()
    if proc.wait():
        raise RuntimeError(f"ffmpeg failed on {path}")


def pngs(column: pa.ChunkedArray) -> Iterator[np.ndarray]:
    for chunk in column.chunks:
        for image in chunk.to_pylist():
            yield np.asarray(Image.open(io.BytesIO(image["bytes"])).convert("RGB"))


def video_frames(path: Path, timestamps: np.ndarray) -> tuple[list[np.ndarray | None], list[int]]:
    """Row i = the frame nearest to `timestamps[i]` (the first on a tie), as StarVLA's `torchvision_av` reader
    (torchvision 0.21's PyAV `VideoReader`: pts = float(pts * time_base), `to_rgb().to_ndarray()`). One decoding pass;
    if it fails (one IPEC video has corrupt packets), per row as the reader does: seek to the keyframe at or before the
    timestamp, decode forward while the distance shrinks. -> the rows, and those where the reader raises: None, or the
    row's own frame if it decoded before the failure."""
    import av
    from av.error import InvalidDataError

    def pts(frame) -> float:
        return float(frame.pts * frame.time_base)

    try:
        with av.open(str(path)) as container:
            frames = [(pts(f), f.to_ndarray(format="rgb24")) for f in container.decode(video=0)]
        t = np.array([p for p, _ in frames])
        return [frames[i][1] for i in np.abs(t[:, None] - timestamps[None, :]).argmin(axis=0)], []
    except InvalidDataError:
        pass
    out: list[np.ndarray | None] = []
    unreadable = []
    for i, ts in enumerate(timestamps):  # a fresh reader per row, as in training (one timestamp per call)
        best = None
        try:
            with av.open(str(path)) as container:
                stream = container.streams.video[0]
                container.seek(
                    int(round(ts / stream.time_base)),  # noqa: RUF046 (torchvision's)
                    backward=True,
                    any_frame=False,
                    stream=stream,
                )
                for f in container.decode(stream):
                    d = abs(pts(f) - ts)
                    if best is not None and d >= best[0]:
                        break
                    best = (d, f.to_ndarray(format="rgb24"))
        except InvalidDataError:
            unreadable.append(i)
            best = best if best is not None and best[0] < 1e-4 else None
        out.append(None if best is None else best[1])
    return out, unreadable


def convert_file(
    src: Path, dst: Path, info: dict, images: list[str], episodes: list[dict], f: int, codec: str
) -> list[tuple[str, int, int]]:
    """`episodes` -> data / video file `f` (chunk f // chunks_size, file f % chunks_size). Returns the source rows
    the reader cannot decode (video key, episode, frame index)."""
    size = info["chunks_size"]
    table = pa.concat_tables([
        pq.read_table(src / info["data_path"].format(episode_chunk=e["episode_index"] // size, **e), use_threads=False)
        for e in episodes
    ])  # fmt: skip
    if table.num_rows != sum(e["length"] for e in episodes):
        raise ValueError(f"episodes {[e['episode_index'] for e in episodes]}: rows disagree with episodes.jsonl")
    loc = {"chunk_index": f // size, "file_index": f % size}
    (dst / DATA_PATH.format(**loc)).parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table.drop_columns([k for k in images if k in table.column_names]), dst / DATA_PATH.format(**loc))
    unreadable = []
    for key in images:
        height, width, _ = info["features"][key]["shape"]
        if info["features"][key]["dtype"] == "image":
            frames: Iterable[np.ndarray] = pngs(table[key])
        else:
            decoded = []
            for e in episodes:
                chunk = e["episode_index"] // size
                ts = pq.read_table(src / info["data_path"].format(episode_chunk=chunk, **e), columns=["timestamp"])
                video = src / info["source_video_path"].format(episode_chunk=chunk, video_key=key, **e)
                rows, bad = video_frames(video, ts["timestamp"].to_numpy())
                unreadable += [(key, e["episode_index"], i) for i in bad]
                decoded += [np.zeros((height, width, 3), np.uint8) if x is None else x for x in rows]
            frames = decoded
        encode(frames, dst / info["video_path"].format(video_key=key, **loc), height, width, info["fps"], codec)
    return unreadable


def convert(src: Path, dst: Path, codec: str = "ffv1", episodes_per_file: int = 100, workers: int = 8) -> None:
    info = json.loads((src / "meta" / "info.json").read_text())
    lines = (src / "meta" / "episodes.jsonl").read_text().splitlines()
    episodes = sorted((json.loads(x) for x in lines if x), key=lambda e: e["episode_index"])
    lines = (src / "meta" / "tasks.jsonl").read_text().splitlines()
    tasks = sorted((json.loads(x) for x in lines if x), key=lambda t: t["task_index"])
    images = [k for k, v in info["features"].items() if v["dtype"] in ("image", "video")]
    video_path = "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}." + CODECS[codec]["ext"]
    files = [episodes[i : i + episodes_per_file] for i in range(0, len(episodes), episodes_per_file)]
    with Pool(workers) as pool:
        job = info | {"video_path": video_path, "source_video_path": info.get("video_path")}
        unreadable = pool.starmap(
            convert_file, [(src, dst, job, images, eps, f, codec) for f, eps in enumerate(files)]
        )

    fps, size = info["fps"], info["chunks_size"]
    rows, start = [], 0
    for f, eps in enumerate(files):
        in_file = 0
        for e in eps:
            n = e["length"]
            row = {"episode_index": e["episode_index"], "tasks": e["tasks"], "length": n,
                   "dataset_from_index": start, "dataset_to_index": start + n,
                   "data/chunk_index": f // size, "data/file_index": f % size}  # fmt: skip
            for key in images:
                row |= {f"videos/{key}/chunk_index": f // size, f"videos/{key}/file_index": f % size,
                        f"videos/{key}/from_timestamp": in_file / fps,
                        f"videos/{key}/to_timestamp": (in_file + n) / fps}  # fmt: skip
            rows.append(row)
            start, in_file = start + n, in_file + n
    (dst / "meta" / "episodes" / "chunk-000").mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), dst / "meta" / "episodes" / "chunk-000" / "file-000.parquet")
    pq.write_table(pa.table({"task_index": [t["task_index"] for t in tasks],
                             "__index_level_0__": [t["task"] for t in tasks]}),
                   dst / "meta" / "tasks.parquet")  # fmt: skip
    if bad := [list(x) for u in unreadable for x in u]:
        (dst / "meta" / "unreadable_frames.json").write_text(json.dumps(bad) + "\n")
    for meta in sorted((src / "meta").glob("*.json")):
        if meta.name != "info.json":
            shutil.copyfile(meta, dst / "meta" / meta.name)

    features = dict(info["features"])
    for key in images:
        height, width, channels = features[key]["shape"]
        features[key] = features[key] | {"dtype": "video", "info": {
            "video.fps": fps, "video.height": height, "video.width": width, "video.channels": channels,
            "video.codec": CODECS[codec]["codec"], "video.pix_fmt": CODECS[codec]["pix_fmt"],
            "video.is_depth_map": False, "has_audio": False}}  # fmt: skip
    keep = ("robot_type", "total_episodes", "total_tasks", "chunks_size", "fps", "splits")
    out = {"codebase_version": "v3.0"} | {k: info[k] for k in keep if k in info} | {
        "total_frames": start, "data_path": DATA_PATH, "video_path": video_path, "features": features}  # fmt: skip
    (dst / "meta" / "info.json").write_text(json.dumps(out, indent=4) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("--codec", choices=sorted(CODECS), default="ffv1")
    ap.add_argument("--episodes-per-file", type=int, default=100)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    convert(a.src, a.dst, a.codec, a.episodes_per_file, a.workers)
