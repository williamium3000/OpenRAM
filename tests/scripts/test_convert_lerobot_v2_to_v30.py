"""scripts/convert_lerobot_v2_to_v30.py on a tiny LeRobot v2.0 dataset (PNG images of random pixels in parquet) and its
v2.1 form (one video per episode): the v3 copy read by `LeRobotDataset` returns every frame of every episode bit for
bit, also across episode boundaries inside one video file and over several files."""

import importlib.util
import io
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from PIL import Image

from openram.data.lerobot import LeRobotDataset
from openram.data.libero_openpi import LiberoOpenpiDataset
from openram.data.requirements import DataRequirements
from openram.data.schema import validate_sample

spec = importlib.util.spec_from_file_location(
    "convert", Path(__file__).parents[2] / "scripts" / "convert_lerobot_v2_to_v30.py"
)
assert spec is not None and spec.loader is not None
convert = importlib.util.module_from_spec(spec)
sys.modules["convert"] = convert  # its worker pool pickles functions by module name
spec.loader.exec_module(convert)

LENGTHS = (3, 5, 4)
TASKS = ("open the drawer", "put the bowl on the plate")


def pixels(seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 256, (16, 16, 3), dtype=np.uint8)


def png(seed: int) -> dict:
    buf = io.BytesIO()
    Image.fromarray(pixels(seed)).save(buf, format="PNG")
    return {"bytes": buf.getvalue(), "path": None}


def make_v20(root: Path) -> None:
    (root / "meta").mkdir(parents=True)
    image = {"dtype": "image", "shape": [16, 16, 3], "names": ["height", "width", "channel"]}
    features = {"image": image, "wrist_image": image, "state": {"dtype": "float32", "shape": [8]},
                "actions": {"dtype": "float32", "shape": [7]}, "index": {"dtype": "int64", "shape": [1]},
                "task_index": {"dtype": "int64", "shape": [1]}}  # fmt: skip
    info = {"codebase_version": "v2.0", "robot_type": "panda", "fps": 10, "chunks_size": 2, "features": features,
            "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"}  # fmt: skip
    (root / "meta" / "info.json").write_text(json.dumps(info))
    tasks = [TASKS[e % 2] for e in range(len(LENGTHS))]
    episodes = [{"episode_index": e, "tasks": [tasks[e]], "length": n} for e, n in enumerate(LENGTHS)]
    (root / "meta" / "episodes.jsonl").write_text("".join(json.dumps(e) + "\n" for e in episodes))
    (root / "meta" / "tasks.jsonl").write_text("".join(json.dumps({"task_index": i, "task": t}) + "\n"
                                                       for i, t in enumerate(TASKS)))  # fmt: skip
    (root / "meta" / "stats.json").write_text('{"state": {"mean": [0.5]}}\n')
    start = 0
    for e, n in enumerate(LENGTHS):
        idx = np.arange(start, start + n)
        table = pa.table({
            "image": [png(int(i)) for i in idx], "wrist_image": [png(1000 + int(i)) for i in idx],
            "state": pa.array([[float(i)] * 8 for i in idx], pa.list_(pa.float32(), 8)),
            "actions": pa.array([[float(i)] * 6 + [1.0 - 2 * (i % 2)] for i in idx], pa.list_(pa.float32(), 7)),
            "index": idx, "task_index": [e % 2] * n,
        })  # fmt: skip
        path = root / f"data/chunk-{e // 2:03d}/episode_{e:06d}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, path, row_group_size=2)
        start += n


def _can_encode(codec: str) -> bool:
    if shutil.which("ffmpeg") is None:
        return False
    try:
        from torchcodec.decoders import VideoDecoder  # pyright: ignore[reportPrivateImportUsage]  # noqa: F401
    except Exception:
        return False
    encoders = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True).stdout
    return f" {convert.CODECS[codec]['args'][1]} " in encoders


@pytest.mark.parametrize(("codec", "per_file"), [("ffv1", 2), ("x264rgb", 2), ("ffv1", 1)])
def test_v30_copy_reads_every_frame_exactly(tmp_path, codec, per_file):
    """2 episodes per file: files (0, 1) and (2,), episode 1 inside file 0's videos; 1: a chunk rollover (chunks of 2
    files: chunk-001/file-000)."""
    if not _can_encode(codec):
        pytest.skip(f"ffmpeg with {codec} / torchcodec not available")
    src, dst = tmp_path / "v20", tmp_path / "v30"
    make_v20(src)
    convert.convert(src, dst, codec, episodes_per_file=per_file, workers=2)

    info = json.loads((dst / "meta" / "info.json").read_text())
    assert info["codebase_version"] == "v3.0" and info["total_frames"] == sum(LENGTHS)
    assert info["features"]["image"]["info"]["video.pix_fmt"] == convert.CODECS[codec]["pix_fmt"]
    assert (dst / "meta" / "stats.json").read_bytes() == (src / "meta" / "stats.json").read_bytes()
    assert pq.read_table(dst / "meta" / "tasks.parquet")["task_index"].to_pylist() == [0, 1]

    ds = LeRobotDataset(dst, {"image": [0], "wrist_image": [0], "state": [0], "actions": [0, 1, 2]})
    assert ds.episodes["videos/image/chunk_index"] == ([0, 0, 0] if per_file == 2 else [0, 0, 1])
    assert len(ds) == sum(LENGTHS)
    for i in range(len(ds)):
        item = ds[i]
        e = int(np.searchsorted(np.cumsum(LENGTHS), i, side="right"))
        assert item["task"] == TASKS[e % 2]
        assert torch.equal(item["image"][0], torch.from_numpy(pixels(i)))
        assert torch.equal(item["wrist_image"][0], torch.from_numpy(pixels(1000 + i)))
        assert item["state"][0, 0] == i
    end = ds[len(ds) - 1]  # the last frame of the last file: actions past the episode end repeat it
    assert end["actions"][:, 0].tolist() == [len(ds) - 1] * 3 and end["actions.is_pad"].tolist() == [False, True, True]
    # Episode 1 starts at frame 3 of file 0's videos: a window there must not reach into episode 0.
    item = LeRobotDataset(dst, {"image": [-1, 0, 1]})[3]
    assert item["image.is_pad"].tolist() == [True, False, False]
    assert torch.equal(item["image"], torch.from_numpy(np.stack([pixels(3), pixels(3), pixels(4)])))


def make_v21(root: Path, shift: float = 0.0, fps: int = 10) -> None:
    """The v2.0 dataset with each image key as one video per episode (LeRobot v2.1, as IPEC-COMMUNITY's LIBERO; FFV1
    here so the expected pixels are exact) and the `timestamp` column the readers seek with: `(i + shift) / fps`."""
    make_v20(root)
    info = json.loads((root / "meta" / "info.json").read_text())
    info["codebase_version"] = "v2.1"
    info["video_path"] = "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mkv"
    for key in ("image", "wrist_image"):
        info["features"][key]["dtype"] = "video"
    info["features"]["timestamp"] = {"dtype": "float32", "shape": [1]}
    (root / "meta" / "info.json").write_text(json.dumps(info))
    for path in sorted(root.glob("data/*/*.parquet")):
        table = pq.read_table(path)
        e = int(path.stem.split("_")[1])
        for key in ("image", "wrist_image"):
            video = root / info["video_path"].format(episode_chunk=e // 2, video_key=key, episode_index=e)
            convert.encode((np.asarray(Image.open(io.BytesIO(x["bytes"]))) for x in table[key].to_pylist()), video,
                           16, 16, fps, "ffv1")  # fmt: skip
        ts = pa.array(((np.arange(table.num_rows) + shift) / fps).astype(np.float32))
        pq.write_table(table.drop_columns(["image", "wrist_image"]).append_column("timestamp", ts), path)


def test_v21_video_source_reads_every_frame_exactly(tmp_path):
    """A v2.1 source (one video per episode) is decoded with PyAV as StarVLA's `torchvision_av` reader: frame i is the
    one nearest to `timestamp[i]`."""
    if not _can_encode("ffv1"):
        pytest.skip("ffmpeg with ffv1 / torchcodec not available")
    pytest.importorskip("av")
    src, dst = tmp_path / "v21", tmp_path / "v30"
    make_v21(src)
    convert.convert(src, dst, "ffv1", episodes_per_file=2, workers=2)
    ds = LeRobotDataset(dst, {"image": [0], "wrist_image": [0], "timestamp": [0]})
    assert len(ds) == sum(LENGTHS)
    for i in range(len(ds)):
        assert torch.equal(ds[i]["image"][0], torch.from_numpy(pixels(i)))
        assert torch.equal(ds[i]["wrist_image"][0], torch.from_numpy(pixels(1000 + i)))


def test_v21_frames_are_the_nearest_to_each_timestamp(tmp_path):
    """Timestamps 0.6 frames late: row i reads video frame i + 1 (the last row its own, the last frame)."""
    if not _can_encode("ffv1"):
        pytest.skip("ffmpeg with ffv1 / torchcodec not available")
    pytest.importorskip("av")
    make_v21(tmp_path / "v21", shift=0.6)
    convert.convert(tmp_path / "v21", tmp_path / "v30", "ffv1", episodes_per_file=2, workers=1)
    ds = LeRobotDataset(tmp_path / "v30", {"image": [0]})
    starts = np.cumsum((0, *LENGTHS))
    for i in range(len(ds)):
        e = int(np.searchsorted(starts, i, side="right")) - 1
        assert torch.equal(ds[i]["image"][0], torch.from_numpy(pixels(min(i + 1, int(starts[e + 1]) - 1))))


def test_v21_frames_the_reader_cannot_decode_are_listed(tmp_path):
    """A corrupt packet (FFV1 with slice CRCs, every frame a keyframe): one decoding pass fails, the per-row fallback
    reads the rest; the rows it cannot read are listed in meta/unreadable_frames.json: the corrupt frame and the one
    before it (the reader decodes one frame past its target to see the distance grow). The one before is stored as
    decoded (StarVLA 2318d9d's reader stops at it), the corrupt one black."""
    if not _can_encode("ffv1"):
        pytest.skip("ffmpeg with ffv1 / torchcodec not available")
    av = pytest.importorskip("av")
    src, dst = tmp_path / "v21", tmp_path / "v30"
    make_v21(src)
    video = src / "videos/chunk-000/image/episode_000001.mkv"  # episode 1 = frames 3..7
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "16x16", "-r", "10",
           "-i", "-", "-c:v", "ffv1", "-level", "3", "-slicecrc", "1", "-pix_fmt", "gbrp", "-g", "1", str(video)]  # fmt: skip
    subprocess.run(cmd, input=np.stack([pixels(i) for i in range(3, 8)]).tobytes(), check=True)
    with av.open(str(video)) as c:
        pos, size = [(p.pos, p.size) for p in c.demux(video=0) if p.size][2]
    data = bytearray(video.read_bytes())
    data[pos + size // 2 : pos + size] = bytes(size - size // 2)
    video.write_bytes(bytes(data))
    convert.convert(src, dst, "ffv1", episodes_per_file=2, workers=1)
    assert json.loads((dst / "meta" / "unreadable_frames.json").read_text()) == [["image", 1, 1], ["image", 1, 2]]
    ds = LeRobotDataset(dst, {"image": [0]})
    for i in range(len(ds)):
        want = np.zeros((16, 16, 3), np.uint8) if i == 5 else pixels(i)
        assert torch.equal(ds[i]["image"][0], torch.from_numpy(want)), i


def test_openpi_libero_samples_from_the_v30_copy_are_canonical(tmp_path):
    if not _can_encode("ffv1"):
        pytest.skip("ffmpeg with ffv1 / torchcodec not available")
    make_v20(tmp_path / "v20")
    convert.convert(tmp_path / "v20", tmp_path / "v30", "ffv1", episodes_per_file=2, workers=1)
    req = DataRequirements(fps=None, obs_offsets=(0,), action_horizon=4, camera_roles=("image", "wrist_image"),
                           needs_language=True)  # fmt: skip
    sample = LiberoOpenpiDataset(str(tmp_path / "v30"), req)[5]  # episode 1, frame 2 of 5
    validate_sample(sample, requirements=req, state_dim=8, action_dim=7, mode="train")
    assert sample["action"][:, -1].tolist() == [-1.0, 1.0, -1.0, -1.0]  # gripper kept as LIBERO's -1 / +1, edge-padded
    assert torch.equal(sample["observation.images.wrist_image"][0], torch.from_numpy(pixels(1005)))
