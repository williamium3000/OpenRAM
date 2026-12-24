"""Tests for the LeRobot v3.0 reader (`openram.data.lerobot`): integer frame windows with padding."""

import json
import shutil
import subprocess

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from openram.data.lerobot import LeRobotDataset

FPS = 10
LENGTHS = [5, 3]  # two episodes stored back to back in one data file and one video file


def _has_video_codec() -> bool:
    if shutil.which("ffmpeg") is None:
        return False
    try:  # torchcodec loads FFmpeg lazily on first use
        from torchcodec.decoders import VideoDecoder  # pyright: ignore[reportPrivateImportUsage]  # noqa: F401
    except Exception:
        return False
    return True


def _write_video(path, frames: torch.Tensor) -> None:
    """Losslessly encode uint8 frames [T, H, W, 3] with the ffmpeg CLI (torchcodec<0.7 has no encoder)."""
    _, h, w, _ = frames.shape
    cmd = ["ffmpeg", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}"]
    cmd += ["-r", str(FPS), "-i", "-", "-c:v", "libx264", "-qp", "0", "-pix_fmt", "yuv444p", str(path)]
    subprocess.run(cmd, input=frames.numpy().tobytes(), check=True)


def _frames() -> torch.Tensor:
    """Frame g is a flat gray image of value 20 g."""
    n = sum(LENGTHS)
    return (20 * torch.arange(n, dtype=torch.uint8))[:, None, None, None].expand(n, 16, 16, 3).contiguous()


def _write_dataset(root, with_video: bool, with_image: bool = False) -> None:
    n = sum(LENGTHS)
    starts = [0, LENGTHS[0]]
    features = {
        "observation.state": {"dtype": "float32", "shape": [2]},
        "action": {"dtype": "float32", "shape": [1]},
        "timestamp": {"dtype": "float32", "shape": [1]},
        "frame_index": {"dtype": "int64", "shape": [1]},
        "episode_index": {"dtype": "int64", "shape": [1]},
        "index": {"dtype": "int64", "shape": [1]},
        "task_index": {"dtype": "int64", "shape": [1]},
    }
    if with_video:
        features["observation.images.cam"] = {"dtype": "video", "shape": [16, 16, 3]}
    if with_image:
        features["observation.images.cam"] = {"dtype": "image", "shape": [16, 16, 3]}
    info = {
        "codebase_version": "v3.0",
        "fps": FPS,
        "total_episodes": len(LENGTHS),
        "total_frames": n,
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
        "features": features,
    }
    (root / "meta" / "episodes" / "chunk-000").mkdir(parents=True)
    (root / "data" / "chunk-000").mkdir(parents=True)
    (root / "meta" / "info.json").write_text(json.dumps(info))
    pq.write_table(
        pa.table({"task_index": [0, 1], "__index_level_0__": ["pick", "place"]}), root / "meta" / "tasks.parquet"
    )

    episodes = {
        "episode_index": [0, 1],
        "data/chunk_index": [0, 0],
        "data/file_index": [0, 0],
        "dataset_from_index": starts,
        "dataset_to_index": [s + length for s, length in zip(starts, LENGTHS, strict=True)],
        "tasks": [["pick"], ["place"]],
        "length": LENGTHS,
    }
    if with_video:
        episodes["videos/observation.images.cam/chunk_index"] = [0, 0]
        episodes["videos/observation.images.cam/file_index"] = [0, 0]
        episodes["videos/observation.images.cam/from_timestamp"] = [s / FPS for s in starts]
        episodes["videos/observation.images.cam/to_timestamp"] = [
            (s + ln) / FPS for s, ln in zip(starts, LENGTHS, strict=True)
        ]
    pq.write_table(pa.table(episodes), root / "meta" / "episodes" / "chunk-000" / "file-000.parquet")

    # Global row g stores state [g, -g] and action [10 g], so every lookup is checkable.
    rows = torch.arange(n, dtype=torch.float32)
    data = {
        "observation.state": torch.stack([rows, -rows], 1).tolist(),
        "action": (10 * rows)[:, None].tolist(),
        "timestamp": [float(f) / FPS for ln in LENGTHS for f in range(ln)],
        "frame_index": [f for ln in LENGTHS for f in range(ln)],
        "episode_index": [e for e, ln in enumerate(LENGTHS) for _ in range(ln)],
        "index": list(range(n)),
        "task_index": [e for e, ln in enumerate(LENGTHS) for _ in range(ln)],
    }
    if with_image:
        from torchvision.io import encode_png

        data["observation.images.cam"] = [
            {"bytes": bytes(encode_png(f.permute(2, 0, 1)).numpy()), "path": f"frame_{g:06d}.png"}
            for g, f in enumerate(_frames())
        ]
    pq.write_table(pa.table(data), root / "data" / "chunk-000" / "file-000.parquet")

    if with_video:
        path = root / "videos" / "observation.images.cam" / "chunk-000" / "file-000.mp4"
        path.parent.mkdir(parents=True)
        _write_video(path, _frames())


@pytest.fixture
def root(tmp_path):
    _write_dataset(tmp_path, with_video=False)
    return tmp_path


def test_length_and_metadata(root):
    ds = LeRobotDataset(root, {"action": (0,)})
    assert len(ds) == sum(LENGTHS)
    assert ds.fps == FPS


def test_window_inside_episode(root):
    ds = LeRobotDataset(root, {"observation.state": (-1, 0), "action": (0, 1, 2)})
    item = ds[1]  # episode 0, frame 1
    assert item["observation.state"].tolist() == [[0.0, 0.0], [1.0, -1.0]]
    assert item["action"].squeeze(-1).tolist() == [10.0, 20.0, 30.0]
    assert not item["action.is_pad"].any() and not item["observation.state.is_pad"].any()
    assert (item["episode_index"], item["frame_index"], item["task"]) == (0, 1, "pick")


def test_window_is_padded_at_episode_edges_by_repeating_the_edge_frame(root):
    ds = LeRobotDataset(root, {"observation.state": (-2, -1, 0), "action": (0, 1, 2, 3)})
    item = ds[6]  # episode 1 (global rows 5..7), frame 1
    # History reaches before the episode start: padded with the first frame, never with episode 0.
    assert item["observation.state"][:, 0].tolist() == [5.0, 5.0, 6.0]
    assert item["observation.state.is_pad"].tolist() == [True, False, False]
    # Actions run past the episode end: padded with the last frame.
    assert item["action"].squeeze(-1).tolist() == [60.0, 70.0, 70.0, 70.0]
    assert item["action.is_pad"].tolist() == [False, False, True, True]
    assert item["task"] == "place"


def test_inconsistent_episode_metadata_is_rejected(root):
    # lerobot #5039: episode metadata pointing past the data must fail loudly, not return wrong frames.
    path = root / "meta" / "episodes" / "chunk-000" / "file-000.parquet"
    table = pq.read_table(path).to_pydict()
    table["length"][1] = 4
    pq.write_table(pa.table(table), path)
    with pytest.raises(ValueError, match="episode 1"):
        LeRobotDataset(root, {"action": (0,)})


def test_unknown_key_rejected(root):
    with pytest.raises(KeyError, match=r"observation\.images\.nope"):
        LeRobotDataset(root, {"observation.images.nope": (0,)})


@pytest.mark.skipif(not _has_video_codec(), reason="torchcodec with FFmpeg not available")
def test_video_frames_by_integer_index(tmp_path):
    _write_dataset(tmp_path, with_video=True)
    ds = LeRobotDataset(tmp_path, {"observation.images.cam": (-1, 0, 2)})
    item = ds[6]  # episode 1 starts at video frame 5; frame 1 -> file frames 5, 6, 7 (pad)
    frames = item["observation.images.cam"]
    assert frames.shape == (3, 16, 16, 3) and frames.dtype == torch.uint8
    assert frames.float().mean(dim=(1, 2, 3)).round().tolist() == [100.0, 120.0, 140.0]
    assert item["observation.images.cam.is_pad"].tolist() == [False, False, True]


@pytest.fixture
def image_root(tmp_path):
    _write_dataset(tmp_path, with_video=False, with_image=True)
    return tmp_path


def test_image_frames_by_index_with_padding(image_root):
    ds = LeRobotDataset(image_root, {"observation.images.cam": (-1, 0), "action": (0,)})
    item = ds[5]  # episode 1, frame 0: history padded with the episode's first frame
    assert item["observation.images.cam"].shape == (2, 16, 16, 3)
    assert item["observation.images.cam"].dtype == torch.uint8
    assert torch.equal(item["observation.images.cam"], _frames()[[5, 5]])
    assert item["observation.images.cam.is_pad"].tolist() == [True, False]
    assert torch.equal(
        LeRobotDataset(image_root, {"observation.images.cam": (0,)})[3]["observation.images.cam"], _frames()[[3]]
    )


def test_stale_image_cache_is_rebuilt(image_root):
    # the data changed after the cache was built (e.g. the dataset was re-fetched): the cache must not serve old frames
    LeRobotDataset(image_root, {"observation.images.cam": (0,)})  # builds the cache
    cache = image_root / "cache" / "observation.images.cam.arrow"
    schema = pa.schema([("bytes", pa.binary())])
    with pa.OSFile(str(cache), "wb") as f, pa.ipc.new_file(f, schema) as writer:
        writer.write_batch(pa.record_batch([pa.array([b"x"])], schema=schema))  # wrong length
    again = LeRobotDataset(image_root, {"observation.images.cam": (0,)})
    assert torch.equal(again[3]["observation.images.cam"], _frames()[[3]])


def test_image_cache_is_reused(image_root):
    ds = LeRobotDataset(image_root, {"observation.images.cam": (0,)})
    cache = image_root / "cache" / "observation.images.cam.arrow"
    assert cache.exists()
    stamp = cache.stat().st_mtime_ns
    again = LeRobotDataset(image_root, {"observation.images.cam": (0,)})
    assert cache.stat().st_mtime_ns == stamp  # built once, memory-mapped afterwards
    assert torch.equal(again[0]["observation.images.cam"], ds[0]["observation.images.cam"])
