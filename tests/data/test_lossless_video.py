"""The training copies' lossless video (DESIGN §3: FFV1, RGB pixel format, as scripts/convert_lerobot_v2_to_v30.py
--codec ffv1 writes it) must decode bit for bit with torchcodec: guards a changed ffmpeg / torchcodec on any host. Skips
only without ffmpeg or torchcodec; a missing encoder fails."""

import importlib.util
import shutil
import subprocess
from pathlib import Path

import pytest
import torch

spec = importlib.util.spec_from_file_location(
    "convert", Path(__file__).parents[2] / "scripts" / "convert_lerobot_v2_to_v30.py"
)
assert spec is not None and spec.loader is not None
convert = importlib.util.module_from_spec(spec)
spec.loader.exec_module(convert)


def _has_torchcodec() -> bool:
    try:
        from torchcodec.decoders import VideoDecoder  # pyright: ignore[reportPrivateImportUsage]  # noqa: F401
    except Exception:
        return False
    return True


@pytest.mark.skipif(
    shutil.which("ffmpeg") is None or not _has_torchcodec(), reason="ffmpeg / torchcodec not available"
)
def test_ffv1_rgb_round_trips_exactly(tmp_path):
    from torchcodec.decoders import VideoDecoder  # pyright: ignore[reportPrivateImportUsage]

    frames = torch.randint(0, 256, (24, 32, 48, 3), dtype=torch.uint8, generator=torch.Generator().manual_seed(0))
    path = tmp_path / f"v.{convert.CODECS['ffv1']['ext']}"
    cmd = ["ffmpeg", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "48x32", "-r", "10", "-i", "-"]
    subprocess.run([*cmd, *convert.CODECS["ffv1"]["args"], str(path)], input=frames.numpy().tobytes(), check=True)
    order = torch.randperm(24, generator=torch.Generator().manual_seed(1)).tolist()  # random access, as training reads
    decoded = VideoDecoder(str(path)).get_frames_at(indices=order).data.permute(0, 2, 3, 1)
    assert torch.equal(decoded, frames[order])
