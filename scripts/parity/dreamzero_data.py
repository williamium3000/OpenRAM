"""DROID episodes of GEAR-Dreams/DreamZero-DROID-Data (LeRobot v2.0) as the DROID sim-eval client sends them."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import av
import numpy as np
import pandas as pd

CAMERAS = ("exterior_image_1_left", "exterior_image_2_left", "wrist_image_left")
# client key -> dataset camera (the server maps exterior_image_{0,1}_left to video.exterior_image_{1,2}_left)
CLIENT_KEYS = {
    "observation/exterior_image_0_left": "exterior_image_1_left",
    "observation/exterior_image_1_left": "exterior_image_2_left",
    "observation/wrist_image_left": "wrist_image_left",
}


def decode(path: Path) -> np.ndarray:
    with av.open(str(path)) as container:
        return np.stack([f.to_ndarray(format="rgb24") for f in container.decode(video=0)])


@dataclasses.dataclass
class Episode:
    frames: dict[str, np.ndarray]  # camera -> [T, 180, 320, 3] uint8
    state: np.ndarray  # [T, 14] float64: cartesian (6), gripper (1), joints (7)
    task: str

    def roboarena_obs(self, t: int, session: str) -> dict:
        obs = {key: self.frames[cam][t] for key, cam in CLIENT_KEYS.items()}
        obs["observation/joint_position"] = self.state[t, 7:14].astype(np.float64)
        obs["observation/cartesian_position"] = np.zeros((6,), dtype=np.float64)
        obs["observation/gripper_position"] = self.state[t, 6:7].astype(np.float64)
        obs["prompt"] = self.task
        obs["session_id"] = session
        return obs


def load_episode(root: Path, index: int) -> Episode:
    chunk = index // 1000
    df = pd.read_parquet(root / f"data/chunk-{chunk:03d}/episode_{index:06d}.parquet")
    frames = {
        cam: decode(root / f"videos/chunk-{chunk:03d}/observation.images.{cam}/episode_{index:06d}.mp4")
        for cam in CAMERAS
    }
    with open(root / "meta/episodes.jsonl") as f:
        for line in f:
            meta = json.loads(line)
            if meta["episode_index"] == index:
                break
    return Episode(frames, np.stack(df["observation.state"].to_numpy()), meta["tasks"][0])
