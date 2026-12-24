# Ported from Cosmos Policy (github.com/NVlabs/cosmos-policy @18a2acc, Apache-2.0): cosmos_policy/datasets/
# {libero_dataset.py (LIBERODataset), dataset_common.py, dataset_utils.py}.
"""Cosmos Policy's LIBERO training set (`nvidia/LIBERO-Cosmos-Policy`), samples as the reference's `LIBERODataset`
yields them (the configuration of `cosmos_predict2_2b_480p_libero`), in `CosmosPolicyProcessor(mode="train")`'s format.

- Sources: `success_only/<suite>_regen/*.hdf5` (the demos, re-rendered at 256; `data/demo_<i>`), and `all_episodes/`
  (policy rollouts, one hdf5 per episode, successes and failures). Actions / proprio (`robot_states`, rollouts'
  `proprio`) read as float32 and min / max normalized to [-1, 1] in float64 with `success_only/dataset_statistics.json`.
- An epoch is the reference's layout `[demos][successful rollout steps][failed rollout steps]`, each part scaled so
  that half the samples are demos and half of the rollout ones successful (`calculate_epoch_structure`); index i of a
  part is its (i mod steps)-th step.
- A rollout sample is a world-model sample or (with p 0.5, Python's `random`) a value-function sample; demos neither.
- Per sample (step t of an episode of n steps, future f = min(t + 16, n - 1)): `video` uint8 [3, 33, 224, 224], the
  images blank, (proprio blank, wrist_t, primary_t, action blank, future proprio blank, wrist_f, primary_f, value
  blank) x 4, PIL-resized from 256 and augmented alike ("stronger": crop of 90% area, rotation, color jitter; torch's
  global RNG); `actions` the 16 actions from t (the last one repeated past the end); `proprio` / `future_proprio` at
  t / f; `value` the discounted return (gamma 0.99, terminal reward 1 if successful else 0, rescaled to [-1, 1]) at f;
  `text_embeddings` the T5 embedding of the instruction (`success_only/t5_embeddings.pkl`). Floats in bf16, as the
  reference's training batches (its `LowPrecisionCallback`).

Files are taken in `os.walk` order as the reference's (`get_hdf5_files`): a part with more samples than steps (here the
failed rollouts, 62,506 steps for 275,313 samples) repeats its first steps once more per epoch, so the order decides
which (identical to the reference's on the same file system). One difference, none in the samples: images are decoded
when a sample needs them (the reference decodes every demo into RAM, ~100 GB, and reads a rollout's whole episode per
sample).
"""

from __future__ import annotations

import io
import json
import os
import pickle
import random
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch
from PIL import Image
from torchvision import transforms as T
from torchvision.transforms import functional as F

CHUNK, GAMMA, DUPLICATES = 16, 0.99, 4
P_DEMO, P_SUCCESS = 0.5, 0.5  # demos among samples, successful among rollout samples


# Copied from cosmos_policy/datasets/dataset_common.py compute_monte_carlo_returns
def monte_carlo_returns(num_steps: int, terminal_reward: float, gamma: float) -> np.ndarray:
    rewards = np.zeros(num_steps, dtype=np.float32)
    rewards[-1] = terminal_reward
    returns = np.zeros_like(rewards)
    g = 0.0
    for t in reversed(range(num_steps)):
        g = rewards[t] + gamma * g
        returns[t] = g
    return 2 * returns / terminal_reward - 1 if terminal_reward > 0 else 2 * returns - 1


# Copied from cosmos_policy/datasets/dataset_common.py calculate_epoch_structure (the branch with rollouts and
# 0 < probabilities < 1)
def epoch_structure(demo: int, success: int, failure: int, p_demo: float, p_success: float) -> tuple[int, int, int]:
    """(demo, successful rollout, failed rollout) sample counts of an epoch."""
    s_new, f_new = int(failure * p_success / (1 - p_success)), int(success * (1 - p_success) / p_success)
    success, failure = (s_new, failure) if success < s_new else (success, f_new)
    r = success + failure
    d_new, r_new = int(r * p_demo / (1 - p_demo)), int(demo * (1 - p_demo) / p_demo)
    if demo < d_new:
        return d_new, success, failure
    return demo, int(r_new * p_success), int(r_new * (1 - p_success))


# Copied from cosmos_policy/datasets/dataset_utils.py apply_image_aug (stronger=True)
def augment(images: torch.Tensor) -> torch.Tensor:
    """uint8 [C, T, H, W]: one random crop (90% area) / rotation / color jitter for all images; runs of identical
    consecutive images are augmented once."""
    _, _, H, W = images.shape
    images = images.permute(1, 0, 2, 3)
    groups, i = [], 0
    while i < len(images):
        start = i
        while i + 1 < len(images) and torch.equal(images[i], images[i + 1]):
            i += 1
        groups.append((start, i + 1 - start))
        i += 1
    i, j, h, w = T.RandomResizedCrop.get_params(img=torch.zeros(H, W), scale=[0.9, 0.9], ratio=[1.0, 1.0])
    angle = torch.FloatTensor(1).uniform_(-5, 5).item()
    brightness = torch.FloatTensor(1).uniform_(0.7, 1.3).item()
    contrast = torch.FloatTensor(1).uniform_(0.6, 1.4).item()
    saturation = torch.FloatTensor(1).uniform_(0.5, 1.5).item()
    hue = torch.FloatTensor(1).uniform_(-0.05, 0.05).item()
    out = []
    for start, size in groups:
        img = F.resized_crop(images[start], i, j, h, w, size=[H, W], antialias=True)
        img = F.rotate(img, angle, expand=False)
        img = F.adjust_brightness(img, brightness)
        img = F.adjust_contrast(img, contrast)
        img = F.adjust_saturation(img, saturation)
        img = F.adjust_hue(img, hue)
        out += [img] * size
    return torch.stack(out).permute(1, 0, 2, 3)


# Copied from cosmos_policy/datasets/dataset_utils.py preprocess_image + resize_images (augmented, not normalized)
def preprocess(images: np.ndarray, size: int) -> torch.Tensor:
    """uint8 [T, H, W, 3] -> PIL-resized to size (if not already), augmented, uint8 [3, T, size, size]."""
    if images.shape[1:] != (size, size, 3):
        images = np.stack([np.array(Image.fromarray(x).resize((size, size))) for x in images])
    return augment(torch.from_numpy(np.transpose(images, (3, 0, 1, 2))))


def decode(jpeg: np.ndarray) -> np.ndarray:
    return np.array(Image.open(io.BytesIO(jpeg.tobytes()))).astype(np.uint8)


def command_from_filename(path: Path) -> str:
    """`LIVING_ROOM_SCENE2_put_both_..._demo.hdf5` -> "put both ...": the words after the last *SCENE* one."""
    command = ""
    for w in path.name[:-10].split("_"):
        command = "" if "SCENE" in w else command + w + " "
    return command[:-1]


# Copied from cosmos_policy/datasets/dataset_utils.py get_hdf5_files (is_train=None)
def hdf5_files(data_dir: Path) -> list[Path]:
    return [Path(root, f) for root, _, files in os.walk(data_dir, followlinks=True) for f in files
            if f.lower().endswith((".h5", ".hdf5", ".he5"))]  # fmt: skip


def _check_lengths(path: Path, n: int, *arrays) -> None:
    """The reference takes an episode's length from its primary images and indexes the rest with it."""
    if any(len(a) != n for a in arrays):
        raise ValueError(f"{path}: {n} primary images but lengths {[len(a) for a in arrays]}")


class CosmosLiberoDataset(torch.utils.data.Dataset):
    def __init__(self, root: str | Path, image_size: int = 224):
        root = Path(root)
        demos_dir = root / "success_only"
        stats = {k: np.array(v) for k, v in json.loads((demos_dir / "dataset_statistics.json").read_text()).items()}
        norm = lambda x, k: 2 * ((x - stats[f"{k}_min"]) / (stats[f"{k}_max"] - stats[f"{k}_min"])) - 1  # noqa: E731
        with open(demos_dir / "t5_embeddings.pkl", "rb") as f:
            self.text = {k: v.reshape(v.shape[-2:]) for k, v in pickle.load(f).items()}
        self.image_size = image_size
        # episodes: (file, demo group or None for a rollout, command, actions, proprio, returns)
        self.episodes: list[tuple[Path, str | None, str, np.ndarray, np.ndarray, np.ndarray]] = []
        parts: dict[str, list[tuple[int, int]]] = {"demo": [], "success": [], "failure": []}  # (episode, step)
        for path in hdf5_files(demos_dir):
            f: Any
            with h5py.File(path, "r") as f:
                for key in sorted(f["data"], key=lambda k: int(k.split("_")[1])):
                    g = f[f"data/{key}"]
                    n = len(g["obs/agentview_rgb_jpeg"])
                    actions, proprio = g["actions"][:].astype(np.float32), g["robot_states"][:].astype(np.float32)
                    _check_lengths(path, n, actions, proprio, g["obs/eye_in_hand_rgb_jpeg"])
                    parts["demo"] += [(len(self.episodes), t) for t in range(n)]
                    self.episodes.append((path, f"data/{key}", command_from_filename(path), norm(actions, "actions"),
                                          norm(proprio, "proprio"), monte_carlo_returns(n, 1.0, GAMMA)))  # fmt: skip
        for path in hdf5_files(root / "all_episodes"):
            with h5py.File(path, "r") as f:
                n, success = len(f["primary_images_jpeg"]), bool(f.attrs["success"])
                actions, proprio = f["actions"][:].astype(np.float32), f["proprio"][:].astype(np.float32)
                _check_lengths(path, n, actions, proprio, f["wrist_images_jpeg"])
                parts["success" if success else "failure"] += [(len(self.episodes), t) for t in range(n)]
                self.episodes.append((path, None, str(f.attrs["task_description"]), norm(actions, "actions"),
                                      norm(proprio, "proprio"), monte_carlo_returns(n, float(success), GAMMA)))  # fmt: skip
        self.parts = parts
        self.counts = epoch_structure(
            len(parts["demo"]), len(parts["success"]), len(parts["failure"]), P_DEMO, P_SUCCESS
        )

    def __len__(self) -> int:
        return sum(self.counts)

    def locate(self, idx: int) -> tuple[str, int, int]:
        """Sample index -> (part, episode, step), as the reference's `determine_sample_type` + step maps."""
        for part, count in zip(self.parts, self.counts, strict=True):
            if idx < count:
                return part, *self.parts[part][idx % len(self.parts[part])]
            idx -= count
        raise IndexError(idx)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        part, e, t = self.locate(idx)
        path, group, command, actions, proprio, returns = self.episodes[e]
        value_sample = part != "demo" and not random.random() < 0.5  # (world-model sample otherwise)
        n = len(actions)
        f = min(t + CHUNK, n - 1)
        h5: Any
        with h5py.File(path, "r") as h5:
            if group is not None:
                primary, wrist = h5[f"{group}/obs/agentview_rgb_jpeg"], h5[f"{group}/obs/eye_in_hand_rgb_jpeg"]
            else:
                primary, wrist = h5["primary_images_jpeg"], h5["wrist_images_jpeg"]
            images = {k: (decode(primary[k]), decode(wrist[k])) for k in {t, f}}
        blank = np.zeros_like(images[t][0])
        frames = (blank, images[t][1], images[t][0], blank, blank, images[f][1], images[f][0], blank)
        video = preprocess(
            np.concatenate([blank[None]] + [np.stack([x] * DUPLICATES) for x in frames]), self.image_size
        )
        chunk = actions[t : t + CHUNK]
        chunk = np.concatenate([chunk, np.tile(actions[-1], (CHUNK - len(chunk), 1))])
        bf16 = lambda x: torch.as_tensor(x).to(torch.bfloat16)  # noqa: E731
        return {
            "video": video,
            "text_embeddings": self.text[command],
            "actions": bf16(chunk),
            "proprio": bf16(proprio[t]),
            "future_proprio": bf16(proprio[f]),
            "value": bf16(returns[f]),
            "world_model": torch.tensor(int(part != "demo" and not value_sample)),
            "value_sample": torch.tensor(int(value_sample)),
        }
