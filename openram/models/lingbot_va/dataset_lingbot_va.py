# Ported from LingBot-VA (github.com/Robbyant/lingbot-va @7c6ffa9, Apache-2.0):
# wan_va/dataset/lerobot_latent_dataset.py (`LatentLeRobotDataset`).
"""LingBot-VA's post-training set: one sample per episode segment (`action_config` in meta/episodes.jsonl) of a LeRobot
v2.1 dataset with the precomputed VAE latents per camera (`latents/chunk-XXX/<camera>/episode_<i>_<start>_<end>.pth`:
latent [(f h w), 48] bf16, the task's UMT5 embedding, the sampled `frame_ids`), as the reference's dataset yields it:
`latents` [48, F, H, cameras x W] (the cameras side by side in width), `text_emb` [512, 4096] (with probability
`cfg_prob` the empty prompt's), `actions` / `actions_mask` [action_dim, F, 4 * stride, 1] (the actions from
`frame_ids[0]`, prefixed by 4 * stride zero actions, cut to the latent frames, quantile-normalized in float64 over the
whole layout, clipped to +-1.5, unused channels masked to -0.0 as the reference's arithmetic leaves them).
`LingBotVAProcessor(mode="train")` takes these samples."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

from openram.models.lingbot_va.configuration_lingbot_va import LingBotVAConfig


class LingBotLatentDataset(torch.utils.data.Dataset):
    def __init__(self, root: str | Path, config: LingBotVAConfig, empty_emb: torch.Tensor, cfg_prob: float):
        self.root, self.config, self.empty_emb, self.cfg_prob = Path(root), config, empty_emb, cfg_prob
        info = json.loads((self.root / "meta/info.json").read_text())
        self.chunks_size = info["chunks_size"]
        self.segments = []
        for line in (self.root / "meta/episodes.jsonl").read_text().splitlines():
            ep = json.loads(line)
            for seg in ep["action_config"]:
                key = (ep["episode_index"], seg["start_frame"], seg["end_frame"])
                if all(self._latent_file(cam, *key).exists() for cam in config.cameras):
                    self.segments.append(key)
        a = config.transformer.action_dim
        layout = np.full(a, len(config.used_action_channels))  # the reference's `inverse_used_action_channel_ids`
        layout[list(config.used_action_channels)] = np.arange(len(config.used_action_channels))
        self.layout = layout
        q01, q99 = np.zeros(a), np.zeros(a)  # (`norm_stat`: the used channels' quantiles, zeros elsewhere)
        q01[list(config.used_action_channels)], q99[list(config.used_action_channels)] = (
            config.action_q01,
            config.action_q99,
        )
        self.q01, self.q99 = q01[None], q99[None]

    def _latent_file(self, camera: str, episode: int, start: int, end: int) -> Path:
        chunk = episode // self.chunks_size
        name = f"episode_{episode:06d}_{start}_{end}.pth"
        return self.root / f"latents/chunk-{chunk:03d}/observation.images.{camera}" / name

    def __len__(self) -> int:
        return len(self.segments)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        episode, start, end = self.segments[idx]
        data = [
            torch.load(self._latent_file(cam, episode, start, end), weights_only=False) for cam in self.config.cameras
        ]
        latents = torch.cat(
            [d["latent"].view(d["latent_num_frames"], d["latent_height"], d["latent_width"], -1) for d in data], dim=2
        )
        text_emb = data[0]["text_emb"]
        if torch.rand(1).item() < self.cfg_prob:
            text_emb = self.empty_emb
        chunk = episode // self.chunks_size
        path = self.root / f"data/chunk-{chunk:03d}/episode_{episode:06d}.parquet"
        action = np.array(pq.read_table(path, columns=["action"]).column("action").to_pylist()[start:end], np.float32)
        actions, mask = self.actions(action, start, data[0]["frame_ids"])
        return {"latents": latents.permute(3, 0, 1, 2), "text_emb": text_emb, "actions": actions, "actions_mask": mask}

    def actions(self, action: np.ndarray, start: int, frame_ids: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        """`_action_post_process` (its numpy arithmetic: float32 actions, float64 normalization)."""
        stride = int(frame_ids[1] - frame_ids[0])
        action = np.pad(action[int(frame_ids[0] - start) :], ((stride * 4, 0), (0, 0)))
        frames = (len(frame_ids) - 1) // 4 + 1
        action = action[: frames * stride * 4]
        mask = np.pad(np.ones_like(action, dtype="bool"), ((0, 0), (0, 1)))[:, self.layout]
        action = np.pad(action, ((0, 0), (0, 1)))[:, self.layout]
        action = np.clip((action - self.q01) / (self.q99 - self.q01 + 1e-6) * 2.0 - 1.0, -1.5, 1.5)
        shape = (frames, -1, action.shape[1])  # "(f n) c -> c f n 1"
        action = action.reshape(shape).transpose(2, 0, 1)[..., None]
        mask = mask.reshape(shape).transpose(2, 0, 1)[..., None]
        action = action * mask
        return torch.from_numpy(action).float(), torch.from_numpy(mask).bool()
