# Ported from Cosmos Policy (github.com/NVlabs/cosmos-policy @18a2acc, Apache-2.0): cosmos_policy/experiments/robot/
# {cosmos_utils.py (get_action, prepare_images_for_model, apply_image_transforms, rescale_proprio, unnormalize_actions),
# libero/run_libero_eval.py (prepare_observation)}, cosmos_policy/datasets/dataset_utils.py.
"""Cosmos Policy processor: canonical samples -> the reference's model inputs, bit-identical to its LIBERO eval.

- Images (eval, `get_action`): the LIBERO renders flipped vertically (the env adapter rotates them 180 degrees, so a
  horizontal flip here), JPEG-compressed at quality 95 and decoded (PIL), PIL-resized to `image_size` (bicubic), then
  the test-time stand-in of the training crop: a center crop of 90% area resized back (torchvision, antialiased).
- Video: the image sequence the latent frames are made of (`CosmosPolicyConfig.frames`), each image repeated 4 times
  (one latent frame per image; the first, blank frame alone), uint8 [3, 1 + 4 * (state_t - 1), H, W].
- Proprio (`meta.robot_states`: gripper qpos, eef position, eef quaternion, float64 as the simulator returns
  it): min / max to [-1, 1] in float64, then bf16. Actions back from [-1, 1] as the reference's numpy (float32, then
  float64 with the stats).
- Text: T5-11B embeddings [512, 1024] looked up by instruction in the released table (`libero_t5_embeddings.pkl`).
- Training (`mode="train"`): samples already in the policy's input format (`TRAIN_KEYS`, from the reference's LIBERO
  dataset: scripts/parity/cosmos_policy_train*.py), stacked; the dataset pipeline itself is not ported.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from safetensors.torch import load_file, save_file

from openram.models.cosmos_policy.configuration_cosmos_policy import CosmosPolicyConfig
from openram.processing_utils import PolicyProcessor

TEXT_EMBEDDINGS_NAME = "text_embeddings.safetensors"
TRAIN_KEYS = (
    "video",
    "text_embeddings",
    "actions",
    "proprio",
    "future_proprio",
    "value",
    "world_model",
    "value_sample",
)


def jpeg(image: np.ndarray, quality: int = 95) -> np.ndarray:
    """`apply_jpeg_compression_np` on one uint8 [H, W, 3] image."""
    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    return np.array(Image.open(buffer))


def eval_image(image: np.ndarray, size: int) -> torch.Tensor:
    """One camera's eval preprocessing (`prepare_images_for_model`, `use_jpeg_compression`, `trained_with_image_aug`):
    uint8 [H, W, 3] (already flipped upright) -> uint8 [3, size, size]."""
    image = jpeg(image)
    if image.shape[:2] != (size, size):
        image = np.array(Image.fromarray(image).resize((size, size)))
    x = torch.from_numpy(image).permute(2, 0, 1)
    crop = int(size * 0.9**0.5)  # the training crops keep 90% of the area
    return TF.resize(TF.center_crop(x, [crop]), [size, size], antialias=True)


class CosmosPolicyProcessor(PolicyProcessor):
    config_class = CosmosPolicyConfig
    config: CosmosPolicyConfig

    def __init__(self, config: CosmosPolicyConfig, stats=None, *, text_embeddings: dict[str, torch.Tensor]):
        super().__init__(config, stats)
        self.text_embeddings = text_embeddings

    def _stats(self, s: dict[str, Any], feature: str) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.stats is not None
        st = self.stats[s["embodiment"]][feature]
        return st["min"].double(), st["max"].double()

    def video(self, images: dict[str, torch.Tensor]) -> torch.Tensor:
        """Per-role uint8 images [3, H, W] (roles of `config.frames`; "blank" ones are zeros) -> [3, T, H, W]."""
        blank = torch.zeros_like(next(iter(images.values())))
        frames = [images.get(role, blank) for role in self.config.frames]
        return torch.stack([blank] + [f for f in frames for _ in range(4)], dim=1)

    def __call__(self, samples: list[dict[str, Any]], mode: Literal["train", "infer"]) -> dict[str, torch.Tensor]:
        if (
            mode == "train"
        ):  # samples already in the policy's input format (the reference dataset's, see docs), stacked
            return {k: torch.stack([s[k] for s in samples]) for k in TRAIN_KEYS}
        c = self.config
        videos, proprio = [], []
        for s in samples:
            images = {}
            for role, cam in (("wrist", "wrist_image"), ("primary", "image")):
                frame = s[f"observation.images.{cam}"][-1].numpy()[:, ::-1]  # rotated 180 -> flipped vertically
                images[role] = images[f"future_{role}"] = eval_image(np.ascontiguousarray(frame), c.image_size)
            videos.append(self.video(images))
            lo, hi = self._stats(s, "meta.robot_states")
            p = 2 * ((s["meta.robot_states"][-1].double() - lo) / (hi - lo)) - 1
            proprio.append(p.to(torch.bfloat16))
        text = torch.stack([self.text_embeddings[s["task"]] for s in samples])
        return {"video": torch.stack(videos), "proprio": torch.stack(proprio), "text_embeddings": text}

    def postprocess_actions(self, actions: torch.Tensor, samples: list[dict[str, Any]]) -> torch.Tensor:
        """[-1, 1] -> LIBERO env actions (float64; gripper continuous, -1 open / +1 close: sent as is)."""
        out = []
        for a, s in zip(actions.float().cpu(), samples, strict=True):
            lo, hi = self._stats(s, "action")
            out.append(((a + 1) * 0.5).double() * (hi - lo) + lo)
        return torch.stack(out)

    def save_extra(self, save_directory: Path) -> None:
        save_file(
            {k: v.contiguous() for k, v in self.text_embeddings.items()}, str(save_directory / TEXT_EMBEDDINGS_NAME)
        )

    @classmethod
    def load_extra_kwargs(cls, path: Path) -> dict[str, Any]:
        return {"text_embeddings": load_file(str(path / TEXT_EMBEDDINGS_NAME))}
