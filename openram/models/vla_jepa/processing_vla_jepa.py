"""VLA-JEPA processor: the CoT prompt with the world model's action tokens and the head's embodied tokens through
Qwen3-VL's chat arithmetic, and V-JEPA 2's video preprocessing (transformers 4.57.0 `VJEPA2VideoProcessor`:
shortest edge to `crop x 256 / 224` bilinear-antialias on uint8, center crop, rescale + ImageNet-normalize fused).
Training mirrors the reference loader (`LeRobotMixtureDataset.__getitem__`): each camera's clip (t = 0 and the
`num_frames - 1` future frames) cv2 INTER_LINEAR to `video_size` per frame, the VLM images = PIL bicubic of each
resized clip's first frame to `image_size`, the actions min_max-normalized in float64 where masked and rounded
through float16 (as its `astype`), the state raw through float16. Inference mirrors the reference LIBERO client
(`M1Inference`): cv2 INTER_AREA to 224, no videos, the chunk clipped, the gripper thresholded at 0.5, un-normalized
where masked."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import torchvision.transforms.v2.functional as TF
from torchvision.transforms.v2.functional import InterpolationMode

from openram.data.stats import NormStats
from openram.models.backbone.qwen3_vl import Qwen3VLProcessor
from openram.models.vla_jepa.configuration_vla_jepa import VLAJEPAConfig
from openram.processing_utils import PolicyProcessor

TOKENIZER_FILE = "tokenizer.json"
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# Copied from the reference LIBERO client examples/LIBERO/eval_libero.py:293 (itself from robosuite transform_utils)
def quat2axisangle(quat: np.ndarray) -> np.ndarray:
    """xyzw quaternion -> axis-angle. Clips quat[3] to [-1, 1] in place, as the original."""
    if quat[3] > 1.0:
        quat[3] = 1.0
    elif quat[3] < -1.0:
        quat[3] = -1.0
    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        return np.zeros(3)
    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


class VLAJEPAProcessor(PolicyProcessor):
    config_class = VLAJEPAConfig
    config: VLAJEPAConfig

    def __init__(self, config: VLAJEPAConfig, stats: NormStats | None = None, *, tokenizer_file: str | Path):
        super().__init__(config, stats)
        self.tokenizer_file = Path(tokenizer_file)
        self.vlm = Qwen3VLProcessor(tokenizer_file, config.backbone)

    def save_extra(self, save_directory: Path) -> None:
        (save_directory / TOKENIZER_FILE).write_bytes(self.tokenizer_file.read_bytes())

    @classmethod
    def load_extra_kwargs(cls, path: Path) -> dict[str, Any]:
        return {"tokenizer_file": path / TOKENIZER_FILE}

    def prompt(self, instruction: str) -> str:
        """The CoT prompt: {instruction}, then {actions} = the first `wm.steps - 1` action tokens each repeated
        `wm.action_tokens` times, then {e_actions} = `embodied_tokens` embodied tokens (the reference's replace
        order)."""
        c = self.config
        actions = "".join(f"<|action_{i}|>" * c.wm.action_tokens for i in range(c.wm.steps - 1))
        text = c.cot_prompt.replace("{instruction}", instruction)
        return text.replace("{actions}", actions).replace("{e_actions}", "<|embodied_action|>" * c.embodied_tokens)

    def preprocess_video(self, frames: torch.Tensor) -> torch.Tensor:
        """A camera's clip, uint8 [T, H, W, 3] with H = W -> float32 [T, 3, crop, crop] (`VJEPA2VideoProcessor`:
        resize and crop in uint8, the rescale folded into mean / std as transformers fuses it)."""
        crop = self.config.encoder.crop_size
        v = frames.permute(0, 3, 1, 2).contiguous()
        if v.shape[-1] != v.shape[-2]:
            raise ValueError(f"expected square frames, got {tuple(frames.shape)}")
        size = int(crop * 256 / 224)  # the processor's shortest edge
        v = TF.resize(v, [size, size], interpolation=InterpolationMode.BILINEAR, antialias=True)
        v = TF.center_crop(v, [crop, crop])
        mean = torch.tensor(IMAGENET_MEAN) * 255.0
        std = torch.tensor(IMAGENET_STD) * 255.0
        return TF.normalize(v.to(dtype=torch.float32), mean.tolist(), std.tolist())

    def normalize(self, actions: torch.Tensor) -> torch.Tensor:
        """float64 where masked (the reference's StateActionTransform; the gripper stays raw)."""
        lo, hi = (torch.tensor(v).double() for v in (self.config.action_min, self.config.action_max))
        mask, x = torch.tensor(self.config.action_mask), actions.double()
        return torch.where(mask, 2 * ((x - lo) / (hi - lo)) - 1, x)

    def target_actions(self, sample: dict[str, Any]) -> torch.Tensor:
        """Steps past the episode end are zero, before normalization (the loader's `retrieve_data_and_pad` with
        `padding_strategy="zero"`, forced for actions at this fork; its videos clamp instead, `clip` below)."""
        action, pad = sample["action"].float(), sample["action.is_pad"]
        return torch.where(pad[:, None], torch.zeros((), dtype=action.dtype), action)

    def clip(self, sample: dict[str, Any], camera: str) -> np.ndarray:
        """t = 0 and the future frames, cv2 INTER_LINEAR to `video_size` per frame: uint8 [num_frames, S, S, 3].
        Padded future frames hold the last valid frame (the gr00t loader clamps indices at the episode end)."""
        import cv2

        s = self.config.video_size
        frames = torch.cat((sample[f"observation.images.{camera}"][-1:], sample[f"future.images.{camera}"]))
        pad = torch.cat((torch.zeros(1, dtype=torch.bool), sample["future.is_pad"]))
        frames = torch.where(pad[:, None, None, None], frames[~pad][-1], frames)
        return np.stack([cv2.resize(f, (s, s), interpolation=cv2.INTER_LINEAR) for f in frames.cpu().numpy()])

    def __call__(self, samples: list[dict[str, Any]], mode: Literal["train", "infer"]) -> dict[str, Any]:
        import cv2
        from PIL import Image

        c, s = self.config, self.config.image_size
        texts = [self.prompt(str(sample["task"])) for sample in samples]
        if mode == "train":
            clips = [[self.clip(sample, cam) for cam in c.cameras] for sample in samples]
            images = [
                [torch.from_numpy(np.array(Image.fromarray(clip[0]).resize((s, s)))) for clip in views]
                for views in clips
            ]
            out = self.vlm(images, texts)
            out["videos"] = torch.stack(
                [torch.stack([self.preprocess_video(torch.from_numpy(clip)) for clip in views]) for views in clips]
            )
            # the reference loader's float16 `astype`, exact in float32; the model casts to the VLM's dtype
            half = np.stack([self.normalize(self.target_actions(x)).numpy().astype(np.float16) for x in samples])
            out["actions"] = torch.from_numpy(half).float()
            state = np.stack([x["observation.state"][-1:].cpu().numpy().astype(np.float16) for x in samples])
            out["state"] = torch.from_numpy(state).float()
            return out
        images = [
            [
                torch.from_numpy(
                    cv2.resize(x[f"observation.images.{cam}"][-1].cpu().numpy(), (s, s), interpolation=cv2.INTER_AREA)
                )
                for cam in c.cameras
            ]
            for x in samples
        ]
        out = self.vlm(images, texts)
        # the reference server: `torch.from_numpy(np.array(state))`, cast to the VLM's dtype inside the model. Its
        # client builds the state in float64 and sends it whole; our env worker's `observation.state` went through
        # float32, so rebuild it from the raw simulator state (float64) when the worker provides one.
        out["state"] = torch.from_numpy(np.stack([self._state(x)[None] for x in samples]))
        return out

    @staticmethod
    def _state(sample: dict[str, Any]) -> np.ndarray:
        if "meta.robot_states" not in sample:
            return np.asarray(sample["observation.state"][-1].cpu().numpy())
        rs = np.asarray(sample["meta.robot_states"][-1], dtype=np.float64)  # gripper qpos (2), eef pos (3), quat (4)
        return np.concatenate((rs[2:5], quat2axisangle(rs[5:9].copy()), rs[0:2]))

    def postprocess_actions(self, actions: torch.Tensor, samples: list[dict[str, Any]]) -> torch.Tensor:
        """The client's math, in numpy: the model's float32 chunk clipped, the gripper thresholded at 0.5,
        un-normalized in float64 where masked, cast to float32."""
        a = np.clip(actions.detach().float().cpu().numpy(), -1, 1)
        g = len(self.config.action_mask) - 1
        a[..., g] = np.where(a[..., g] < 0.5, 0, 1)
        lo, hi = np.array(self.config.action_min), np.array(self.config.action_max)
        a = np.where(np.array(self.config.action_mask), 0.5 * (a + 1) * (hi - lo) + lo, a)
        return torch.from_numpy(a.astype(np.float32))
