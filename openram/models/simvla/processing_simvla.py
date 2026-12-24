"""SimVLA processor (docs/models/simvla.md): LIBERO samples -> the inputs `SmolVLMVLA` gets, and its normalized action
chunks -> LIBERO env actions.

Images (uint8, rotated 180 degrees as the env adapter delivers them), per camera in `config.cameras`, through PIL and
torchvision as the reference: at inference its server's `Resize((384, 384))` (bilinear, of the client's 224x224
`resize_with_pad` frames: the env adapter's resize) + ToTensor + ImageNet Normalize; in training its dataset's
`Resize((384, 384), BICUBIC)` + `ColorJitter(0.2, 0.2, 0.2)` + ToTensor + Normalize (of the 128x128 hdf5 frames).
Text: SmolVLM's tokenizer, exactly `max_text_len` ids (truncated / right-padded with <|im_end|>, no BOS). State and
actions stay raw (the model z-scores them on the device). Actions out: `x * (std + 1e-6) + mean` on the model's device
(the reference un-normalizes inside `generate_actions`), float32 = raw LIBERO env actions (gripper -1 open / +1 close,
continuous), sent to the simulator as they are.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, cast

import torch
from PIL import Image
from tokenizers import Tokenizer
from torchvision import transforms

from openram.data.stats import NormStats
from openram.models.simvla.configuration_simvla import SimVLAConfig
from openram.processing_utils import PolicyProcessor

TOKENIZER_FILE = "tokenizer.json"
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
PAD_ID = 2  # <|im_end|>, SmolVLM's pad token


# Copied from openram/models/vla0/processing_vla0.py VLA0Processor.target_actions
def target_actions(sample: dict[str, Any]) -> torch.Tensor:
    """Padded steps (past the episode end) = the last valid one, as the reference's data pads them."""
    a, pad = sample["action"].float(), sample["action.is_pad"]
    last = int((~pad).nonzero().max())
    return torch.where(pad[:, None], a[last], a)


class SimVLAProcessor(PolicyProcessor):
    config_class = SimVLAConfig
    config: SimVLAConfig

    def __init__(self, config: SimVLAConfig, stats: NormStats | None = None, *, tokenizer_file: str | Path):
        super().__init__(config, stats)
        self.tokenizer_file = Path(tokenizer_file)
        self.tokenizer = Tokenizer.from_file(str(tokenizer_file))
        s = config.image_size
        tail = [transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
        self.infer_transform = transforms.Compose([transforms.Resize((s, s)), *tail])
        self.train_transform = transforms.Compose([
            transforms.Resize((s, s), interpolation=transforms.InterpolationMode.BICUBIC, antialias=True),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.0), *tail,
        ])  # fmt: skip

    def save_extra(self, save_directory: Path) -> None:
        (save_directory / TOKENIZER_FILE).write_bytes(self.tokenizer_file.read_bytes())

    @classmethod
    def load_extra_kwargs(cls, path: Path) -> dict[str, Any]:
        return {"tokenizer_file": path / TOKENIZER_FILE}

    def tokenize(self, text: str) -> list[int]:
        n = self.config.max_text_len
        ids = self.tokenizer.encode(text).ids[:n]  # (the tokenizer adds no special tokens)
        return ids + [PAD_ID] * (n - len(ids))

    def __call__(self, samples: list[dict[str, Any]], mode: Literal["train", "infer"]) -> dict[str, Any]:
        transform = self.train_transform if mode == "train" else self.infer_transform
        image = lambda s, c: cast(torch.Tensor, transform(Image.fromarray(s[f"observation.images.{c}"][-1].numpy())))  # noqa: E731
        pixels = [torch.stack([image(s, c) for c in self.config.cameras]) for s in samples]
        out = {
            "input_ids": torch.tensor([self.tokenize(s["task"]) for s in samples]),
            "pixel_values": torch.stack(pixels),
            "proprio": torch.stack([s["observation.state"][-1].float() for s in samples]),
        }
        if mode == "train":
            out["actions"] = torch.stack([target_actions(s) for s in samples])
        return out

    def postprocess_actions(self, actions: torch.Tensor, samples: list[dict[str, Any]]) -> torch.Tensor:
        c = self.config
        mean, std = (
            torch.tensor(v, dtype=torch.float32, device=actions.device) for v in (c.action_mean, c.action_std)
        )
        return (actions * (std + 1e-6) + mean).cpu()
