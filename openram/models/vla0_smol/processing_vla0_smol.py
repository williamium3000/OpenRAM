"""VLA-0-Smol processor (docs/models/vla0_smol.md): LIBERO samples -> the reference's `create_input_tokens` outputs.

Images: per camera the uint8 frame as float32 CHW / 255, random-cropped to `crop` (training, torchvision's RandomCrop
on torch's RNG) or center-cropped (eval), resized to the vision grid (`resize_for_vision_encoder` 230 -> 512: the fast
image processor falls back from LANCZOS to torchvision bicubic antialias), normalized (x - 0.5) / 0.5. All images are
one (unsplit) frame, so the reference's `pixel_attention_mask` is all ones and is not produced.
Text: the SmolVLM2 chat template rendered directly; states (and training actions) min-max normalized to [-1, 1]
(`2 (x - min) / (max - min) - 1`, float32) and bucketized by `linspace(-1 - 1e-6, 1 + 1e-6, num_bins + 1)[:-1]` into
ints 0..num_bins-1 written as text. Training replaces whole ints by <MASK_ACT> (the reference's `apply_action_masking`,
Python's `random`, the same draw order: per sample before any crop draw... the reference masks inside the per-sample
prompt loop and crops after it, so all masking draws come first). The loss mask (from the first <end_of_utterance> on,
real tokens, not <MASK_ACT>) ships with the batch.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any, Literal

import torch
from tokenizers import AddedToken, Tokenizer
from torchvision.transforms import functional as TF

from openram.data.stats import NormStats
from openram.models.vla0_smol.configuration_vla0_smol import VLA0SmolConfig
from openram.processing_utils import PolicyProcessor

TOKENIZER_FILE = "tokenizer.json"
EPS = 1e-6  # the reference's bin-edge epsilon


def bins(config: VLA0SmolConfig, device: torch.device | None = None) -> torch.Tensor:
    """The reference's 513 bin edges over [-1 - EPS, 1 + EPS]."""
    return torch.linspace(-1.0 - EPS, 1.0 + EPS, config.num_bins + 1, device=device)


def bin_centers(config: VLA0SmolConfig, device: torch.device | None = None) -> torch.Tensor:
    b = bins(config, device)
    return 0.5 * (b[:-1] + b[1:])


def normalize(x: torch.Tensor, lo: tuple[float, ...], hi: tuple[float, ...]) -> torch.Tensor:
    """LeRobot's MIN_MAX: [min, max] -> [-1, 1] in the tensor's dtype."""
    mn, mx = (torch.tensor(v, dtype=x.dtype, device=x.device) for v in (lo, hi))
    return 2 * (x - mn) / (mx - mn) - 1


def unnormalize(x: torch.Tensor, lo: tuple[float, ...], hi: tuple[float, ...]) -> torch.Tensor:
    mn, mx = (torch.tensor(v, dtype=x.dtype, device=x.device) for v in (lo, hi))
    return (x + 1) / 2 * (mx - mn) + mn


# Copied from openram/models/smolvla/processing_smolvla.py target_actions
def target_actions(sample: dict[str, Any]) -> torch.Tensor:
    """Padded steps (past the episode end) = the last valid one, as the reference's data pads them."""
    a, pad = sample["action"].float(), sample["action.is_pad"]
    last = int((~pad).nonzero().max())
    return torch.where(pad[:, None], a[last], a)


class VLA0SmolProcessor(PolicyProcessor):
    config_class = VLA0SmolConfig
    config: VLA0SmolConfig

    MASK = "<MASK_ACT>"

    def __init__(self, config: VLA0SmolConfig, stats: NormStats | None = None, *, tokenizer_file: str | Path):
        super().__init__(config, stats)
        self.tokenizer_file = Path(tokenizer_file)
        self.tokenizer = Tokenizer.from_file(str(tokenizer_file))
        if self.tokenizer.token_to_id(self.MASK) is None:  # the reference's `add_tokens(..., special_tokens=True)`
            self.tokenizer.add_special_tokens([AddedToken(self.MASK, special=True)])
        assert self.tokenizer.token_to_id(self.MASK) == config.token_ids.mask_action

    def save_extra(self, save_directory: Path) -> None:
        (save_directory / TOKENIZER_FILE).write_bytes(self.tokenizer_file.read_bytes())

    @classmethod
    def load_extra_kwargs(cls, path: Path) -> dict[str, Any]:
        return {"tokenizer_file": path / TOKENIZER_FILE}

    def crop(self, frame: torch.Tensor, train: bool) -> torch.Tensor:
        """uint8 [H, W, 3] -> float32 [3, crop, crop] in [0, 1] (random crop in training, center crop otherwise)."""
        c = self.config
        # / 255 on the CPU (the reference's loader divides before the device move; CUDA divides by reciprocal)
        x = (frame.cpu().permute(2, 0, 1).float() / 255).to(frame.device)
        if train:  # torchvision RandomCrop.get_params' draws
            h, w = x.shape[-2:]
            i = int(torch.randint(0, h - c.crop + 1, size=(1,)).item())
            j = int(torch.randint(0, w - c.crop + 1, size=(1,)).item())
            return TF.crop(x, i, j, c.crop, c.crop)
        return TF.center_crop(x, [c.crop])

    def pixel_values(self, crops: torch.Tensor) -> torch.Tensor:
        """All the batch's crops [N, 3, crop, crop] at once, as the fast image processor's one shape group:
        one batched bicubic-antialias resize to the vision grid, then (x - 0.5) / 0.5."""
        size = self.config.backbone.vision.image_size
        x = TF.resize(crops, [size, size], TF.InterpolationMode.BICUBIC, antialias=True)
        return TF.normalize(x, [0.5, 0.5, 0.5], [0.5, 0.5, 0.5])

    def ints(self, x: torch.Tensor) -> list[str]:
        """Flattened bucketized ints as the reference's strings."""
        return [str(int(v)) for v in x.flatten()]

    def mask_actions(self, ints: list[str]) -> list[str]:
        """The reference's `apply_action_masking` (training): same `random` calls in the same order."""
        c = self.config
        if random.random() < c.mask_skip:
            return ints
        n = int(len(ints) * random.uniform(0.0, c.mask_aug))
        if n > 0:
            for idx in random.sample(range(len(ints)), n):
                ints[idx] = self.MASK
        return ints

    def prompt(self, task: str, state_ints: list[str] | None, action_text: str | None) -> str:
        """The chat template rendered: user turn (2 images + the task/state/actions prefix), an assistant turn holding
        the action ints when training, `Assistant:` when generating."""
        c = self.config
        img = (
            "<fake_token_around_image><global-img>" + "<image>" * c.image_tokens + "<fake_token_around_image>"
        ) * len(c.cameras)
        task_cleaned = task.lower().strip().replace("_", " ")
        state = f"State: {' '.join(state_ints)}, " if state_ints is not None else ""
        text = f"<|im_start|>User:{img}Task: {task_cleaned}, {state}Actions: <end_of_utterance>\n"
        if action_text is not None:
            return text + f"Assistant: {action_text}<end_of_utterance>\n"
        return text + "Assistant:"

    def __call__(self, samples: list[dict[str, Any]], mode: Literal["train", "infer"]) -> dict[str, Any]:
        c, train = self.config, mode == "train"
        texts = []
        for s in samples:  # the reference's prompt loop (all `random` masking draws before any crop draw)
            state = normalize(self._state(s), c.state_min, c.state_max)
            edges = bins(c, state.device)[:-1]
            state_ints = self.ints(torch.bucketize(state, edges) - 1) if c.use_state else None
            action_text = None
            if train:
                actions = normalize(target_actions(s).to(state.device), c.action_min, c.action_max)
                ints = self.ints(torch.bucketize(actions, edges) - 1)
                action_text = " ".join(self.mask_actions(ints))
            texts.append(self.prompt(s["task"], state_ints, action_text))
        # on the frames' device: the reference resizes on the GPU, and resampling is not device-portable
        crops = [self.crop(s[f"observation.images.{cam}"][-1], train) for s in samples for cam in c.cameras]
        images = self.pixel_values(torch.stack(crops))
        images = images.view(len(samples), len(c.cameras), *images.shape[1:])
        ids = [self.tokenizer.encode(t).ids for t in texts]
        n, pad = max(len(x) for x in ids), c.token_ids.pad
        if train:  # right padding
            input_ids = torch.tensor([x + [pad] * (n - len(x)) for x in ids])
            attention_mask = torch.tensor([[1] * len(x) + [0] * (n - len(x)) for x in ids])
        else:  # left padding
            input_ids = torch.tensor([[pad] * (n - len(x)) + x for x in ids])
            attention_mask = torch.tensor([[0] * (n - len(x)) + [1] * len(x) for x in ids])
        out = {"input_ids": input_ids, "attention_mask": attention_mask, "pixel_values": images}
        if train:  # the loss mask: from the first <end_of_utterance> on, real tokens, no <MASK_ACT>
            split = (input_ids == c.token_ids.end_of_utterance).int()
            loss_mask = split.cumsum(-1).clamp(0, 1) & attention_mask
            out["loss_mask"] = loss_mask & ~(input_ids == c.token_ids.mask_action).int()
        return out

    @staticmethod
    def _state(sample: dict[str, Any]) -> torch.Tensor:
        """The state the reference eval feeds the policy, rebuilt from the simulator's raw `meta.robot_states` (the
        fork's `LiberoProcessorStep`: the xyzw quat cast to float32 before its axis-angle math, the float64 eef
        position and gripper qpos rounded once); without it (the datasets), `observation.state` as given."""
        if "meta.robot_states" not in sample:
            return sample["observation.state"][-1].float()
        rs = torch.as_tensor(sample["meta.robot_states"][-1], dtype=torch.float64)  # gripper (2), pos (3), quat (4)
        quat = rs[5:9].to(dtype=torch.float32)
        w = quat[3].clamp(-1.0, 1.0)
        den = torch.sqrt(torch.clamp(1.0 - w * w, min=0.0))
        axisangle = quat[:3] / den * (2.0 * torch.acos(w)) if den > 1e-10 else torch.zeros(3)
        return torch.cat((rs[2:5].float(), axisangle, rs[:2].float()))

    def token_texts(self) -> list[str]:
        """Every token id's decoded text (the generation grammar classifies them by their characters)."""
        return [self.tokenizer.decode([i], skip_special_tokens=False) for i in range(self.tokenizer.get_vocab_size())]

    def postprocess_actions(self, actions: torch.Tensor, samples: list[dict[str, Any]]) -> torch.Tensor:
        """The model's normalized chunk [B, chunk, A] -> raw env actions (the checkpoint's unnormalizer, on the CPU)."""
        c = self.config
        return unnormalize(actions.detach().cpu(), c.action_min, c.action_max)
