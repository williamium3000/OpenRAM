"""FastWAM weights (github.com/yuantianyuan01/FastWAM): a released checkpoint (`{"mot": ..., "proprio_encoder": ...}`)
in `FastWAMCore` parameter names, its `<ckpt>_dataset_stats.json` as `NormStats`, and the from-scratch training init
from the Wan2.2 weights."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from actionkit.data.stats import NormStats
from actionkit.models.fast_wam.modeling_fast_wam import FastWAMPolicy

_PREFIXES = {"mixtures.video.": "video_expert.", "mixtures.action.": "action_expert."}


def convert_state_dict(payload: dict) -> dict[str, torch.Tensor]:
    out = {}
    for key, value in payload["mot"].items():
        prefix = next(p for p in _PREFIXES if key.startswith(p))  # StopIteration on an unknown key
        out[_PREFIXES[prefix] + key[len(prefix) :]] = value
    out.update({f"proprio_encoder.{k}": v for k, v in payload["proprio_encoder"].items()})
    return out


def released_policy_state_dict(ckpt: str | Path, models_dir: str | Path) -> dict[str, torch.Tensor]:
    """Full `FastWAMPolicy` weights: the released checkpoint plus the Wan2.2 VAE and UMT5 encoder it was trained with
    (`models_dir` laid out as `<repo_id>/<file>`)."""
    sd = {f"core.{k}": v for k, v in convert_state_dict(torch.load(ckpt, map_location="cpu")).items()}
    return sd | vae_and_text_encoder_state_dict(models_dir)


def vae_and_text_encoder_state_dict(models_dir: str | Path) -> dict[str, torch.Tensor]:
    wan = Path(models_dir) / "DiffSynth-Studio/Wan-Series-Converted-Safetensors"
    sd = {f"vae.{k}": v for k, v in load_file(wan / "Wan2.2_VAE.safetensors").items()}
    return sd | {f"text_encoder.{k}": v for k, v in load_file(wan / "models_t5_umt5-xxl-enc-bf16.safetensors").items()}


# Ported from FastWAM scripts/preprocess_action_dit_backbone.py (`_resize_tensor_to_shape` and the alpha scaling).
def resize_like(src: torch.Tensor, shape: Sequence[int]) -> torch.Tensor:
    """Resize `src` to `shape` as the reference derives the action expert from the video DiT: linear interpolation
    (align_corners) along each resized dim in turn, in float32, rounded to `src.dtype`; then a tensor of 2+ dims whose
    last dim changed is scaled by sqrt(old / new last dim) and rounded again."""
    out = src.float()
    for dim, size in enumerate(shape):
        if out.shape[dim] != size:
            moved = out.movedim(dim, -1).contiguous()
            flat = F.interpolate(moved.reshape(-1, 1, moved.shape[-1]), size=size, mode="linear", align_corners=True)
            out = flat.reshape(*moved.shape[:-1], size).movedim(-1, dim).contiguous()
    out = out.to(src.dtype)
    if src.ndim >= 2 and src.shape[-1] != shape[-1]:
        out = (out.float() * (src.shape[-1] / shape[-1]) ** 0.5).to(src.dtype)
    return out


# Left at PyTorch's default init by a from-scratch run, as in the reference.
DEFAULT_INIT_PREFIXES = ("core.action_expert.action_encoder.", "core.action_expert.head.", "core.proprio_encoder.")


def init_policy_from_wan(policy: FastWAMPolicy, models_dir: str | Path) -> None:
    """Initialize `policy` for training from scratch as the reference does (`FastWAM.from_wan22_pretrained`): the video
    expert is the Wan2.2-TI2V-5B DiT and the action expert is that DiT `resize_like`-d to its shapes, both from the DiT
    in bf16 (the reference's training dtype); `DEFAULT_INIT_PREFIXES` keep their init; VAE and UMT5 as released.
    `models_dir` is laid out as `<repo_id>/<file>`."""
    files = sorted((Path(models_dir) / "Wan-AI/Wan2.2-TI2V-5B").glob("diffusion_pytorch_model*.safetensors"))
    video = {k: v.to(torch.bfloat16) for f in files for k, v in load_file(f).items()}
    sd = {f"core.video_expert.{k}": v for k, v in video.items()}
    for k, v in policy.core.action_expert.state_dict().items():
        if not f"core.action_expert.{k}".startswith(DEFAULT_INIT_PREFIXES):
            sd[f"core.action_expert.{k}"] = resize_like(video[k], v.shape)
    missing, unexpected = policy.load_state_dict(sd | vae_and_text_encoder_state_dict(models_dir), strict=False)
    missing = [k for k in missing if not k.startswith(DEFAULT_INIT_PREFIXES)]
    if missing or unexpected:
        raise ValueError(f"Wan2.2 weights do not match {type(policy).__name__}: {missing=}, {unexpected=}")


def released_norm_stats(path: str | Path, embodiment: str) -> NormStats:
    """The `global_*` stats of a released `<ckpt>_dataset_stats.json` (float32, as the reference loads them)."""
    data = json.loads(Path(path).read_text())
    features = {"observation.state": data["state"]["default"], "action": data["action"]["default"]}
    return {
        embodiment: {
            feature: {
                k.removeprefix("global_"): torch.tensor(v, dtype=torch.float32)
                for k, v in d.items()
                if k.startswith("global_")
            }
            for feature, d in features.items()
        }
    }
