"""ImageWAM weights (github.com/yuyangalin/ImageWAM): a released checkpoint (`model.pt` = `{"mot": ...,
"proprio_encoder": ...}`, huggingface.co/yuyangalin/ImageWAM-FLUX.2-4B-LIBERO) in `ImageWAMCore` parameter names, its
`dataset_stats.json` as `NormStats`, and the from-scratch training init from the FLUX.2 [klein] weights.

Key mapping: `mixtures.video.transformer.<FLUX.2 key>` -> `video_expert.<FLUX.2 key>`, `mixtures.action.<key>` ->
`action_expert.<key>`, `proprio_encoder.*` as-is. `mixtures.video.{double,single}_blocks.*` are aliases of the
transformer's blocks (the reference expert registers them twice) and are dropped.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from actionkit.data.stats import NormStats
from actionkit.models.backbone.qwen3.text_encoder import load_qwen3_state_dict
from actionkit.models.image_wam.configuration_image_wam import ImageWAMConfig
from actionkit.models.image_wam.modeling_image_wam import ImageWAMPolicy

_PREFIXES = {"mixtures.video.transformer.": "video_expert.", "mixtures.action.": "action_expert."}
_ALIASES = ("mixtures.video.double_blocks.", "mixtures.video.single_blocks.")


def convert_state_dict(payload: dict) -> dict[str, torch.Tensor]:
    out = {}
    for key, value in payload["mot"].items():
        if key.startswith(_ALIASES):
            continue
        prefix = next(p for p in _PREFIXES if key.startswith(p))  # StopIteration on an unknown key
        out[_PREFIXES[prefix] + key[len(prefix) :]] = value
    out.update({f"proprio_encoder.{k}": v for k, v in payload["proprio_encoder"].items()})
    return out


def released_policy_state_dict(
    ckpt: str | Path, models_dir: str | Path, config: ImageWAMConfig
) -> dict[str, torch.Tensor]:
    """Full `ImageWAMPolicy` weights: the released checkpoint plus the FLUX.2-dev AE and Qwen3-4B it was trained with
    (`models_dir` laid out as `<repo_id>/<file>`)."""
    payload = torch.load(ckpt, map_location="cpu", mmap=True, weights_only=True)
    sd = {f"core.{k}": v for k, v in convert_state_dict(payload).items()}
    return sd | ae_and_text_encoder_state_dict(models_dir, config)


def ae_and_text_encoder_state_dict(models_dir: str | Path, config: ImageWAMConfig) -> dict[str, torch.Tensor]:
    models_dir = Path(models_dir)
    sd = {f"ae.{k}": v for k, v in load_file(models_dir / "black-forest-labs/FLUX.2-dev/ae.safetensors").items()}
    qwen3 = load_qwen3_state_dict(models_dir / "Qwen/Qwen3-4B", config.text_encoder)
    return sd | {f"text_encoder.{k}": v for k, v in qwen3.items()}


# Copied from actionkit.models.fast_wam.convert_fast_wam_checkpoint.resize_like (ImageWAM's
# scripts/flux2/preprocess_action_dit_flux2.py does the same arithmetic as FastWAM's).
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


KLEIN_FILE = "black-forest-labs/FLUX.2-klein-base-4B/flux-2-klein-base-4b.safetensors"
# Left at PyTorch's default init by a from-scratch run, as in the reference.
DEFAULT_INIT_PREFIXES = ("core.action_expert.action_encoder.", "core.action_expert.head.", "core.proprio_encoder.")


def init_policy_from_flux2(policy: ImageWAMPolicy, models_dir: str | Path) -> None:
    """Initialize `policy` for training from scratch as the reference does (`ImageWAM.from_flux2_klein_pretrained`
    with the `scripts/flux2/preprocess_action_dit_flux2.py` output): the video expert is FLUX.2 [klein] base 4B (bf16)
    and every action-expert tensor is the same-named FLUX.2 tensor `resize_like`-d to its shape;
    `DEFAULT_INIT_PREFIXES` keep their init; AE and Qwen3 as released. `models_dir` is laid out as
    `<repo_id>/<file>`."""
    video = load_file(Path(models_dir) / KLEIN_FILE)
    sd = {f"core.video_expert.{k}": v for k, v in video.items()}
    for k, v in policy.core.action_expert.state_dict().items():
        if not f"core.action_expert.{k}".startswith(DEFAULT_INIT_PREFIXES):
            sd[f"core.action_expert.{k}"] = resize_like(video[k], v.shape)
    sd |= ae_and_text_encoder_state_dict(models_dir, policy.config)
    missing, unexpected = policy.load_state_dict(sd, strict=False)
    missing = [k for k in missing if not k.startswith(DEFAULT_INIT_PREFIXES)]
    if missing or unexpected:
        raise ValueError(f"FLUX.2 weights do not match {type(policy).__name__}: {missing=}, {unexpected=}")


# Copied from actionkit.models.fast_wam.convert_fast_wam_checkpoint (same `dataset_stats.json` format)
def released_norm_stats(path: str | Path, embodiment: str) -> NormStats:
    """The `global_*` stats of a released `dataset_stats.json` (float32, as the reference loads them)."""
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
