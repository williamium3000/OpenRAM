"""Convert a released DreamZero checkpoint (e.g. GEAR-Dreams/DreamZero-DROID) to an openram policy + processor.

    python -m openram.models.dreamzero.convert_dreamzero_checkpoint --src <DreamZero-DROID dir> \
        --tokenizer <Wan2.1-I2V-14B-480P>/google/umt5-xxl/tokenizer.json --dst <out dir>

Keys: `action_head.model.*` -> `dit.*`, `action_head.text_encoder.*` -> `text_encoder.*`,
`action_head.image_encoder.model.visual.*` -> `image_encoder.*`, `action_head.vae.model.{encoder,conv1}.*` -> `vae.*`
(the VAE decoder, CLIP text tower scale and nothing else is dropped). Normalization statistics (q01 / q99 of
state.joint_position, state.gripper_position, action.joint_position (relative), action.gripper_position) come from
`experiment_cfg/metadata.json`, rounded to float32 as the reference's `torch.tensor(list)`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from openram.modeling_utils import WEIGHTS_NAME
from openram.models.dreamzero.configuration_dreamzero import DreamZeroConfig
from openram.models.dreamzero.modeling_dreamzero import DreamZeroPolicy
from openram.models.dreamzero.processing_dreamzero import EMBODIMENT, DreamZeroProcessor

PREFIXES = {
    "action_head.model.": "dit.",
    "action_head.text_encoder.": "text_encoder.",
    "action_head.image_encoder.model.visual.": "image_encoder.",
    "action_head.vae.model.encoder.": "vae.encoder.",
    "action_head.vae.model.conv1.": "vae.conv1.",
}
DROPPED = (
    "action_head.vae.model.decoder.",
    "action_head.vae.model.conv2.",
    "action_head.image_encoder.model.log_scale",
)
STATS = ("state.joint_position", "state.gripper_position", "action.joint_position", "action.gripper_position")


def rename(key: str) -> str | None:
    for old, new in PREFIXES.items():
        if key.startswith(old):
            return new + key[len(old) :]
    if key.startswith(DROPPED):
        return None
    raise KeyError(f"unexpected checkpoint key {key}")


def converted_state_dict(src: Path) -> dict[str, torch.Tensor]:
    out = {}
    for shard in sorted(set(json.loads((src / "model.safetensors.index.json").read_text())["weight_map"].values())):
        with safe_open(str(src / shard), "pt") as f:
            for key in f.keys():  # noqa: SIM118 (safe_open is not a dict)
                if (name := rename(key)) is not None:
                    out[name] = f.get_tensor(key)
    return out


def norm_stats(src: Path) -> dict[str, dict[str, dict[str, torch.Tensor]]]:
    stats = json.loads((src / "experiment_cfg" / "metadata.json").read_text())[EMBODIMENT]["statistics"]
    out = {}
    for name in STATS:
        modality, key = name.split(".")
        out[name] = {s: torch.tensor(stats[modality][key][s]) for s in ("q01", "q99")}
    return {EMBODIMENT: out}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--dst", type=Path, required=True)
    args = ap.parse_args()
    config = DreamZeroConfig()
    sd = converted_state_dict(args.src)
    with torch.device("meta"):
        expected = set(DreamZeroPolicy(config).state_dict())
    if set(sd) != expected:
        raise ValueError(f"missing {sorted(expected - set(sd))[:10]}, unexpected {sorted(set(sd) - expected)[:10]}")
    args.dst.mkdir(parents=True, exist_ok=True)
    config.save_pretrained(args.dst)
    save_file(sd, str(args.dst / WEIGHTS_NAME))
    DreamZeroProcessor(config, norm_stats(args.src), tokenizer_file=args.tokenizer).save_pretrained(args.dst)


if __name__ == "__main__":
    main()
