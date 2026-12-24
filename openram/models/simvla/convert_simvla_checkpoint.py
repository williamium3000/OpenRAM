"""A released SimVLA checkpoint (`config.json` + `model.safetensors`, float32, e.g. `YuankaiLuo/SimVLA-LIBERO`) ->
`SimVLAPolicy` / `SimVLAProcessor`. Names: `vlm.model.*` -> `backbone.*`, `transformer.*` -> `head.*`, `vlm.lm_head`
dropped. The normalization statistics are not in the checkpoint: the reference's server loads them from
`--norm_stats` (SimVLA's `norm_stats/libero_norm.json`); the tokenizer comes from the base SmolVLM folder.
  python -m openram.models.simvla.convert_simvla_checkpoint <ckpt_dir> <norm_stats.json> <smolvlm_dir> <out_dir>
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file

from openram.models.backbone.smolvlm.modeling_smolvlm import RotaryEmbedding
from openram.models.simvla.configuration_simvla import SimVLAConfig
from openram.models.simvla.modeling_simvla import SimVLAPolicy
from openram.models.simvla.processing_simvla import SimVLAProcessor


def rename(key: str) -> str | None:
    if key == "vlm.lm_head.weight":
        return None
    if key.startswith("vlm.model."):
        return "backbone." + key.removeprefix("vlm.model.")
    if key.startswith("transformer."):
        return "head." + key.removeprefix("transformer.")
    raise ValueError(f"unexpected tensor {key}")


def config_from_checkpoint(ckpt_dir: str | Path, norm_stats: str | Path) -> SimVLAConfig:
    cfg = json.loads((Path(ckpt_dir) / "config.json").read_text())
    if cfg["use_adaln"] or cfg["action_mode"] != "libero_joint" or not cfg["use_proprio"]:
        raise ValueError(f"{ckpt_dir}: only concat mode, libero_joint, with proprio")
    stats = json.loads(Path(norm_stats).read_text())["norm_stats"]
    return SimVLAConfig(
        hidden_size=cfg["hidden_size"], depth=cfg["depth"], num_heads=cfg["num_heads"], mlp_ratio=cfg["mlp_ratio"],
        dim_time=cfg["dim_time"], max_len_seq=cfg["max_len_seq"], num_actions=cfg["num_actions"],
        image_size=cfg["image_size"], state_mean=tuple(stats["state"]["mean"]), state_std=tuple(stats["state"]["std"]),
        action_mean=tuple(stats["actions"]["mean"]), action_std=tuple(stats["actions"]["std"]),
    )  # fmt: skip


def load_policy(ckpt_dir: str | Path, norm_stats: str | Path) -> SimVLAPolicy:
    """The checkpoint's float32 weights in a `SimVLAPolicy` built on the meta device (strict); RoPE `inv_freq` in
    float32 as `from_pretrained` computes it."""
    config = config_from_checkpoint(ckpt_dir, norm_stats)
    sd = load_file(str(Path(ckpt_dir) / "model.safetensors"))
    sd = {n: v for k, v in sd.items() if (n := rename(k)) is not None}
    with torch.device("meta"):
        policy = SimVLAPolicy(config)
    policy.load_state_dict(sd, strict=True, assign=True)
    policy.backbone.text_model.rotary_emb = RotaryEmbedding(config.backbone.text)
    return policy.eval()


def load_processor(ckpt_dir: str | Path, norm_stats: str | Path, smolvlm_dir: str | Path) -> SimVLAProcessor:
    config = config_from_checkpoint(ckpt_dir, norm_stats)
    return SimVLAProcessor(config, tokenizer_file=Path(smolvlm_dir) / "tokenizer.json")


def main(ckpt_dir: str, norm_stats: str, smolvlm_dir: str, out_dir: str) -> None:
    load_policy(ckpt_dir, norm_stats).save_pretrained(out_dir)
    load_processor(ckpt_dir, norm_stats, smolvlm_dir).save_pretrained(out_dir)


if __name__ == "__main__":
    main(*sys.argv[1:])
