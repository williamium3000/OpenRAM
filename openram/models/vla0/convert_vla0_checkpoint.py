"""Qwen2.5-VL-3B checkpoints (HF `save_pretrained` folders: the base `Qwen/Qwen2.5-VL-3B-Instruct` or VLA-0's released
`ankgoyal/vla0-libero/model_last`) -> `VLA0Policy` / `VLA0Processor`. The tensor names are the policy's (`model.*`,
`visual.*`; `lm_head` is tied to the embeddings and not stored). Convert to an openram checkpoint:
  python -m openram.models.vla0.convert_vla0_checkpoint <model_dir> <out_dir>
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

from openram.models.backbone.qwen2_5_vl.modeling_qwen2_5_vl import check_hf_config, load_hf_state_dict
from openram.models.vla0.configuration_vla0 import VLA0Config
from openram.models.vla0.modeling_vla0 import TextRotaryEmbedding, VisionRotaryEmbedding, VLA0Policy
from openram.models.vla0.processing_vla0 import VLA0Processor


def load_policy(model_dir: str | Path, config: VLA0Config | None = None) -> VLA0Policy:
    """The checkpoint's weights (bf16, as stored) in a `VLA0Policy`, built on the meta device; the RoPE frequencies
    are computed in float32, as `from_pretrained(torch_dtype=bfloat16)` leaves them."""
    config = config or VLA0Config()
    t = config.token_ids
    check_hf_config(model_dir, config.text, config.vision, t.image_pad, t.vision_start)
    sd = load_hf_state_dict(model_dir)
    if config.text.tie_word_embeddings:
        sd["lm_head.weight"] = sd["model.embed_tokens.weight"]
    with torch.device("meta"):
        policy = VLA0Policy(config)
    policy.load_state_dict(sd, strict=True, assign=True)
    if config.text.tie_word_embeddings:
        policy.lm_head.weight = policy.model.embed_tokens.weight
    policy.visual.rotary_pos_emb = VisionRotaryEmbedding(config.vision.hidden_size // config.vision.num_heads // 2)
    policy.model.rotary_emb = TextRotaryEmbedding(config.text)
    return policy.eval()


def load_processor(model_dir: str | Path, config: VLA0Config | None = None) -> VLA0Processor:
    return VLA0Processor(config or VLA0Config(), tokenizer_file=Path(model_dir) / "tokenizer.json")


def main(model_dir: str, out_dir: str) -> None:
    load_policy(model_dir).save_pretrained(out_dir)
    load_processor(model_dir).save_pretrained(out_dir)


if __name__ == "__main__":
    main(*sys.argv[1:])
