"""Qwen2.5-VL-3B checkpoints (HF `save_pretrained` folders: the base `Qwen/Qwen2.5-VL-3B-Instruct` or VLA-0's released
`ankgoyal/vla0-libero/model_last`) -> `VLA0Policy` / `VLA0Processor`. The tensor names are the policy's (`model.*`,
`visual.*`; `lm_head` is tied to the embeddings and not stored). Convert to an openram checkpoint:
  python -m openram.models.vla0.convert_vla0_checkpoint <model_dir> <out_dir>
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file

from openram.models.vla0.configuration_vla0 import VLA0Config
from openram.models.vla0.modeling_vla0 import TextRotaryEmbedding, VisionRotaryEmbedding, VLA0Policy
from openram.models.vla0.processing_vla0 import VLA0Processor


def check_hf_config(model_dir: str | Path, config: VLA0Config) -> None:
    """The HF config must describe `config`'s network (a silent mismatch would load into the wrong shapes)."""
    hf = json.loads((Path(model_dir) / "config.json").read_text())
    v, t = hf["vision_config"], config.text
    got = (hf["vocab_size"], hf["hidden_size"], hf["intermediate_size"], hf["num_hidden_layers"],
           hf["num_attention_heads"], hf["num_key_value_heads"], hf["rope_theta"], tuple(hf["rope_scaling"]["mrope_section"]),
           hf["rms_norm_eps"], hf["tie_word_embeddings"], hf["image_token_id"], hf["vision_start_token_id"],
           v["depth"], v["hidden_size"], v["intermediate_size"], v["num_heads"], v["patch_size"],
           v["temporal_patch_size"], v["spatial_merge_size"], v["window_size"], tuple(v["fullatt_block_indexes"]),
           v["out_hidden_size"])  # fmt: skip
    c = config.vision
    want = (t.vocab_size, t.hidden_size, t.intermediate_size, t.num_layers, t.num_heads, t.num_kv_heads, t.rope_theta,
            t.mrope_section, t.rms_norm_eps, t.tie_word_embeddings, config.token_ids.image_pad,
            config.token_ids.vision_start, c.depth, c.hidden_size, c.intermediate_size, c.num_heads, c.patch_size,
            c.temporal_patch_size, c.spatial_merge_size, c.window_size, c.fullatt_blocks, c.out_hidden_size)  # fmt: skip
    if got != want:
        raise ValueError(f"{model_dir}/config.json does not match the VLA0Config: {got} != {want}")


def load_policy(model_dir: str | Path, config: VLA0Config | None = None) -> VLA0Policy:
    """The checkpoint's weights (bf16, as stored) in a `VLA0Policy`, built on the meta device; the RoPE frequencies
    are computed in float32, as `from_pretrained(torch_dtype=bfloat16)` leaves them."""
    config = config or VLA0Config()
    check_hf_config(model_dir, config)
    index = json.loads((Path(model_dir) / "model.safetensors.index.json").read_text())["weight_map"]
    sd: dict[str, torch.Tensor] = {}
    for shard in sorted(set(index.values())):
        sd |= load_file(str(Path(model_dir) / shard))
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
