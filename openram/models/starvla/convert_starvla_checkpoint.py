"""A StarVLA run directory (`config.yaml`, `dataset_statistics.json`, `checkpoints/steps_N_pytorch_model.pt`: the
full bf16 state dict) -> `StarVLAPolicy` / `StarVLAProcessor`. Supported framework: QwenOFT on Qwen3-VL. Names:
`qwen_vl_interface.model.model.{visual,language_model}.*` -> `backbone.*`; `action_model.model.*` -> `head.*`;
`qwen_vl_interface.model.lm_head.weight` (= the tied embeddings; the hidden states do not use it) is dropped.
The base VLM folder supplies config.json (checked) and tokenizer.json. Convert to an openram checkpoint:
  python -m openram.models.starvla.convert_starvla_checkpoint <run_dir> <base_vlm_dir> <out_dir>
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import torch
import yaml

from openram.models.backbone.qwen3_vl.modeling_qwen3_vl import (
    TextRotaryEmbedding,
    VisionRotaryEmbedding,
    check_hf_config,
    load_qwen3_vl,
)
from openram.models.starvla.configuration_starvla import StarVLAConfig
from openram.models.starvla.modeling_starvla import OFTHead, StarVLAPolicy
from openram.models.starvla.processing_starvla import StarVLAProcessor

HEAD_NAMES = [
    (r"^layer_norm1\.", "norm_in."),
    (r"^fc1\.", "fc_in."),
    (r"^mlp_resnet_blocks\.(\d+)\.ffn\.0\.", r"blocks.\1.norm."),
    (r"^mlp_resnet_blocks\.(\d+)\.ffn\.1\.", r"blocks.\1.fc."),
    (r"^layer_norm2\.", "norm_out."),
    (r"^fc2\.", "fc_out."),
]


def rename(key: str) -> str | None:
    if key == "qwen_vl_interface.model.lm_head.weight":
        return None
    if key.startswith("qwen_vl_interface.model.model."):
        return "backbone." + key.removeprefix("qwen_vl_interface.model.model.")
    if key.startswith("action_model.model."):
        k = key.removeprefix("action_model.model.")
        for pattern, repl in HEAD_NAMES:
            k, n = re.subn(pattern, repl, k)
            if n:
                return "head." + k
    raise ValueError(f"unexpected tensor {key}")


def config_from_run(run_dir: Path) -> StarVLAConfig:
    """Our config from the run's config.yaml (framework, chunk, CoT prompt: absent = the bare instruction, as the
    reference) and `dataset_statistics.json` (one embodiment: min / max / mask)."""
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
    fw, data = cfg["framework"], cfg["datasets"]["vla_data"]
    am = fw["action_model"]
    if fw["name"] != "QwenOFT" or am.get("past_action_window_size", 0) != 0 or "image_size" in data:
        raise ValueError(f"{run_dir}/config.yaml: only QwenOFT without past actions or a server-side resize")
    (stats,) = json.loads((run_dir / "dataset_statistics.json").read_text()).values()
    a = stats["action"]
    return StarVLAConfig(chunk=am["future_action_window_size"] + 1, action_dim=am["action_dim"],
                         cot_prompt=data.get("CoT_prompt", "{instruction}"), action_min=tuple(a["min"]),
                         action_max=tuple(a["max"]), action_mask=tuple(a["mask"]))  # fmt: skip


def load_policy(run_dir: str | Path, base_vlm: str | Path) -> StarVLAPolicy:
    """The run's weights (bf16, as stored) in a `StarVLAPolicy` built on the meta device (strict); RoPE `inv_freq`
    computed in float32, as `from_pretrained` leaves it. Both the reference's LIBERO server (`.to(torch.bfloat16)`) and
    its DeepSpeed bf16 training then round `inv_freq` too: eval = `policy.to(torch.bfloat16)`, training = `to_dtype`."""
    run_dir = Path(run_dir)
    config = config_from_run(run_dir)
    check_hf_config(base_vlm, config.backbone)
    (ckpt,) = (run_dir / "checkpoints").glob("steps_*_pytorch_model.pt")
    sd = torch.load(ckpt, map_location="cpu", mmap=True, weights_only=True)
    sd = {n: v for k, v in sd.items() if (n := rename(k)) is not None}
    with torch.device("meta"):
        policy = StarVLAPolicy(config)
    policy.load_state_dict(sd, strict=True, assign=True)
    v = config.backbone.vision
    policy.backbone.visual.rotary_pos_emb = VisionRotaryEmbedding(v.hidden_size // v.num_heads // 2)
    policy.backbone.language_model.rotary_emb = TextRotaryEmbedding(config.backbone.text)
    return policy.eval()


def init_policy(base_vlm: str | Path, config: StarVLAConfig | None = None) -> StarVLAPolicy:
    """The training start (QwenOFT's `build_framework`): the base VLM's weights (bf16, as `from_pretrained(dtype=
    torch.bfloat16)` loads them) and a freshly initialized head (float32, torch's default init)."""
    config = config or StarVLAConfig()
    with torch.device("meta"):
        policy = StarVLAPolicy(config)
    policy.backbone = load_qwen3_vl(base_vlm, config.backbone)
    width = config.backbone.text.hidden_size
    policy.head = OFTHead(width, width * config.oft.hidden_mult, config.action_dim, config.oft.num_blocks)
    return policy


def load_processor(run_dir: str | Path, base_vlm: str | Path) -> StarVLAProcessor:
    return StarVLAProcessor(config_from_run(Path(run_dir)), tokenizer_file=Path(base_vlm) / "tokenizer.json")


def main(run_dir: str, base_vlm: str, out_dir: str) -> None:
    load_policy(run_dir, base_vlm).save_pretrained(out_dir)
    load_processor(run_dir, base_vlm).save_pretrained(out_dir)


if __name__ == "__main__":
    main(*sys.argv[1:])
