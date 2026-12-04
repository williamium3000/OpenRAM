"""A StarVLA run directory (`config.yaml`, `dataset_statistics.json`, `checkpoints/steps_N_pytorch_model.pt`: the
full bf16 state dict) -> `StarVLAPolicy` / `StarVLAProcessor`. Supported frameworks: QwenOFT, QwenGR00T, QwenPI,
QwenFast on
Qwen3-VL or Qwen2.5-VL (the base VLM's config.json `model_type`). Names:
`qwen_vl_interface.model.model.{visual,language_model}.*` -> `backbone.*`; the head's `action_model.*` -> `head.*`
(QwenOFT: renamed per `HEAD_NAMES`; the flow heads: as is, the unused `state_encoder` (and QwenPI's DiT output
layers) dropped);
`qwen_vl_interface.model.lm_head.weight` (= the tied embeddings; the hidden states do not use it) is dropped.
The base VLM folder supplies config.json (checked) and tokenizer.json. Convert to an openram checkpoint:
  python -m openram.models.starvla.convert_starvla_checkpoint <run_dir> <base_vlm_dir> <out_dir> [<fast_dir>]
"""

from __future__ import annotations

import dataclasses
import json
import re
import sys
from pathlib import Path
from typing import Literal

import torch
import yaml

from openram.models.backbone.qwen2_5_vl import Qwen2_5VLConfig, load_qwen2_5_vl
from openram.models.backbone.qwen2_5_vl import modeling_qwen2_5_vl as m25
from openram.models.backbone.qwen3_vl import Qwen3VLConfig, load_qwen3_vl
from openram.models.backbone.qwen3_vl import modeling_qwen3_vl as m3
from openram.models.starvla.configuration_starvla import (
    FASTHeadConfig,
    GR00THeadConfig,
    LayerwiseFMHeadConfig,
    StarVLAConfig,
)
from openram.models.starvla.modeling_starvla import FASTHead, StarVLAPolicy, build_head
from openram.models.starvla.processing_starvla import StarVLAProcessor

HEAD_NAMES = [
    (r"^layer_norm1\.", "norm_in."),
    (r"^fc1\.", "fc_in."),
    (r"^mlp_resnet_blocks\.(\d+)\.ffn\.0\.", r"blocks.\1.norm."),
    (r"^mlp_resnet_blocks\.(\d+)\.ffn\.1\.", r"blocks.\1.fc."),
    (r"^layer_norm2\.", "norm_out."),
    (r"^fc2\.", "fc_out."),
]


HEADS: dict[str, Literal["oft", "gr00t", "pi", "fast"]] = {
    "QwenOFT": "oft", "QwenGR00T": "gr00t", "QwenPI": "pi", "QwenFast": "fast"
}  # fmt: skip


def rename(key: str, head: str = "oft") -> str | None:
    """The reference's tensor name -> ours (None: not loaded). `head`: the config's (QwenPI's DiT output layers are
    unused)."""
    if key == "qwen_vl_interface.model.lm_head.weight":
        return None
    if head == "pi" and key.startswith("action_model.model.proj_out_"):
        return None
    if key.startswith("qwen_vl_interface.model.model."):
        return "backbone." + key.removeprefix("qwen_vl_interface.model.model.")
    if key.startswith("action_model.model."):  # QwenOFT's MLP-ResNet
        k = key.removeprefix("action_model.model.")
        for pattern, repl in HEAD_NAMES:
            k, n = re.subn(pattern, repl, k)
            if n:
                return "head." + k
    if key.startswith("action_model.state_encoder."):  # the flow heads', unused: LIBERO runs feed no state
        return None
    if re.match(
        r"action_model\.(model\.(timestep_encoder|transformer_blocks|proj_out_)|action_encoder\.|"
        r"action_decoder\.|future_tokens\.|position_embedding\.)",
        key,
    ):  # QwenGR00T's flow-matching head
        return "head." + key.removeprefix("action_model.")
    raise ValueError(f"unexpected tensor {key}")


def backbone_config(base_vlm: str | Path) -> Qwen3VLConfig | Qwen2_5VLConfig:
    """The backbone of the base VLM folder (its config.json `model_type`), checked against the folder's config.json."""
    hf = json.loads((Path(base_vlm) / "config.json").read_text())
    model_type = hf["model_type"]
    if model_type == "qwen2_5_vl":  # (vocab: -Action adds QwenFast's tokens)
        c = Qwen2_5VLConfig()
        vocab = hf.get("text_config", hf)["vocab_size"]
        c = dataclasses.replace(c, text=dataclasses.replace(c.text, vocab_size=vocab))
        m25.check_hf_config(base_vlm, c.text, c.vision, c.token_ids.image_pad, c.token_ids.vision_start)
        return c
    if model_type == "qwen3_vl":
        m3.check_hf_config(base_vlm, Qwen3VLConfig())
        return Qwen3VLConfig()
    raise ValueError(f"{base_vlm}: unsupported model_type {model_type!r}")


def config_from_run(run_dir: Path, base_vlm: str | Path) -> StarVLAConfig:
    """Our config from the run's config.yaml (framework, chunk, CoT prompt: absent = the bare instruction, as the
    reference), `dataset_statistics.json` (one embodiment: min / max / mask) and the base VLM's backbone."""
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
    fw, data = cfg["framework"], cfg["datasets"]["vla_data"]
    am = fw["action_model"]
    if fw["name"] not in HEADS or am.get("past_action_window_size", 0) != 0 or "image_size" in data:
        raise ValueError(f"{run_dir}/config.yaml: only {sorted(HEADS)} without past actions or a server-side resize")
    (stats,) = json.loads((run_dir / "dataset_statistics.json").read_text()).values()
    a = stats["action"]
    gr00t = GR00THeadConfig()
    if fw["name"] == "QwenGR00T":
        dit = am["diffusion_model_cfg"]
        if (am["action_model_type"], dit["norm_type"], dit.get("positional_embeddings"), dit["final_dropout"],
                am["add_pos_embed"]) != ("DiT-B", "ada_norm", None, True, True):  # fmt: skip
            raise ValueError(f"{run_dir}/config.yaml: only QwenGR00T's released DiT-B configuration")
        gr00t = GR00THeadConfig(
            hidden_size=am["hidden_size"], num_layers=dit["num_layers"], dropout=dit["dropout"],
            interleave_self_attention=dit["interleave_self_attention"], max_seq_len=am["max_seq_len"],
            num_future_tokens=am["num_target_vision_tokens"], noise_beta_alpha=am["noise_beta_alpha"],
            noise_beta_beta=am["noise_beta_beta"], noise_s=am["noise_s"], num_timestep_buckets=am["num_timestep_buckets"],
            num_inference_steps=am["num_inference_timesteps"],
            repeated_diffusion_steps=cfg["trainer"].get("repeated_diffusion_steps", 4),
        )  # fmt: skip
    pi = LayerwiseFMHeadConfig()
    if fw["name"] == "QwenPI":
        dit = am["diffusion_model_cfg"]
        if (dit["norm_type"], dit.get("positional_embeddings"), dit["final_dropout"], am["add_pos_embed"]) != (
            "ada_norm",
            None,
            True,
            True,
        ):
            raise ValueError(f"{run_dir}/config.yaml: only QwenPI's released configuration")
        pi = LayerwiseFMHeadConfig(
            dropout=dit["dropout"], max_seq_len=am["max_seq_len"], num_future_tokens=am["num_target_vision_tokens"],
            noise_beta_alpha=am["noise_beta_alpha"], noise_beta_beta=am["noise_beta_beta"], noise_s=am["noise_s"],
            num_timestep_buckets=am["num_timestep_buckets"], num_inference_steps=am["num_inference_timesteps"],
        )  # fmt: skip
    fast = FASTHeadConfig()
    if fw["name"] == "QwenFast":  # the base VLM's generation config and added action tokens
        g = json.loads((Path(base_vlm) / "generation_config.json").read_text())
        first = json.loads((Path(base_vlm) / "added_tokens.json").read_text())["<robot_action_0>"]
        fast = FASTHeadConfig(action_token_min=first, do_sample=g.get("do_sample", False), repetition_penalty=g["repetition_penalty"],
                              temperature=g["temperature"], top_k=g["top_k"], top_p=g["top_p"],
                              eos_token_ids=tuple(g["eos_token_id"]), pad_token_id=g["pad_token_id"])  # fmt: skip
    return StarVLAConfig(backbone=backbone_config(base_vlm), head=HEADS[fw["name"]], gr00t=gr00t, pi=pi, fast=fast,
                         chunk=am["future_action_window_size"] + 1, action_dim=am["action_dim"],
                         cot_prompt=data.get("CoT_prompt", "{instruction}"), action_min=tuple(a["min"]),
                         action_max=tuple(a["max"]), action_mask=tuple(a["mask"]))  # fmt: skip


def load_policy(run_dir: str | Path, base_vlm: str | Path) -> StarVLAPolicy:
    """The run's weights (bf16, as stored) in a `StarVLAPolicy` built on the meta device (strict); RoPE `inv_freq`
    computed in float32, as `from_pretrained` leaves it. Both the reference's LIBERO server (`.to(torch.bfloat16)`) and
    its DeepSpeed bf16 training then round `inv_freq` too: eval = `policy.to(torch.bfloat16)`, training = `to_dtype`."""
    run_dir = Path(run_dir)
    config = config_from_run(run_dir, base_vlm)
    (ckpt,) = (run_dir / "checkpoints").glob("steps_*_pytorch_model.pt")
    sd = torch.load(ckpt, map_location="cpu", mmap=True, weights_only=True)
    sd = {n: v for k, v in sd.items() if (n := rename(k, config.head)) is not None}
    if config.head == "fast":  # the LM head, tied to the embeddings (the stored copy is dropped)
        sd["head.lm_head.weight"] = sd["backbone.language_model.embed_tokens.weight"]
    with torch.device("meta"):
        policy = StarVLAPolicy(config)
    policy.load_state_dict(sd, strict=True, assign=True)
    if isinstance(policy.head, FASTHead):
        policy.head.lm_head.weight = policy.backbone.language_model.embed_tokens.weight
    policy.backbone.reset_rotary()
    return policy.eval()


def init_policy(base_vlm: str | Path, config: StarVLAConfig | None = None) -> StarVLAPolicy:
    """The training start (`build_framework`): the base VLM's weights (bf16, as `from_pretrained(dtype=torch.bfloat16)`
    loads them) and a freshly initialized head (float32, torch's default init; GR00T's embeddings N(0, 0.02))."""
    config = config or StarVLAConfig()
    with torch.device("meta"):
        policy = StarVLAPolicy(config)
    b = config.backbone
    policy.backbone = load_qwen2_5_vl(base_vlm, b) if isinstance(b, Qwen2_5VLConfig) else load_qwen3_vl(base_vlm, b)
    policy.head = build_head(config)
    if isinstance(policy.head, FASTHead):
        policy.head.lm_head.weight = policy.backbone.language_model.embed_tokens.weight
    return policy


def load_processor(run_dir: str | Path, base_vlm: str | Path, fast: str | Path | None = None) -> StarVLAProcessor:
    """`fast`: the FAST tokenizer folder (physical-intelligence/fast), used for QwenFast only."""
    config = config_from_run(Path(run_dir), base_vlm)
    fast_file = Path(fast) / "tokenizer.json" if fast is not None and config.head == "fast" else None
    return StarVLAProcessor(config, tokenizer_file=Path(base_vlm) / "tokenizer.json", fast_tokenizer_file=fast_file)


def main(run_dir: str, base_vlm: str, out_dir: str, fast: str | None = None) -> None:
    load_policy(run_dir, base_vlm).save_pretrained(out_dir)
    load_processor(run_dir, base_vlm, fast).save_pretrained(out_dir)


if __name__ == "__main__":
    main(*sys.argv[1:])
