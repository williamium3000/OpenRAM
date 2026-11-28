"""A released lerobot SmolVLA checkpoint (`config.json`, `model.safetensors`, the processor pipeline's normalizer
`policy_preprocessor_step_*_normalizer_processor.safetensors`; e.g. `HuggingFaceVLA/smolvla_libero`) ->
`SmolVLAPolicy` / `SmolVLAProcessor`. Names: `model.vlm_with_expert.vlm.model.*` -> `vlm.*`,
`model.vlm_with_expert.lm_expert.*` -> `expert.*`, `model.<projection>.*` -> `<projection>.*`, the VLM's `lm_head`
dropped. Tensors keep their stored dtypes (bf16 VLM / expert, float32 projections and cross-attention k / v). The
tokenizer comes from the SmolVLM2 folder (the config's `vlm_model_name` does not exist on the Hub).
  python -m openram.models.smolvla.convert_smolvla_checkpoint <ckpt_dir> <smolvlm2_dir> <out_dir>
"""

from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file

from openram.models.backbone.smolvlm import SmolVLMConfig, SmolVLMTextConfig
from openram.models.backbone.smolvlm.modeling_smolvlm import RotaryEmbedding
from openram.models.smolvla.configuration_smolvla import SmolVLAConfig
from openram.models.smolvla.modeling_smolvla import SmolVLAPolicy, decoder_layers
from openram.models.smolvla.processing_smolvla import SmolVLAProcessor


def rename(key: str) -> str | None:
    if key == "model.vlm_with_expert.vlm.lm_head.weight":
        return None
    for old, new in (("model.vlm_with_expert.vlm.model.", "vlm."), ("model.vlm_with_expert.lm_expert.", "expert."),
                     ("model.", "")):  # fmt: skip
        if key.startswith(old):
            return new + key.removeprefix(old)
    raise ValueError(f"unexpected tensor {key}")


def config_from_checkpoint(ckpt_dir: str | Path) -> SmolVLAConfig:
    """Our config from the lerobot config.json (the released architecture only) and its normalizer statistics."""
    ckpt_dir = Path(ckpt_dir)
    cfg = json.loads((ckpt_dir / "config.json").read_text())
    expected = {"attention_mode": "cross_attn", "self_attn_every_n_layers": 2, "num_expert_layers": -1,
                "add_image_special_tokens": False, "adapt_to_pi_aloha": False, "empty_cameras": 0, "prefix_length": 0,
                "pad_language_to": "longest", "n_obs_steps": 1,
                "train_expert_only": True, "freeze_vision_encoder": True}  # (SmolVLAPolicy freezes the whole VLM)  # fmt: skip
    if (
        any(cfg[k] != v for k, v in expected.items())
        or cfg["resize_imgs_with_padding"][0] != cfg["resize_imgs_with_padding"][1]
    ):
        raise ValueError(f"{ckpt_dir}/config.json: unsupported settings (expected {expected}, square resize)")
    (norm,) = ckpt_dir.glob("policy_preprocessor_step_*_normalizer_processor.safetensors")
    stats = {k: tuple(v.tolist()) for k, v in load_file(str(norm)).items()}
    text = SmolVLMTextConfig()
    num_layers = cfg["num_vlm_layers"] if cfg["num_vlm_layers"] > 0 else text.num_layers
    images = [
        k.removeprefix("observation.images.") for k in cfg["input_features"] if k.startswith("observation.images.")
    ]
    return SmolVLAConfig(
        backbone=SmolVLMConfig(text=dataclasses.replace(text, num_layers=num_layers)),
        expert_width_multiplier=cfg["expert_width_multiplier"], chunk_size=cfg["chunk_size"], num_steps=cfg["num_steps"],
        min_period=cfg["min_period"], max_period=cfg["max_period"],
        state_dim=cfg["input_features"]["observation.state"]["shape"][0],
        action_dim=cfg["output_features"]["action"]["shape"][0], max_state_dim=cfg["max_state_dim"],
        max_action_dim=cfg["max_action_dim"], state_mean=stats["observation.state.mean"],
        state_std=stats["observation.state.std"], action_mean=stats["action.mean"], action_std=stats["action.std"],
        cameras=tuple({"image": "image", "image2": "wrist_image"}[k] for k in images),
        image_size=cfg["resize_imgs_with_padding"][0], tokenizer_max_length=cfg["tokenizer_max_length"],
    )  # fmt: skip


def load_policy(ckpt_dir: str | Path) -> SmolVLAPolicy:
    """The checkpoint's tensors (their stored dtypes) in a `SmolVLAPolicy` built on the meta device (strict)."""
    config = config_from_checkpoint(ckpt_dir)
    sd = load_file(str(Path(ckpt_dir) / "model.safetensors"))
    sd = {n: v for k, v in sd.items() if (n := rename(k)) is not None}
    with torch.device("meta"):
        policy = SmolVLAPolicy(config)
    expected = {k: v.dtype for k, v in policy.state_dict().items()}
    if wrong := [k for k, v in sd.items() if k in expected and v.dtype != expected[k]]:
        raise ValueError(f"stored dtypes differ from the policy's: {wrong[:5]}")
    policy.load_state_dict(sd, strict=True, assign=True)
    policy.vlm.text_model.rotary_emb = RotaryEmbedding(config.backbone.text)  # (unused: SmolVLA has its own RoPE)
    return policy.eval()


def init_policy(smolvlm_dir: str | Path, config: SmolVLAConfig) -> SmolVLAPolicy:
    """The training start of the released recipe (lerobot `load_vlm_weights=True`; the same distribution, not the
    reference's random draws): SmolVLM2's weights (float32 on the
    Hub, rounded to bf16 as `from_pretrained(torch_dtype="bfloat16")`; its first `backbone.text.num_layers` text
    layers), the expert as transformers' `_init_weights` builds it (Linear N(0, 0.02), RMSNorm 1) except its
    cross-attention k / v and the projections (plain `nn.Linear`s with torch's default init, built after it).
    (The released checkpoint's VLM tensors equal SmolVLM2-500M-Video-Instruct's: the VLM was frozen.)"""
    policy = SmolVLAPolicy(config)
    n = config.backbone.text.num_layers
    sd = {k.removeprefix("model."): v for k, v in load_file(str(Path(smolvlm_dir) / "model.safetensors")).items()}
    keep = lambda k: k != "lm_head.weight" and not (k.startswith("text_model.layers.") and int(k.split(".")[2]) >= n)  # noqa: E731
    policy.vlm.load_state_dict({k: v for k, v in sd.items() if keep(k)}, strict=True)
    cross = {
        id(m)
        for layer in decoder_layers(policy.expert)[1::2]
        for m in (layer.self_attn.k_proj, layer.self_attn.v_proj)
    }
    with torch.no_grad():
        for m in policy.expert.modules():
            if isinstance(m, torch.nn.Linear) and id(m) not in cross:
                m.weight.normal_(mean=0.0, std=0.02)
    return policy


def load_processor(ckpt_dir: str | Path, smolvlm_dir: str | Path) -> SmolVLAProcessor:
    return SmolVLAProcessor(config_from_checkpoint(ckpt_dir), tokenizer_file=Path(smolvlm_dir) / "tokenizer.json")


def main(ckpt_dir: str, smolvlm_dir: str, out_dir: str) -> None:
    load_policy(ckpt_dir).save_pretrained(out_dir)
    load_processor(ckpt_dir, smolvlm_dir).save_pretrained(out_dir)


if __name__ == "__main__":
    main(*sys.argv[1:])
