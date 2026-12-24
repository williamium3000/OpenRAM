"""A released lerobot-experiments VLA-0-Smol checkpoint (`config.json`, `model.safetensors`, the normalizer
`policy_preprocessor_step_3_normalizer_processor.safetensors`; `Robot-Learning-Collective/VLA-0-Smol`) ->
`VLA0SmolPolicy` / `VLA0SmolProcessor`. Names: `model.vlm.model.*` -> `backbone.*`, `model.vlm.lm_head.*` ->
`lm_head.*`. Tensors keep their stored dtypes (float32 throughout). The tokenizer comes from the SmolVLM2 folder
(the processor adds <MASK_ACT> itself, as the reference's `add_tokens`).
  python -m openram.models.vla0_smol.convert_vla0_smol_checkpoint <ckpt_dir> <smolvlm2_dir> <out_dir>
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file

from openram.models.backbone.smolvlm.modeling_smolvlm import RotaryEmbedding
from openram.models.vla0_smol.configuration_vla0_smol import VLA0SmolConfig
from openram.models.vla0_smol.modeling_vla0_smol import VLA0SmolPolicy
from openram.models.vla0_smol.processing_vla0_smol import VLA0SmolProcessor


def rename(key: str) -> str:
    for old, new in (("model.vlm.model.", "backbone."), ("model.vlm.", "")):
        if key.startswith(old):
            return new + key.removeprefix(old)
    raise ValueError(f"unexpected tensor {key}")


def config_from_checkpoint(ckpt_dir: str | Path) -> VLA0SmolConfig:
    """Our config from the lerobot config.json (the released architecture only) and its normalizer statistics."""
    ckpt_dir = Path(ckpt_dir)
    cfg = json.loads((ckpt_dir / "config.json").read_text())
    expected = {"n_obs_steps": 1, "vlm_checkpoint": "HuggingFaceTB/SmolVLM2-500M-Video-Instruct",
                "precision": "float32", "do_image_splitting": False, "relative_actions": False,
                "start_actions_token": 49279, "n_action_bins": 512, "n_state_bins": 512,
                "normalization_mapping": {"VISUAL": "IDENTITY", "STATE": "MIN_MAX", "ACTION": "MIN_MAX"}}  # fmt: skip
    if any(cfg[k] != v for k, v in expected.items()) or cfg["crop_shape"][0] != cfg["crop_shape"][1]:
        raise ValueError(f"{ckpt_dir}/config.json: unsupported settings (expected {expected}, square crop)")
    (norm,) = ckpt_dir.glob("policy_preprocessor_step_*_normalizer_processor.safetensors")
    stats = {k: tuple(v.tolist()) for k, v in load_file(str(norm)).items()}
    images = [
        k.removeprefix("observation.images.") for k in cfg["input_features"] if k.startswith("observation.images.")
    ]
    return VLA0SmolConfig(
        chunk=cfg["chunk_size"], action_dim=cfg["output_features"]["action"]["shape"][0],
        state_dim=cfg["input_features"]["observation.state"]["shape"][0], num_bins=cfg["n_action_bins"],
        use_state=cfg["use_state"], state_min=stats["observation.state.min"], state_max=stats["observation.state.max"],
        action_min=stats["action.min"], action_max=stats["action.max"], cameras=tuple(images),
        crop=cfg["crop_shape"][0], mask_aug=cfg["action_mask_aug_per"], mask_skip=cfg["action_mask_skip_per"],
        max_decoding_steps=cfg["max_decoding_steps"], amp=cfg["use_amp"],
    )  # fmt: skip


def load_policy(ckpt_dir: str | Path) -> VLA0SmolPolicy:
    """The checkpoint's tensors (their stored dtypes) in a `VLA0SmolPolicy` built on the meta device (strict)."""
    config = config_from_checkpoint(ckpt_dir)
    sd = {rename(k): v for k, v in load_file(str(Path(ckpt_dir) / "model.safetensors")).items()}
    with torch.device("meta"):
        policy = VLA0SmolPolicy(config)
    expected = {k: v.dtype for k, v in policy.state_dict().items()}
    if wrong := [k for k, v in sd.items() if k in expected and v.dtype != expected[k]]:
        raise ValueError(f"stored dtypes differ from the policy's: {wrong[:5]}")
    policy.load_state_dict(sd, strict=True, assign=True)
    text = policy.backbone.text_model
    text.rotary_emb = RotaryEmbedding(config.backbone.text)  # the buffer is not in the state dict (meta otherwise)
    return policy.eval()


def init_policy(smolvlm_dir: str | Path, config: VLA0SmolConfig) -> VLA0SmolPolicy:
    """The training start of the released recipe (the same distribution, not the reference's draws): SmolVLM2's
    float32 weights, the <MASK_ACT> rows of embed_tokens and lm_head N(0, initializer_range 0.02)
    (`resize_token_embeddings(49281, mean_resizing=False)`)."""
    policy = VLA0SmolPolicy(config)
    sd = {k.removeprefix("model."): v for k, v in load_file(str(Path(smolvlm_dir) / "model.safetensors")).items()}
    head = sd.pop("lm_head.weight")
    old = sd["text_model.embed_tokens.weight"].shape[0]
    with torch.no_grad():
        for dst, src in ((policy.backbone.text_model.embed_tokens.weight, sd["text_model.embed_tokens.weight"]),
                         (policy.lm_head.weight, head)):  # fmt: skip
            dst[:old] = src
            dst[old:].normal_(mean=0.0, std=0.02)
    sd.pop("text_model.embed_tokens.weight")
    missing, unexpected = policy.backbone.load_state_dict(sd, strict=False)
    if unexpected or [k for k in missing if k != "text_model.embed_tokens.weight"]:
        raise ValueError(f"unexpected keys {unexpected} / missing {missing}")
    return policy


def load_processor(ckpt_dir: str | Path, smolvlm_dir: str | Path) -> VLA0SmolProcessor:
    return VLA0SmolProcessor(config_from_checkpoint(ckpt_dir), tokenizer_file=Path(smolvlm_dir) / "tokenizer.json")


def main(ckpt_dir: str, smolvlm_dir: str, out_dir: str) -> None:
    load_policy(ckpt_dir).save_pretrained(out_dir)
    load_processor(ckpt_dir, smolvlm_dir).save_pretrained(out_dir)


if __name__ == "__main__":
    main(*sys.argv[1:])
