"""LingBot-VA weights: a released diffusers-layout folder (e.g. `robbyant/lingbot-va-posttrain-libero-long`:
`transformer/`, `vae/`, `text_encoder/`, `tokenizer/`) -> `LingBotVAPolicy` parameter names. The transformer keeps
the release's names; transformers' UMT5 and diffusers' VAE are renamed to our Wan modules.

  python -m openram.models.lingbot_va.convert_lingbot_va_checkpoint <release_dir> <out_dir>
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file

from openram.models.backbone.wan.vae import WanVAE
from openram.models.lingbot_va.configuration_lingbot_va import LingBotVAConfig
from openram.models.lingbot_va.modeling_lingbot_va import LingBotVAPolicy
from openram.models.lingbot_va.processing_lingbot_va import LingBotVAProcessor

# Copied from openram/models/starvla/convert_starvla_checkpoint.py (WAN_NAMES: its UMT5 and VAE rules)
NAMES = [
    (r"^text_encoder\.shared\.", "text_encoder.token_embedding."),
    (r"^text_encoder\.encoder\.final_layer_norm\.", "text_encoder.norm."),
    (r"^text_encoder\.encoder\.block\.(\d+)\.layer\.0\.SelfAttention\.relative_attention_bias\.",
     r"text_encoder.blocks.\1.pos_embedding.embedding."),
    (r"^text_encoder\.encoder\.block\.(\d+)\.layer\.0\.SelfAttention\.", r"text_encoder.blocks.\1.attn."),
    (r"^text_encoder\.encoder\.block\.(\d+)\.layer\.0\.layer_norm\.", r"text_encoder.blocks.\1.norm1."),
    (r"^text_encoder\.encoder\.block\.(\d+)\.layer\.1\.layer_norm\.", r"text_encoder.blocks.\1.norm2."),
    (r"^text_encoder\.encoder\.block\.(\d+)\.layer\.1\.DenseReluDense\.", r"text_encoder.blocks.\1.ffn."),
    (r"\.ffn\.wi_0\.", ".ffn.gate.0."), (r"\.ffn\.wi_1\.", ".ffn.fc1."), (r"\.ffn\.wo\.", ".ffn.fc2."),
    (r"(resnets\.\d+)\.norm1\.", r"\1.residual.0."), (r"(resnets\.\d+)\.conv1\.", r"\1.residual.2."),
    (r"(resnets\.\d+)\.norm2\.", r"\1.residual.3."), (r"(resnets\.\d+)\.conv2\.", r"\1.residual.6."),
    (r"(resnets\.\d+)\.conv_shortcut\.", r"\1.shortcut."),
    (r"^vae\.quant_conv\.", "vae.conv1."), (r"^vae\.post_quant_conv\.", "vae.conv2."),
    (r"(coder)\.conv_in\.", r"\1.conv1."), (r"(coder)\.norm_out\.", r"\1.head.0."), (r"(coder)\.conv_out\.", r"\1.head.2."),
    (r"\.down_blocks\.(\d+)\.resnets\.", r".downsamples.\1.downsamples."),
    (r"\.down_blocks\.(\d+)\.downsampler\.", r".downsamples.\1.downsamples.2."),
    (r"\.up_blocks\.(\d+)\.resnets\.", r".upsamples.\1.upsamples."),
    (r"\.up_blocks\.(\d+)\.upsampler\.", r".upsamples.\1.upsamples.3."),
    (r"\.mid_block\.resnets\.0\.", ".middle.0."), (r"\.mid_block\.attentions\.0\.", ".middle.1."),
    (r"\.mid_block\.resnets\.1\.", ".middle.2."),
]  # fmt: skip


def rename(key: str) -> str | None:
    """`<component>.<release name>` -> ours (None: not loaded)."""
    if key == "text_encoder.encoder.embed_tokens.weight":
        return None  # (tied to `shared`)
    if key.startswith("transformer.patch_embedding."):
        return None  # Wan's Conv3d patch embedding, unused (the release's model has `patch_embedding_mlp` instead)
    if key.startswith("transformer."):
        return key
    for pattern, repl in NAMES:
        key = re.sub(pattern, repl, key)
    return key


def release_state_dict(release: str | Path, transformer: str | Path | None = None) -> dict[str, torch.Tensor]:
    """Every tensor of the release's transformer / VAE / text encoder, in `LingBotVAPolicy` names, as stored.
    `transformer`: the transformer of another folder instead (`robbyant/lingbot-va-base`, the post-training init: its
    UMT5, VAE and tokenizer are the release's files)."""
    out = {}
    for component in ("transformer", "vae", "text_encoder"):
        folder = Path(transformer if component == "transformer" and transformer is not None else release)
        for f in sorted((folder / component).glob("*.safetensors")):
            for k, v in load_file(f).items():
                name = rename(f"{component}.{k}")
                if name is not None:
                    out[name] = v
    return out


def load_release(
    release: str | Path, config: LingBotVAConfig | None = None, transformer: str | Path | None = None
) -> LingBotVAPolicy:
    """`LingBotVAPolicy` with the release's weights (strict; `transformer`: see `release_state_dict`)."""
    config = config or LingBotVAConfig()
    with torch.device("meta"):
        policy = LingBotVAPolicy(config)
    # real: its latent mean / std buffers are not in the files; frozen as `post_init` froze the meta one
    policy.vae = WanVAE(config.vae_dim, config.vae_dec_dim).requires_grad_(False)
    policy.load_state_dict(release_state_dict(release, transformer), strict=True, assign=True)
    return policy


def main() -> None:
    release, out = Path(sys.argv[1]), Path(sys.argv[2])
    policy = load_release(release)
    policy.to_dtype(torch.bfloat16).save_pretrained(out)
    LingBotVAProcessor(policy.config, tokenizer_file=release / "tokenizer/tokenizer.json").save_pretrained(out)


if __name__ == "__main__":
    main()
