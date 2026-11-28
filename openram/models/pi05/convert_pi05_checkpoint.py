"""π0.5 weights (docs/models/pi05.md): openpi's PyTorch checkpoint (`model.safetensors` written by openpi's
`examples/convert_jax_model_to_pytorch.py` from a released JAX checkpoint) in `Pi05Policy` names, and the PaliGemma
SentencePiece tokenizer as a `tokenizers` file.

openpi's file holds the PaliGemma embedding under `paligemma.lm_head` (tied, deduplicated by `save_model`) and an unused
`gemma_expert.lm_head` (dropped here). Run `python -m openram.models.pi05.convert_pi05_checkpoint tokenizer <sp.model>
<out.json>` where transformers (4.53.2, with sentencepiece and protobuf) is installed: the openpi reference env."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from safetensors.torch import load_file

from openram.models.pi05.configuration_pi05 import Pi05Config
from openram.models.pi05.modeling_pi05 import Pi05Policy, rope_inv_freq

P = "paligemma_with_expert."
RENAMES = (  # openpi prefix -> ours
    (P + "paligemma.model.vision_tower.vision_model.embeddings.", "vision."),
    (P + "paligemma.model.vision_tower.vision_model.encoder.", "vision."),
    (P + "paligemma.model.vision_tower.vision_model.", "vision."),
    (P + "paligemma.model.multi_modal_projector.linear.", "projector."),
    (P + "paligemma.lm_head.", "embed_tokens."),
    (P + "paligemma.model.language_model.embed_tokens.", "embed_tokens."),
    (P + "paligemma.model.language_model.", "vlm."),
    (P + "gemma_expert.model.", "expert."),
    ("", ""),  # action_in_proj, action_out_proj, time_mlp_in, time_mlp_out
)


def convert_state_dict(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    out = {}
    for k, v in sd.items():
        if k == P + "gemma_expert.lm_head.weight":
            continue
        src, dst = next((s, d) for s, d in RENAMES if k.startswith(s))
        out[dst + k.removeprefix(src)] = v
    return out


def load_openpi_policy(
    path: str | Path, config: Pi05Config | None = None, device: str = "cuda", dtype: torch.dtype = torch.bfloat16
) -> Pi05Policy:
    """openpi's `<path>/model.safetensors` as a `Pi05Policy`, built on the meta device and loaded in place; in openpi's
    inference dtypes (bfloat16 but its float32 set, `Pi05Policy.to_dtype`), or float32 (training from a float32
    conversion: the trainer keeps fp32 masters)."""
    config = config or Pi05Config()
    with torch.device("meta"):
        policy = Pi05Policy(config)
    policy.load_state_dict(convert_state_dict(load_file(Path(path) / "model.safetensors")), strict=True, assign=True)
    for gemma, c in ((policy.vlm, config.vlm), (policy.expert, config.expert)):
        gemma.inv_freq = rope_inv_freq(c)  # non-persistent buffer: not in the file
    return policy.to_dtype(dtype).to(device).eval()


def convert_tokenizer(sp_model: str | Path, out: str | Path) -> None:
    """transformers' `GemmaConverter` on the SentencePiece model (gs://big_vision/paligemma_tokenizer.model)."""
    from transformers import GemmaTokenizer  # pyright: ignore[reportMissingImports]
    from transformers.convert_slow_tokenizer import convert_slow_tokenizer  # pyright: ignore[reportMissingImports]

    convert_slow_tokenizer(GemmaTokenizer(vocab_file=str(sp_model))).save(str(out))


if __name__ == "__main__":
    if sys.argv[1] == "tokenizer":
        convert_tokenizer(sys.argv[2], sys.argv[3])
