"""ReconVLA weights (docs/models/reconvla.md): a released checkpoint (`zzyzyzy/ReconVLA/<ckpt>`: HF shards in the
reference's `RossQwen2ForCausalLM` names, bf16) in `ReconVLAPolicy` names, with the weights the reference does not take
from it: SigLIP from the original `google/siglip-so400m-patch14-384` (float32; the checkpoint's copy is its bf16
rounding, dropped by `from_pretrained`) and the VAE from `--mm_pixel_decoder` (ModelScope `zzyzzzz699/
recon_pretrained_vae`, = the checkpoint's copy). Also the Qwen2 fast tokenizer built from the checkpoint's
vocab.json / merges.txt as transformers 4.43.1 `Qwen2Converter` builds it."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors.torch import load_file
from tokenizers import AddedToken, Regex, Tokenizer, decoders, normalizers, pre_tokenizers, processors
from tokenizers.models import BPE

from openram.models.reconvla.configuration_reconvla import ReconVLAConfig
from openram.models.reconvla.modeling_reconvla import ReconVLAPolicy

PRETOKENIZE_REGEX = r"""(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"""
LLM_KEYS = ("model.layers.", "model.embed_tokens.", "model.norm.")


def convert_state_dict(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Released checkpoint -> policy names, without the vision tower and the VAE (taken from their own files)."""
    out = {}
    for k, v in sd.items():
        if k.startswith(("model.vision_tower.", "model.pixel_decoder.")):
            continue
        if k.startswith(LLM_KEYS):
            out["llm." + k.removeprefix("model.")] = v
        elif k.startswith(("model.mm_projector.", "model.mm_inv_projector.")) or k == "lm_head.weight":
            out[k.removeprefix("model.")] = v
        else:
            raise KeyError(f"unexpected checkpoint key {k}")
    return out


def siglip_state_dict(sd: dict[str, torch.Tensor], num_layers: int) -> dict[str, torch.Tensor]:
    """SigLIP (vision + text) checkpoint -> `vision.*`: the embeddings and the first `num_layers` encoder layers."""

    def kept(k: str) -> bool:
        layer = k.startswith("vision_model.encoder.layers.") and int(k.split(".")[3]) < num_layers
        return layer or k.startswith("vision_model.embeddings.")

    return {"vision." + k.removeprefix("vision_model."): v for k, v in sd.items() if kept(k)}


def released_policy_state_dict(
    ckpt: str | Path, siglip: str | Path, vae: str | Path, config: ReconVLAConfig
) -> dict[str, torch.Tensor]:
    ckpt = Path(ckpt)
    files = sorted(set(json.loads((ckpt / "model.safetensors.index.json").read_text())["weight_map"].values()))
    sd = convert_state_dict({k: v for f in files for k, v in load_file(ckpt / f).items()})
    sd |= siglip_state_dict(load_file(Path(siglip) / "model.safetensors"), config.vision.num_layers)
    vae_sd = load_file(Path(vae) / "diffusion_pytorch_model.safetensors")
    return sd | {f"vae.{k}": v for k, v in vae_sd.items() if k.startswith("encoder.")}


def load_released_policy(ckpt: str | Path, siglip: str | Path, vae: str | Path) -> ReconVLAPolicy:
    """The released checkpoint as a `ReconVLAPolicy` (default config), built on the meta device and loaded in place,
    float32 on cuda, as the eval server runs it."""
    config = ReconVLAConfig()
    with torch.device("meta"):
        policy = ReconVLAPolicy(config)
    policy.load_state_dict(released_policy_state_dict(ckpt, siglip, vae, config), strict=True, assign=True)
    return policy.to_dtype(torch.float32).to("cuda").eval()


def qwen2_tokenizer(ckpt: str | Path) -> Tokenizer:
    """`Qwen2Converter.converted` on the checkpoint's vocab.json / merges.txt, plus its added tokens."""
    ckpt = Path(ckpt)
    vocab = json.loads((ckpt / "vocab.json").read_text())
    lines = (ckpt / "merges.txt").read_text(encoding="utf-8").split("\n")
    merges = [(a, b) for a, b in (m.split() for m in lines if m and not m.startswith("#version"))]
    tok = Tokenizer(BPE(vocab=vocab, merges=merges, dropout=None, unk_token=None, continuing_subword_prefix="",
                        end_of_word_suffix="", fuse_unk=False, byte_fallback=False))  # fmt: skip
    tok.normalizer = normalizers.NFC()  # type: ignore[assignment]
    tok.pre_tokenizer = pre_tokenizers.Sequence(  # type: ignore[assignment]
        [
            pre_tokenizers.Split(Regex(PRETOKENIZE_REGEX), behavior="isolated", invert=False),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    tok.decoder = decoders.ByteLevel()  # type: ignore[assignment]
    tok.post_processor = processors.ByteLevel(trim_offsets=False)  # type: ignore[assignment]
    added = json.loads((ckpt / "added_tokens.json").read_text())
    tok.add_special_tokens(
        [AddedToken(t, special=True, normalized=False) for t, _ in sorted(added.items(), key=lambda x: x[1])]
    )
    for t, i in added.items():
        assert tok.token_to_id(t) == i, f"added token {t} got id {tok.token_to_id(t)}, expected {i}"
    return tok
