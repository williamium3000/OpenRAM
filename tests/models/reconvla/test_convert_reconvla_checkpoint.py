"""ReconVLA checkpoint conversion: key mapping onto the tiny policy, and the Qwen2 tokenizer build (CPU)."""

import json

import pytest
import torch

from openram.models.reconvla import ReconVLAPolicy
from openram.models.reconvla.convert_reconvla_checkpoint import (
    convert_state_dict,
    qwen2_tokenizer,
    siglip_state_dict,
)
from tests.models.reconvla.tiny import tiny_config, tiny_tokenizer


def test_released_names_cover_the_policy(tmp_path):
    config = tiny_config(tiny_tokenizer(tmp_path))
    policy = ReconVLAPolicy(config)
    ours = policy.state_dict()
    # rebuild the reference names: checkpoint (RossQwen2ForCausalLM), SigLIP file (SiglipModel), diffusers VAE
    ckpt, siglip = {}, {}
    for k, v in ours.items():
        if k.startswith("llm."):
            ckpt["model." + k.removeprefix("llm.")] = v
        elif k.startswith(("mm_projector.", "mm_inv_projector.")):
            ckpt["model." + k] = v
        elif k == "lm_head.weight":
            ckpt[k] = v
        elif k.startswith("vision."):
            siglip["vision_model." + k.removeprefix("vision.")] = v
    ckpt["model.vision_tower.vision_tower.vision_model.post_layernorm.weight"] = torch.zeros(1)  # dropped
    ckpt["model.pixel_decoder.pixel_decoder.decoder.conv_in.weight"] = torch.zeros(1)  # dropped
    siglip["vision_model.encoder.layers.5.mlp.fc1.weight"] = torch.zeros(1)  # past num_layers: dropped
    siglip["vision_model.post_layernorm.weight"] = torch.zeros(1)
    siglip["text_model.embeddings.token_embedding.weight"] = torch.zeros(1)
    converted = convert_state_dict(ckpt) | siglip_state_dict(siglip, config.vision.num_layers)
    vae = {k: v for k, v in ours.items() if k.startswith("vae.")}
    assert set(converted) | set(vae) == set(ours)
    with pytest.raises(KeyError):
        convert_state_dict({"model.something_new.weight": torch.zeros(1)})


def test_qwen2_tokenizer_from_vocab_and_merges(tmp_path):
    vocab = {"a": 0, "b": 1, "Ġ": 2, "ab": 3, "Ġab": 4}
    (tmp_path / "vocab.json").write_text(json.dumps(vocab))
    (tmp_path / "merges.txt").write_text("#version: 0.2\na b\nĠ ab\n")
    (tmp_path / "added_tokens.json").write_text(json.dumps({"<|endoftext|>": 5, "<|im_start|>": 6, "<|im_end|>": 7}))
    tok = qwen2_tokenizer(tmp_path)
    assert tok.encode("ab ab<|im_end|>").ids == [3, 4, 7]
    assert tok.decode([3, 4, 7], skip_special_tokens=False) == "ab ab<|im_end|>"
