"""Conversion of the released Cosmos Policy files (synthetic stand-ins)."""

import json
import pickle

import pytest
import torch

from openram.models.cosmos_policy.convert_cosmos_policy_checkpoint import (
    convert_state_dict,
    released_norm_stats,
    released_text_embeddings,
)


def test_convert_state_dict_drops_counters_rope_buffers_and_te_metadata():
    ckpt = {
        "net.accum_iteration": torch.tensor(3),
        "net.pos_embedder.seq": torch.arange(4.0),
        "net.blocks.0.self_attn.q_norm.weight": torch.ones(2),
        "net.blocks.0.self_attn.q_norm._extra_state": torch.zeros(5, dtype=torch.uint8),
    }
    vae = {"encoder.conv1.weight": torch.ones(2), "conv1.bias": torch.ones(1), "decoder.conv1.weight": torch.ones(1)}
    out = convert_state_dict(ckpt, vae)
    assert sorted(out) == ["net.blocks.0.self_attn.q_norm.weight", "vae.conv1.bias", "vae.encoder.conv1.weight"]


def test_released_norm_stats_requires_float32_values(tmp_path):
    names = [f"{p}_{s}" for p in ("actions", "proprio") for s in ("min", "max", "mean", "std", "median")]
    data = {n: [0.5, -1.25] for n in names}
    (tmp_path / "s.json").write_text(json.dumps(data))
    stats = released_norm_stats(tmp_path / "s.json")["libero"]
    assert torch.equal(stats["meta.robot_states"]["min"], torch.tensor([0.5, -1.25]))
    data["actions_min"] = [0.1]  # not a float32 number
    (tmp_path / "s.json").write_text(json.dumps(data))
    with pytest.raises(ValueError, match="float32"):
        released_norm_stats(tmp_path / "s.json")


def test_released_text_embeddings_drop_the_batch_dim(tmp_path):
    table = {"pick up the bowl": torch.randn(1, 5, 3).to(torch.bfloat16)}
    (tmp_path / "t.pkl").write_bytes(pickle.dumps(table))
    out = released_text_embeddings(tmp_path / "t.pkl")
    assert out["pick up the bowl"].shape == (5, 3) and torch.equal(
        out["pick up the bowl"], table["pick up the bowl"][0]
    )
