"""Tests for `actionkit.data.stats`: normalization-stat (de)serialization and computation."""

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from actionkit.data.stats import compute_min_max, load_norm_stats, save_norm_stats
from tests.data.test_lerobot import _write_dataset


def _stats():
    return {
        "aloha": {
            "action": {"min": torch.zeros(14), "max": torch.ones(14)},
            "observation.state": {"q01": torch.full((14,), -1.0), "q99": torch.full((14,), 2.0)},
        },
        "franka": {"action": {"mean": torch.zeros(7), "std": torch.ones(7)}},
    }


def test_roundtrip(tmp_path):
    path = tmp_path / "norm_stats.safetensors"
    save_norm_stats(path, _stats())
    loaded = load_norm_stats(path)
    expected = _stats()
    assert loaded.keys() == expected.keys()
    for emb, feats in expected.items():
        assert loaded[emb].keys() == feats.keys()
        for feat, stats in feats.items():
            assert loaded[emb][feat].keys() == stats.keys()
            for name, value in stats.items():
                torch.testing.assert_close(loaded[emb][feat][name], value, rtol=0, atol=0)
                assert loaded[emb][feat][name].dtype == torch.float32


def test_separator_in_name_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="/"):
        save_norm_stats(tmp_path / "s.safetensors", {"a/b": {"action": {"min": torch.zeros(1)}}})


def test_compute_min_max_pools_every_frame_of_every_dataset(tmp_path):
    roots = [tmp_path / "a", tmp_path / "b"]
    for r in roots:
        r.mkdir()
        _write_dataset(r, with_video=False)  # rows g = 0..7: state [g, -g], action [10 g]
    data = roots[1] / "data" / "chunk-000" / "file-000.parquet"  # shift the second dataset's actions
    table = pq.read_table(data)
    actions = pa.array([[a[0] - 100.0] for a in table["action"].to_pylist()], type=table.schema.field("action").type)
    pq.write_table(table.set_column(table.schema.get_field_index("action"), "action", actions), data)

    stats = compute_min_max(roots, ["observation.state", "action"])
    assert stats["observation.state"]["min"].tolist() == [0.0, -7.0]
    assert stats["observation.state"]["max"].tolist() == [7.0, 0.0]
    assert stats["action"]["min"].tolist() == [-100.0] and stats["action"]["max"].tolist() == [70.0]
    assert stats["action"]["min"].dtype == torch.float32
