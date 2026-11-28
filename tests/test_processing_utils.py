"""Tests for `PolicyProcessor` serialization."""

import torch

from tests.toy_policy import ToyConfig, ToyProcessor, make_toy_stats


def test_save_and_load_with_stats(tmp_path):
    cfg = ToyConfig()
    ToyProcessor(cfg, stats=make_toy_stats(cfg)).save_pretrained(tmp_path)
    q = ToyProcessor.from_pretrained(tmp_path)
    assert q.config == cfg and q.stats is not None
    torch.testing.assert_close(q.stats["toy_robot"]["action"]["max"], torch.full((2,), 3.0))


def test_save_without_stats_removes_stale_stats(tmp_path):
    cfg = ToyConfig()
    ToyProcessor(cfg, stats=make_toy_stats(cfg)).save_pretrained(tmp_path)
    ToyProcessor(cfg).save_pretrained(tmp_path)
    assert ToyProcessor.from_pretrained(tmp_path).stats is None


class _ExtraProcessor(ToyProcessor):
    """A processor with extra on-disk state (stands in for a tokenizer)."""

    def __init__(self, config, stats=None, vocab: list[str] | None = None):
        super().__init__(config, stats=stats)
        self.vocab = vocab

    def save_extra(self, save_directory):
        (save_directory / "vocab.txt").write_text("\n".join(self.vocab or []))

    @classmethod
    def load_extra_kwargs(cls, path):
        return {"vocab": (path / "vocab.txt").read_text().split("\n")}


def test_extra_state_roundtrip(tmp_path):
    _ExtraProcessor(ToyConfig(), vocab=["a", "b"]).save_pretrained(tmp_path)
    assert _ExtraProcessor.from_pretrained(tmp_path).vocab == ["a", "b"]
