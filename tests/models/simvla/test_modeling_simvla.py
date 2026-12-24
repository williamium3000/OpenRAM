"""SimVLA on a tiny config (CPU): the common policy contract and the reference semantics the port relies on (the
bit-exact checks against the reference run on the server: scripts/parity/simvla*.py)."""

from __future__ import annotations

import pytest
import torch

from openram.models.simvla import SimVLAConfig, SimVLAPolicy, SimVLAProcessor
from openram.models.simvla.convert_simvla_checkpoint import rename
from tests.models.smolvla.tiny import make_samples, tiny_backbone
from tests.models.vla0.tiny import tiny_tokenizer
from tests.test_modeling_common import PolicyTesterMixin


def tiny_config(tokenizer_file) -> SimVLAConfig:
    return SimVLAConfig(backbone=tiny_backbone(tokenizer_file), hidden_size=32, depth=2, num_heads=4, dim_time=8,
                        max_len_seq=64, num_actions=4, num_inference_steps=4, image_size=16, max_text_len=12)  # fmt: skip


class TestSimVLAPolicy(PolicyTesterMixin):
    policy_class = SimVLAPolicy
    processor_class = SimVLAProcessor
    overfit_steps, overfit_lr = 1000, 1e-3  # training dropout (0.1)

    @pytest.fixture(autouse=True)
    def _tokenizer(self, tmp_path):
        self.tokenizer_file = tiny_tokenizer(tmp_path)

    def get_config(self):
        return tiny_config(self.tokenizer_file)

    def get_processor(self, config):
        assert isinstance(config, SimVLAConfig)
        return SimVLAProcessor(config, tokenizer_file=self.tokenizer_file)

    def get_samples(self, config, n):
        assert isinstance(config, SimVLAConfig)
        return make_samples(n, config.num_actions, config.cameras)

    def expected_action_shape(self, config, batch_size):
        assert isinstance(config, SimVLAConfig)
        return (batch_size, config.num_actions, config.action_dim)

    def model_space_actions(self, model_inputs):
        c = self.get_config()
        return (model_inputs["actions"] - torch.tensor(c.action_mean)) / (torch.tensor(c.action_std) + 1e-6)

    def test_processor_train_infer_consistency(self):
        """Replaces the common P2 check: the reference resizes training frames bicubic with a color jitter (its
        dataset) and eval frames bilinear (its server); text and state must agree."""
        _, processor, samples = self._build()
        train, infer = processor(samples, mode="train"), processor(self._strip_targets(samples), mode="infer")
        assert set(infer) <= set(train)
        for key in ("input_ids", "proprio"):
            assert torch.equal(train[key], infer[key]), key
        assert train["pixel_values"].shape == infer["pixel_values"].shape


def test_chunk_starts_after_the_observation():
    """Their dataset's `action_slice`: the chunk of the frame t is actions t+1 .. t+num_actions."""
    assert SimVLAConfig().data_requirements().action_offsets() == tuple(range(1, 11))


def test_text_is_padded_to_max_text_len(tmp_path):
    file = tiny_tokenizer(tmp_path)
    processor = SimVLAProcessor(tiny_config(file), tokenizer_file=file)
    assert processor.tokenize("ab") == [*processor.tokenizer.encode("ab").ids, *[2] * 10]
    assert len(processor.tokenize("x" * 40)) == 12


def test_rename_covers_the_release_layout():
    assert rename("vlm.lm_head.weight") is None
    assert rename("vlm.model.connector.modality_projection.proj.weight") == (
        "backbone.connector.modality_projection.proj.weight"
    )
    assert rename("transformer.blocks.3.attn.qkv.bias") == "head.blocks.3.attn.qkv.bias"
    with pytest.raises(ValueError):
        rename("other.weight")
