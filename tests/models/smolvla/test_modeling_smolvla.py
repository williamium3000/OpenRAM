"""SmolVLA on a tiny config (CPU): the common policy contract and the reference semantics the port relies on (the
bit-exact checks against lerobot run on the server: scripts/parity/smolvla*.py)."""

from __future__ import annotations

import pytest
import torch

from openram.models.smolvla import SmolVLAConfig, SmolVLAPolicy, SmolVLAProcessor
from openram.models.smolvla.convert_smolvla_checkpoint import rename
from openram.models.smolvla.modeling_smolvla import make_att_2d_masks
from tests.models.smolvla.tiny import make_samples, tiny_backbone
from tests.models.vla0.tiny import tiny_tokenizer
from tests.test_modeling_common import PolicyTesterMixin


def tiny_config(tokenizer_file) -> SmolVLAConfig:
    return SmolVLAConfig(backbone=tiny_backbone(tokenizer_file), expert_width_multiplier=1.0, chunk_size=4, num_steps=4,
                         max_state_dim=10, max_action_dim=9, image_size=16, tokenizer_max_length=12)  # fmt: skip


class TestSmolVLAPolicy(PolicyTesterMixin):
    policy_class = SmolVLAPolicy
    processor_class = SmolVLAProcessor
    overfit_steps, overfit_lr = 2000, 1e-3  # a frozen random VLM: the expert alone fits

    def test_overfit_smoke(self, monkeypatch):
        """In float32: bf16 weights updated in bf16 (the reference's expert) stall short of an exact fit."""
        build = self._build

        def build_float32():
            policy, processor, samples = build()
            return policy.to_dtype(torch.float32), processor, samples

        monkeypatch.setattr(self, "_build", build_float32)
        super().test_overfit_smoke()

    @pytest.fixture(autouse=True)
    def _tokenizer(self, tmp_path):
        self.tokenizer_file = tiny_tokenizer(tmp_path)

    def get_config(self):
        return tiny_config(self.tokenizer_file)

    def get_processor(self, config):
        assert isinstance(config, SmolVLAConfig)
        return SmolVLAProcessor(config, tokenizer_file=self.tokenizer_file)

    def get_samples(self, config, n):
        assert isinstance(config, SmolVLAConfig)
        return make_samples(n, config.chunk_size, config.cameras)

    def expected_action_shape(self, config, batch_size):
        assert isinstance(config, SmolVLAConfig)
        return (batch_size, config.chunk_size, config.action_dim)

    def model_space_actions(self, model_inputs):
        c = self.get_config()
        return (model_inputs["actions"] - torch.tensor(c.action_mean)) / torch.tensor(c.action_std)


def test_reference_dtypes(tmp_path):
    """bf16 VLM and expert; float32 projections and cross-attention (odd layers') key / value projections."""
    policy = SmolVLAPolicy(tiny_config(tiny_tokenizer(tmp_path)))
    fp32 = {n for n, p in policy.named_parameters() if p.dtype == torch.float32}
    assert all(p.dtype == torch.bfloat16 for n, p in policy.named_parameters() if n not in fp32)
    want = {f"expert.layers.{i}.self_attn.{k}_proj.weight" for i in (1, 3) for k in "kv"}
    assert {n for n in fp32 if n.startswith("expert.")} == want
    assert {n.split(".")[0] for n in fp32 if not n.startswith("expert.")} == {
        "state_proj", "action_in_proj", "action_out_proj", "action_time_mlp_in", "action_time_mlp_out"
    }  # fmt: skip


def test_attention_blocks():
    """Images and language see each other, the state sees them, each action sees the prefix and earlier actions."""
    pad = torch.tensor([[True, True, False, True, True, True]])  # image, lang, lang pad, state, action 0, action 1
    att = torch.tensor([[0, 0, 0, 1, 1, 1]])
    m = make_att_2d_masks(pad, att)[0].int().tolist()
    assert m == [[1, 1, 0, 0, 0, 0], [1, 1, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0], [1, 1, 0, 1, 0, 0], [1, 1, 0, 1, 1, 0],
                 [1, 1, 0, 1, 1, 1]]  # fmt: skip


def test_cached_denoising_equals_the_full_forward(tmp_path):
    """The velocity of one denoising step over the prefix's KV cache = the training forward's on the same x_t, t."""
    config = tiny_config(tiny_tokenizer(tmp_path))
    torch.manual_seed(0)
    policy = SmolVLAPolicy(config).eval()
    processor = SmolVLAProcessor(config, tokenizer_file=tmp_path / "tokenizer.json")
    inputs = processor(make_samples(2, config.chunk_size, config.cameras), mode="infer")
    x_t, t = torch.randn(2, config.chunk_size, config.max_action_dim), torch.tensor([0.7, 0.3])
    with torch.no_grad():
        cached = policy.denoise_step(policy.encode_observation(inputs), x_t, t)
        prefix, pad, att = policy.embed_prefix(inputs)
        suffix = policy.embed_suffix(x_t, t)
        ones = torch.ones(suffix.shape[:2], dtype=torch.bool)
        pad, att = torch.cat([pad, ones], 1), torch.cat([att, ones], 1)
        (out,) = policy.layers_forward([prefix, suffix], make_att_2d_masks(pad, att), pad.cumsum(1) - 1, None, False)
        full = policy.action_out_proj(out.float())
    torch.testing.assert_close(cached, full, rtol=0.02, atol=0.02)  # bf16 layers, other matmul shapes


def test_processor_text_and_actions(tmp_path):
    file = tiny_tokenizer(tmp_path)
    config = tiny_config(file)
    processor = SmolVLAProcessor(config, tokenizer_file=file)
    samples = make_samples(2, config.chunk_size, config.cameras)
    samples[0]["task"], samples[1]["task"] = "ab", "a long task that is truncated"
    out = processor(samples, mode="train")
    assert out["lang_tokens"].shape == (2, 12) and out["lang_masks"].sum(1).tolist() == [3, 12]  # "ab\n"; cut at 12
    assert out["lang_tokens"][0, 3:].tolist() == [2] * 9
    assert out["images"].dtype == torch.float32 and out["images"].shape == (2, 2, 3, 16, 16)
    x = torch.randn(1, 4, 7)
    want = x * torch.tensor(config.action_std) + torch.tensor(config.action_mean)
    assert torch.equal(processor.postprocess_actions(x, []), want)


def test_rename_covers_the_release_layout():
    assert rename("model.vlm_with_expert.vlm.lm_head.weight") is None
    assert (
        rename("model.vlm_with_expert.vlm.model.text_model.layers.3.mlp.up_proj.weight")
        == "vlm.text_model.layers.3.mlp.up_proj.weight"
    )
    assert rename("model.vlm_with_expert.lm_expert.layers.1.self_attn.k_proj.weight") == (
        "expert.layers.1.self_attn.k_proj.weight"
    )
    assert rename("model.action_time_mlp_in.bias") == "action_time_mlp_in.bias"
