"""GR00T N1.7 on a tiny config (CPU / SDPA): the common policy contract and the reference semantics the port relies on
(the bit-exact checks against Isaac-GR00T run on the server: scripts/parity/gr00t_*.py)."""

from __future__ import annotations

import dataclasses
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer

from openram.models.backbone.qwen3_vl import Qwen3VLConfig, Qwen3VLTextConfig, Qwen3VLTokenIds, Qwen3VLVisionConfig
from openram.models.gr00t import Gr00tConfig, Gr00tPolicy, Gr00tProcessor
from openram.models.gr00t.configuration_gr00t import Gr00tHeadConfig
from openram.models.gr00t.convert_gr00t_checkpoint import ipec_statistics, rename
from openram.models.gr00t.modeling_gr00t import Attention
from openram.models.gr00t.processing_gr00t import center_crop, smallest_max_size
from tests.models.vla0.tiny import TASKS, tiny_tokenizer
from tests.test_modeling_common import PolicyTesterMixin

pytest.importorskip("cv2")


def tiny_config(tokenizer_file) -> Gr00tConfig:
    tok = Tokenizer.from_file(str(tokenizer_file))

    def tid(s: str) -> int:
        i = tok.token_to_id(s)
        assert i is not None
        return i

    backbone = Qwen3VLConfig(
        text=Qwen3VLTextConfig(vocab_size=tok.get_vocab_size(), hidden_size=32, intermediate_size=64, num_layers=2,
                               num_heads=4, num_kv_heads=2, head_dim=8, mrope_section=(2, 1, 1)),
        vision=Qwen3VLVisionConfig(depth=2, hidden_size=16, intermediate_size=32, num_heads=2, patch_size=2,
                                   num_position_embeddings=16, out_hidden_size=32, deepstack_layers=(0,)),
        token_ids=Qwen3VLTokenIds(endoftext=tid("<|endoftext|>"), vision_start=tid("<|vision_start|>"),
                                  image_pad=tid("<|image_pad|>")),
        attn_implementation="sdpa", min_pixels=8 * 8, max_pixels=16 * 16,
    )  # fmt: skip
    head = Gr00tHeadConfig(input_embedding_dim=32, hidden_size=32, num_heads=4, attention_head_dim=8, num_layers=4,
                           vl_num_layers=1, vl_num_heads=2, vl_attention_head_dim=16, max_seq_len=8, max_state_dim=10,
                           max_action_dim=9, action_horizon=5, max_num_embodiments=3, dropout=0.0,
                           state_dropout_prob=0.0, num_inference_steps=8)  # fmt: skip
    return Gr00tConfig(backbone=backbone, head=head, embodiment_id=2, chunk=3, image_size=8, state_min=(-1.0,) * 8,
                       state_max=(1.0,) * 8, action_min=(-1.0,) * 6 + (0.0,), action_max=(1.0,) * 7,
                       state_dropout_prob=0.0, crop_fraction=1.0, color_jitter=(0.0, 0.0, 0.0, 0.0))  # fmt: skip


def make_samples(config: Gr00tConfig, n: int, seed: int = 0) -> list[dict]:
    """Canonical LIBERO samples (gripper 1 = open / 0 = closed); every other one has its last step padded."""
    g = torch.Generator().manual_seed(seed)
    lo, hi = torch.tensor(config.action_min), torch.tensor(config.action_max)
    out = []
    for i in range(n):
        action = lo + (hi - lo) * torch.rand(config.chunk, config.action_dim, generator=g)
        action[:, -1] = (action[:, -1] > 0.5).float()
        pad = torch.arange(config.chunk) >= config.chunk - (i % 2)
        action[pad] = action[~pad][-1]
        frame = lambda: torch.randint(0, 256, (1, 12, 12, 3), generator=g, dtype=torch.uint8)  # noqa: E731
        out.append({
            "observation.images.image": frame(), "observation.images.wrist_image": frame(),
            "observation.state": torch.rand(1, 8, generator=g) * 2 - 1,
            "observation.state_dim_mask": torch.ones(8, dtype=torch.bool),
            "observation.is_pad": torch.zeros(1, dtype=torch.bool), "action": action, "action.is_pad": pad,
            "action.dim_mask": torch.ones(config.action_dim, dtype=torch.bool), "has_action": True,
            "task": TASKS[i % len(TASKS)].capitalize() + ".", "embodiment": "libero",
        })  # fmt: skip
    return out


class TestGr00tPolicy(PolicyTesterMixin):
    policy_class = Gr00tPolicy
    processor_class = Gr00tProcessor
    overfit_steps = 1500  # the flow-matching loss is noisy (random times and noise)
    overfit_lr = 1e-3
    overfit_min_action_err_drop = 0.3  # 4 tiny samples, 8 Euler steps: the error drops ~40 % in 1500 steps

    @pytest.fixture(autouse=True)
    def _tokenizer(self, tmp_path):
        self.tokenizer_file = tiny_tokenizer(tmp_path)
        random.seed(0)
        np.random.seed(0)

    def get_config(self):
        return tiny_config(self.tokenizer_file)

    def get_processor(self, config):
        assert isinstance(config, Gr00tConfig)
        return Gr00tProcessor(config, tokenizer_file=self.tokenizer_file)

    def get_samples(self, config, n):
        assert isinstance(config, Gr00tConfig)
        return make_samples(config, n)

    def expected_action_shape(self, config, batch_size):
        assert isinstance(config, Gr00tConfig)
        return (batch_size, config.head.action_horizon, config.head.max_action_dim)

    def model_space_actions(self, model_inputs):
        return model_inputs["action"][:, : self.get_config().chunk, : self.get_config().action_dim]

    def _loss(self, policy, processor, samples, seed: int = 0):
        """Also seeds the augmentation's global RNGs (Python's, NumPy's), as the reference's draws them."""
        random.seed(seed)
        np.random.seed(seed)
        return super()._loss(policy, processor, samples, seed)

    def test_processor_train_infer_consistency(self):
        """The common P2 check (the tiny config turns the augmentation off), plus: with it on, only the pixels differ."""
        super().test_processor_train_infer_consistency()
        _, _, samples = self._build()
        config = dataclasses.replace(self.get_config(), crop_fraction=0.9, color_jitter=(0.3, 0.4, 0.5, 0.08))
        processor = Gr00tProcessor(config, tokenizer_file=self.tokenizer_file)
        train, infer = processor(samples, mode="train"), processor(self._strip_targets(samples), mode="infer")
        assert set(infer) <= set(train)
        for key in ("input_ids", "attention_mask", "image_grid_thw", "state", "embodiment_id"):
            assert torch.equal(train[key], infer[key]), key
        assert train["pixel_values"].shape == infer["pixel_values"].shape
        assert not torch.equal(train["pixel_values"], infer["pixel_values"])


def test_processor_prompt_and_state(tmp_path):
    """One user turn without a generation prompt, the task formalized; the state normalized, clipped and padded."""
    config = tiny_config(tiny_tokenizer(tmp_path))
    processor = Gr00tProcessor(config, tokenizer_file=tmp_path / "tokenizer.json")
    s = make_samples(config, 1)[0]
    s["task"] = "Put the bowl, on the plate!"
    s["observation.state"] = torch.tensor([[0.5, -2.0, 0, 0, 0, 0, 0, 1.0]])
    out = processor([s], mode="infer")
    text = processor.vlm.tokenizer.decode(out["input_ids"][0].tolist(), skip_special_tokens=False)
    assert text.startswith("<|im_start|>user\n<|vision_start|><|image_pad|>")
    assert text.endswith("<|vision_end|>put the bowl on the plate<|im_end|>\n")
    assert out["state"].shape == (1, 1, 10)
    torch.testing.assert_close(out["state"][0, 0, :8], torch.tensor([0.5, -1.0, 0, 0, 0, 0, 0, 1.0]))
    assert (out["state"][0, 0, 8:] == 0).all() and out["embodiment_id"].tolist() == [2]


def test_eval_image_transform():
    """256 -> 256 (no resize), centre 243 crop at 6, back to 256; a 128 image is first upscaled to 256."""
    img = np.random.default_rng(0).integers(0, 256, (256, 256, 3), dtype=np.uint8)
    assert smallest_max_size(img, 256) is img
    crop = center_crop(img, 0.95)
    assert crop.shape == (243, 243, 3) and np.array_equal(crop, img[6:249, 6:249])
    assert smallest_max_size(img[:128, :64], 256).shape == (512, 256, 3)


def test_postprocess_actions(tmp_path):
    """The first `chunk` steps and `action_dim` values, clipped, mapped from [-1, 1] to [min, max]."""
    config = tiny_config(tiny_tokenizer(tmp_path))
    processor = Gr00tProcessor(config, tokenizer_file=tmp_path / "tokenizer.json")
    a = torch.zeros(1, 5, 9)
    a[0, :, 6] = 2.0
    out = processor.postprocess_actions(a, [])
    assert out.shape == (1, 3, 7)
    assert (out[0, :, :6] == 0).all() and (out[0, :, 6] == 1).all()


def test_attention_mask_per_head():
    """A [B, S] mask is repeated per head (diffusers' prepare_attention_mask): keys outside it are ignored."""
    torch.manual_seed(0)
    attn = Attention(8, 2, 4, 0.0, 6).eval()
    x, ctx = torch.randn(2, 3, 8), torch.randn(2, 5, 6)
    mask = torch.tensor([[True, True, False, False, True], [False, True, True, True, True]])
    out = attn(x, ctx, mask)
    for b in range(2):
        torch.testing.assert_close(out[b : b + 1], attn(x[b : b + 1], ctx[b : b + 1, mask[b]]))


def test_rename():
    assert rename("backbone.model.lm_head.weight") is None
    assert rename("backbone.model.model.visual.blocks.0.attn.qkv.weight") == "backbone.visual.blocks.0.attn.qkv.weight"
    assert rename("backbone.model.model.language_model.norm.weight") == "backbone.language_model.norm.weight"
    assert rename("action_head.vl_self_attention.transformer_blocks.3.norm1.weight") == (
        "head.vl_self_attention.transformer_blocks.3.norm1.weight"
    )
    assert rename("action_head.model.transformer_blocks.0.attn1.to_out.0.weight") == (
        "head.model.transformer_blocks.0.attn1.to_out.0.weight"
    )


def test_ipec_statistics_are_numpy_quantiles_sliced_per_key():
    state, action = torch.randn(101, 8), torch.randn(101, 7)
    stats = ipec_statistics(SimpleNamespace(columns={"observation.state": state, "action": action}))  # type: ignore[arg-type]
    q99 = np.quantile(state.numpy(), 0.99, axis=0).tolist()
    assert stats["state"]["gripper"]["q99"] == q99[6:8] and stats["state"]["x"]["q99"] == q99[:1]
    assert stats["action"]["gripper"]["q01"] == np.quantile(action.numpy(), 0.01, axis=0).tolist()[6:7]
