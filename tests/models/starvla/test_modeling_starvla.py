"""StarVLA (QwenOFT on Qwen3-VL) on a tiny config (CPU / SDPA): the common policy contract and the reference semantics
the port relies on (the bit-exact checks against the reference run on the server: scripts/parity/starvla*.py)."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer

from openram.models.backbone.qwen3_vl import Qwen3VLConfig, Qwen3VLTextConfig, Qwen3VLTokenIds, Qwen3VLVisionConfig
from openram.models.starvla import StarVLAConfig, StarVLAPolicy, StarVLAProcessor
from openram.models.starvla.convert_starvla_checkpoint import rename
from tests.models.vla0.tiny import TASKS, tiny_tokenizer
from tests.test_modeling_common import PolicyTesterMixin

pytest.importorskip("cv2")


def tiny_config(tokenizer_file) -> StarVLAConfig:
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
    return StarVLAConfig(backbone=backbone, chunk=2, image_size=8, cot_prompt="Task {instruction}.")


def make_samples(config: StarVLAConfig, n: int, seed: int = 0) -> list[dict]:
    """Canonical LIBERO samples (gripper 1 = open / 0 = closed, as the IPEC data); every other one has its last step
    padded."""
    g = torch.Generator().manual_seed(seed)
    lo, hi = torch.tensor(config.action_min), torch.tensor(config.action_max)
    out = []
    for i in range(n):
        action = lo + (hi - lo) * torch.rand(config.chunk, config.action_dim, generator=g)
        action[:, -1] = (action[:, -1] > 0.5).float()
        pad = torch.arange(config.chunk) >= config.chunk - (i % 2)
        action[pad] = action[~pad][-1]
        frame = lambda: torch.randint(0, 256, (1, 16, 16, 3), generator=g, dtype=torch.uint8)  # noqa: E731
        out.append({
            "observation.images.image": frame(), "observation.images.wrist_image": frame(),
            "observation.state": torch.randn(1, 8, generator=g), "observation.state_dim_mask": torch.ones(8, dtype=torch.bool),
            "observation.is_pad": torch.zeros(1, dtype=torch.bool), "action": action, "action.is_pad": pad,
            "action.dim_mask": torch.ones(config.action_dim, dtype=torch.bool), "has_action": True,
            "task": TASKS[i % len(TASKS)], "embodiment": "libero",
        })  # fmt: skip
    return out


class TestStarVLAPolicy(PolicyTesterMixin):
    policy_class = StarVLAPolicy
    processor_class = StarVLAProcessor
    is_deterministic = True  # one regression forward
    roundtrip_atol = 5e-4  # targets rounded to float16 (half an ulp below 1: 2**-12) times the half range (<= 0.9375)
    # the head reads hidden_states[-1], before the final norm (as the reference): the norm is loaded but unused
    params_allowed_without_grad = ("backbone.language_model.norm",)

    @pytest.fixture(autouse=True)
    def _tokenizer(self, tmp_path):
        self.tokenizer_file = tiny_tokenizer(tmp_path)

    def get_config(self):
        return tiny_config(self.tokenizer_file)

    def get_processor(self, config):
        assert isinstance(config, StarVLAConfig)
        return StarVLAProcessor(config, tokenizer_file=self.tokenizer_file)

    def get_samples(self, config, n):
        assert isinstance(config, StarVLAConfig)
        return make_samples(config, n)

    def expected_action_shape(self, config, batch_size):
        assert isinstance(config, StarVLAConfig)
        return (batch_size, config.chunk, config.action_dim)

    def model_space_actions(self, model_inputs):
        return model_inputs["actions"]

    def test_processor_train_infer_consistency(self):
        """Replaces the common P2 check: the reference resizes training images with PIL bicubic (its dataloader) and
        eval images with cv2 INTER_AREA (its LIBERO client); everything else must agree."""
        _, processor, samples = self._build()
        train, infer = processor(samples, mode="train"), processor(self._strip_targets(samples), mode="infer")
        assert set(infer) <= set(train)
        for key in ("input_ids", "attention_mask", "image_grid_thw", "action_token_id"):
            assert torch.equal(train[key], infer[key]), key
        assert train["pixel_values"].shape == infer["pixel_values"].shape


def test_prompt_and_queries(tmp_path):
    """QwenOFT's prompt; the head reads the last `chunk` positions of the action token's first id, in order."""
    file = tiny_tokenizer(tmp_path)
    config = tiny_config(file)
    assert config.prompt("open it") == "Task open it Please predict the next 2 robot actions: <action>🔍🔍<action>.."
    processor = StarVLAProcessor(config, tokenizer_file=file)
    inputs = processor(make_samples(config, 2), mode="infer")
    ids, mask = inputs["input_ids"], inputs["input_ids"] == inputs["action_token_id"][:, None]
    assert (mask.sum(1) >= config.chunk).all()
    torch.manual_seed(0)
    policy = StarVLAPolicy(config).eval()
    with torch.no_grad():
        hidden = policy.backbone(ids, inputs["attention_mask"], inputs["pixel_values"], inputs["image_grid_thw"])[-1]
        queries = policy.action_queries(inputs)
    for b in range(len(ids)):
        pos = mask[b].nonzero().flatten()[-config.chunk :]
        assert torch.equal(queries[b], hidden[b, pos])


def test_postprocess_is_the_reference_client(tmp_path):
    """The client's numpy steps on hand-computed values: clip, gripper threshold at 0.5, float64 un-normalization
    where masked, float32."""
    file = tiny_tokenizer(tmp_path)
    config = dataclasses.replace(tiny_config(file), action_min=(-2.0,) * 6 + (0.0,), action_max=(2.0,) * 6 + (1.0,))
    processor = StarVLAProcessor(config, tokenizer_file=file)
    x = torch.tensor([[[-1.5, -0.25, 0.0, 0.5, 0.75, 1.5, 0.49], [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.5]]])
    want = torch.tensor([[[-2.0, -0.5, 0.0, 1.0, 1.5, 2.0, 0.0],
                          [np.float32(0.1) * 2, np.float32(0.2) * 2, np.float32(0.3) * 2, np.float32(0.4) * 2, 1.0,
                           np.float32(0.6) * 2, 1.0]]], dtype=torch.float32)  # fmt: skip
    torch.testing.assert_close(processor.postprocess_actions(x, []), want, rtol=0, atol=2e-7)


def test_training_targets_are_float16_rounded(tmp_path):
    file = tiny_tokenizer(tmp_path)
    config = tiny_config(file)
    processor = StarVLAProcessor(config, tokenizer_file=file)
    samples = make_samples(config, 2)
    actions = processor(samples, mode="train")["actions"]
    assert actions.dtype == torch.float32 and torch.equal(actions, actions.half().float())


def test_rename_covers_the_release_layout():
    assert rename("qwen_vl_interface.model.lm_head.weight") is None
    assert (
        rename("qwen_vl_interface.model.model.visual.blocks.0.attn.qkv.weight")
        == "backbone.visual.blocks.0.attn.qkv.weight"
    )
    assert rename("action_model.model.mlp_resnet_blocks.1.ffn.1.bias") == "head.blocks.1.fc.bias"
    assert rename("action_model.model.layer_norm2.weight") == "head.norm_out.weight"
    with pytest.raises(ValueError):
        rename("action_model.model.extra.weight")


def test_config_replace_validates():
    with pytest.raises(ValueError):
        dataclasses.replace(StarVLAConfig(), action_mask=(True,))


def test_trains_with_the_trainer(tmp_path):
    """Training batches go through `openram.trainer.train` (one gloo rank) with StarVLA's optimizer settings."""
    import json

    import torch.distributed as dist

    from openram.trainer import TrainingArguments, train

    file = tiny_tokenizer(tmp_path)
    config = tiny_config(file)
    torch.manual_seed(0)
    policy, processor = StarVLAPolicy(config), StarVLAProcessor(config, tokenizer_file=file)
    args = TrainingArguments(output_dir=str(tmp_path / "run"), batch_size=2, num_epochs=1, lr=1e-3,
                             lr_groups={"backbone": 1e-4, "head": 1e-2}, param_dtype="float32",
                             deepspeed_clipping=True, cast_forward_inputs=False, log_every=1)  # fmt: skip
    dist.init_process_group("gloo", init_method=f"file://{tmp_path / 'store'}", rank=0, world_size=1)
    try:
        train(args, policy, processor, make_samples(config, 4))
    finally:
        dist.destroy_process_group()
    assert json.loads((tmp_path / "run" / "status.json").read_text())["state"] == "done"


def test_training_targets_are_normalized_in_float64(tmp_path):
    """The reference's min_max runs in float64 (its float32 min / max upcast) and numpy casts straight to float16: with
    the float32 range +-0.9375, 0.9143828749656677 -> 0.97509765625 (float32 arithmetic: 0.9755859375)."""
    file = tiny_tokenizer(tmp_path)
    config = dataclasses.replace(
        tiny_config(file), action_min=(-0.9375,) * 6 + (0.0,), action_max=(0.9375,) * 6 + (1.0,)
    )
    samples = make_samples(config, 1)
    samples[0]["action"][:, 0] = 0.9143828749656677
    actions = StarVLAProcessor(config, tokenizer_file=file)(samples, mode="train")["actions"]
    assert actions[0, :, 0].tolist() == [0.97509765625] * config.chunk
