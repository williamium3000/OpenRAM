"""VLA-JEPA on a tiny config (CPU / SDPA): the common policy contract, the prompt's token layout, the converter's
name mapping and the losses' wiring (the bit-exact checks against the reference run on the JEPA server:
`scripts/parity/vla_jepa_modules.py`, then the E / T parity scripts)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from tokenizers import AddedToken, Tokenizer

from openram.models.backbone.qwen3_vl import Qwen3VLConfig, Qwen3VLTextConfig, Qwen3VLTokenIds, Qwen3VLVisionConfig
from openram.models.backbone.vjepa2 import VJEPA2Config
from openram.models.starvla.configuration_starvla import GR00THeadConfig
from openram.models.vla_jepa import VLAJEPAConfig, VLAJEPAPolicy, VLAJEPAProcessor, WorldModelConfig
from openram.models.vla_jepa.convert_vla_jepa_checkpoint import rename
from tests.models.starvla.test_modeling_starvla import make_samples
from tests.models.vla0.tiny import tiny_tokenizer
from tests.test_modeling_common import PolicyTesterMixin

pytest.importorskip("cv2")

NUM_ACTION_TOKENS = 4


def vla_jepa_tokenizer(path) -> Path:
    """The tiny Qwen tokenizer with the reference's added action / embodied tokens."""
    file = tiny_tokenizer(path)
    tok = Tokenizer.from_file(str(file))
    tokens = [f"<|action_{i}|>" for i in range(NUM_ACTION_TOKENS)] + ["<|embodied_action|>"]
    tok.add_special_tokens([AddedToken(t, special=True, normalized=False) for t in tokens])
    tok.save(str(file))
    return file


def tiny_config(tokenizer_file) -> VLAJEPAConfig:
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
    encoder = VJEPA2Config(hidden_size=28, num_layers=2, num_heads=2, patch_size=4, tubelet_size=2, crop_size=8)
    wm = WorldModelConfig(embed_dim=2 * 28, hidden_size=28, num_layers=2, num_heads=2, action_embed_dim=32,
                          action_tokens=2, steps=2, grid_size=2)  # fmt: skip
    head = GR00THeadConfig(input_embedding_dim=16, attention_head_dim=8, num_heads=2, num_layers=3, hidden_size=24,
                           dropout=0.0, max_seq_len=8, num_future_tokens=3, num_inference_steps=8,
                           repeated_diffusion_steps=2)  # fmt: skip
    return VLAJEPAConfig(
        backbone=backbone, encoder=encoder, wm=wm, head=head, chunk=2, image_size=8, video_size=8, num_frames=4,
        action_token_start=tid("<|action_0|>"), num_action_tokens=NUM_ACTION_TOKENS,
        embodied_token_id=tid("<|embodied_action|>"), embodied_tokens=3,
        cot_prompt="Task {instruction}: frames {actions} actions {e_actions}.",
    )  # fmt: skip


def jepa_samples(config: VLAJEPAConfig, n: int) -> list[dict]:
    """StarVLA's canonical LIBERO samples plus the future frames (the last one padded on every other sample)."""
    g = torch.Generator().manual_seed(1)
    samples = make_samples(config, n)  # type: ignore[arg-type]  # reads only chunk / action bounds, which we share
    t_fut = config.num_frames - 1
    for i, sample in enumerate(samples):
        frames = torch.randint(0, 256, (t_fut, 16, 16, 3), generator=g, dtype=torch.uint8)
        pad = torch.arange(t_fut) >= t_fut - (i % 2)
        frames = torch.where(pad[:, None, None, None], frames[~pad][-1], frames)
        sample["future.images.image"] = frames
        sample["future.images.wrist_image"] = frames.flip(1).contiguous()
        sample["future.is_pad"] = pad
    return samples


class TestVLAJEPAPolicy(PolicyTesterMixin):
    policy_class = VLAJEPAPolicy
    processor_class = VLAJEPAProcessor
    is_deterministic = False  # flow matching: noise from the generator
    roundtrip_atol = 5e-4  # targets rounded to float16 times the half range
    overfit_steps = 3000  # flow matching plus the 0.1-weighted wm loss: noisy, slow to overfit
    # the reference reads hidden_states[-1], before Qwen3's final norm; the frozen encoder trains nowhere here
    params_allowed_without_grad = ("backbone.language_model.norm", "encoder.", "wm.state_encoder",
                                   "wm.extrinsics_encoder")  # fmt: skip

    @pytest.fixture(autouse=True)
    def _tokenizer(self, tmp_path):
        self.tokenizer_file = vla_jepa_tokenizer(tmp_path)

    def get_config(self):
        return tiny_config(self.tokenizer_file)

    def get_processor(self, config):
        assert isinstance(config, VLAJEPAConfig)
        return VLAJEPAProcessor(config, tokenizer_file=self.tokenizer_file)

    def get_samples(self, config, n):
        assert isinstance(config, VLAJEPAConfig)
        return jepa_samples(config, n)

    def expected_action_shape(self, config, batch_size):
        assert isinstance(config, VLAJEPAConfig)
        return (batch_size, config.chunk, config.action_dim)

    def model_space_actions(self, model_inputs):
        return model_inputs["actions"]

    def test_processor_train_infer_consistency(self):
        """Replaces the common P2 check: the reference resizes training images with PIL bicubic (its loader) and eval
        images with cv2 INTER_AREA (its LIBERO client); everything else must agree."""
        _, processor, samples = self._build()
        train, infer = processor(samples, mode="train"), processor(self._strip_targets(samples), mode="infer")
        assert set(infer) <= set(train)
        for key in ("input_ids", "attention_mask", "image_grid_thw"):
            assert torch.equal(train[key], infer[key]), key
        assert train["pixel_values"].shape == infer["pixel_values"].shape
        # state differs by design: the loader rounds through float16, the eval client sends the raw floats

    def test_infer_state_rebuilt_in_float64(self):
        """The eval client builds the state in float64 from the raw simulator state; the env worker's
        `observation.state` went through float32. The processor must prefer `meta.robot_states` (float64)."""
        from openram.models.vla_jepa.processing_vla_jepa import quat2axisangle

        _, processor, samples = self._build()
        samples = self._strip_targets(samples)
        rng = np.random.default_rng(3)
        for x in samples:
            quat = rng.standard_normal(4)
            quat /= np.linalg.norm(quat)
            x["meta.robot_states"] = np.concatenate((rng.standard_normal(2), rng.standard_normal(3), quat))[None]
        out = processor(samples, mode="infer")
        assert out["state"].dtype == torch.float64
        rs = samples[0]["meta.robot_states"][-1]
        expected = np.concatenate((rs[2:5], quat2axisangle(rs[5:9].copy()), rs[0:2]))
        assert np.array_equal(out["state"][0, 0].numpy(), expected)

    def test_prompt_token_layout(self):
        """{actions} = the first `wm.steps - 1` action tokens x `wm.action_tokens`, {e_actions} = `embodied_tokens`
        embodied tokens, in the reference's replace order."""
        config = self.get_config()
        processor = self.get_processor(config)
        prompt = processor.prompt("x")
        assert prompt == ("Task x: frames " + "<|action_0|>" * 2 + " actions " + "<|embodied_action|>" * 3 + ".")
        ids = torch.tensor(processor.vlm.tokenizer.encode(prompt, add_special_tokens=False).ids)
        assert ((ids >= config.action_token_start) & (ids < config.action_token_start + 4)).sum() == 2
        assert (ids == config.embodied_token_id).sum() == 3

    def test_losses_are_wired(self):
        """total = flow + 0.1 x wm; the videos feed only the world-model loss."""
        policy, processor, samples = self._build()
        policy.eval()
        inputs = processor(samples, mode="train")
        torch.manual_seed(0)
        out = policy(**inputs)
        torch.testing.assert_close(out.loss, out.loss_dict["flow"] + 0.1 * out.loss_dict["wm"], rtol=0, atol=1e-6)
        mutated = dict(inputs)
        mutated["videos"] = inputs["videos"] + 1.0
        torch.manual_seed(0)
        out2 = policy(**mutated)
        assert torch.equal(out2.loss_dict["flow"], out.loss_dict["flow"])
        assert not torch.equal(out2.loss_dict["wm"], out.loss_dict["wm"])

    def test_converter_rename_covers_the_policy(self):
        """Every reference name maps onto our state dict, 1:1 (the dropped lm_head / HF-predictor keys aside)."""
        policy = VLAJEPAPolicy(self.get_config())
        ours = set(policy.state_dict())

        def reference_name(key: str) -> str:
            if key.startswith("backbone."):
                return "qwen_vl_interface.model.model." + key.removeprefix("backbone.")
            if key.startswith("encoder."):
                key = key.replace("encoder.layers.", "encoder.layer.", 1)
                key = key.replace(".proj.", ".patch_embeddings.proj.", 1) if ".embeddings." in key else key
                return "vj_encoder." + key
            if key.startswith("head."):
                return "action_model." + key.removeprefix("head.")
            return "vj_predictor." + key.removeprefix("wm.")

        mapped = {rename(reference_name(k)) for k in ours}
        assert mapped == ours
        assert rename("qwen_vl_interface.model.lm_head.weight") is None
        assert rename("vj_encoder.predictor.anything") is None
