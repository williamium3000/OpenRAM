"""StarVLA (QwenOFT on Qwen3-VL) on a tiny config (CPU / SDPA): the common policy contract and the reference semantics
the port relies on (the bit-exact checks against the reference run on the server: scripts/parity/starvla*.py)."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer

from openram.models.backbone.cosmos_predict2.dit import CosmosPredict2DiTConfig
from openram.models.backbone.cosmos_predict2.text_encoder import CosmosTextEncoderConfig
from openram.models.backbone.qwen2_5_vl import (
    Qwen2_5VLConfig,
    Qwen2_5VLTextConfig,
    Qwen2_5VLTokenIds,
    Qwen2_5VLVisionConfig,
)
from openram.models.backbone.qwen3_vl import Qwen3VLConfig, Qwen3VLTextConfig, Qwen3VLTokenIds, Qwen3VLVisionConfig
from openram.models.backbone.wan.dit import WanDiTConfig
from openram.models.backbone.wan.text_encoder import WanTextEncoderConfig
from openram.models.starvla import StarVLAConfig, StarVLAPolicy, StarVLAProcessor
from openram.models.starvla.configuration_starvla import (
    CosmosWMConfig,
    FASTHeadConfig,
    GR00THeadConfig,
    LayerwiseFMHeadConfig,
    WanWMConfig,
)
from openram.models.starvla.convert_starvla_checkpoint import rename
from openram.models.starvla.modeling_starvla import GR00THead, LayerwiseFMHead, TransformerBlock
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


def tiny_config_qwen2_5(tokenizer_file) -> StarVLAConfig:
    q3 = tiny_config(tokenizer_file)
    assert isinstance(q3.backbone, Qwen3VLConfig)
    t = q3.backbone.token_ids
    backbone = Qwen2_5VLConfig(
        text=Qwen2_5VLTextConfig(vocab_size=q3.backbone.text.vocab_size, hidden_size=32, intermediate_size=64,
                                 num_layers=2, num_heads=4, num_kv_heads=2, mrope_section=(2, 1, 1)),
        vision=Qwen2_5VLVisionConfig(depth=2, hidden_size=16, intermediate_size=32, num_heads=2, patch_size=2,
                                     window_size=8, fullatt_blocks=(1,), out_hidden_size=32),
        token_ids=Qwen2_5VLTokenIds(endoftext=t.endoftext, vision_start=t.vision_start, image_pad=t.image_pad),
        attn_implementation="sdpa", min_pixels=8 * 8, max_pixels=16 * 16,
    )  # fmt: skip
    return dataclasses.replace(q3, backbone=backbone)


def fast_files(path) -> tuple:
    """A tiny FAST tokenizer (byte-level BPE over the chunks' shifted DCT characters, as physical-intelligence/fast
    trains it) and a tiny Qwen tokenizer with its `<robot_action_i>` added; also the FAST vocabulary size."""
    from scipy.fft import dct
    from tokenizers import AddedToken, ByteLevelBPETokenizer
    from tokenizers.trainers import BpeTrainer

    rng = np.random.default_rng(0)
    coeff = np.around(np.asarray(dct(rng.uniform(-1, 1, (64, 2, 7)), axis=1, norm="ortho")) * 10).astype(int) + 30
    bpe = ByteLevelBPETokenizer()
    trainer = BpeTrainer(vocab_size=300, min_frequency=2, special_tokens=[], initial_alphabet=[chr(i) for i in range(64)],
                         max_token_length=10000)  # fmt: skip
    bpe._tokenizer.train_from_iterator(("".join(map(chr, np.maximum(c.flatten(), 0))) for c in coeff), trainer=trainer)
    fast = path / "fast_tokenizer.json"
    bpe.save(str(fast))
    vocab = bpe.get_vocab_size()
    qwen = tiny_tokenizer(path)
    tok = Tokenizer.from_file(str(qwen))
    tok.add_tokens([AddedToken(f"<robot_action_{i}>", special=False, normalized=False) for i in range(vocab)])
    tok.save(str(qwen))
    return qwen, fast, vocab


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


class TestStarVLAGR00TPolicy(TestStarVLAPolicy):
    """QwenGR00T (flow-matching DiT head) on Qwen2.5-VL: stochastic (noise from the generator), no action tokens."""

    is_deterministic = False
    params_allowed_without_grad = ()
    overfit_steps = 1500  # the flow-matching loss is noisy (random times and noise)

    def get_config(self):
        gr00t = GR00THeadConfig(input_embedding_dim=16, attention_head_dim=8, num_heads=2, num_layers=3, hidden_size=24,
                                dropout=0.0, max_seq_len=8, num_future_tokens=3, num_inference_steps=8,
                                repeated_diffusion_steps=2)  # fmt: skip
        return dataclasses.replace(tiny_config_qwen2_5(self.tokenizer_file), head="gr00t", gr00t=gr00t)

    def test_prompt_has_no_action_tokens_and_blocks_alternate(self):
        config = self.get_config()
        assert config.prompt("x") == "Task x."
        head = StarVLAPolicy(config).head
        assert isinstance(head, GR00THead)
        kinds = [b.attn1.to_k.in_features for b in head.model.transformer_blocks if isinstance(b, TransformerBlock)]
        assert kinds == [32, 16, 32]  # cross (the VLM width), self, cross


class TestStarVLAPIPolicy(TestStarVLAPolicy):
    """QwenPI (layerwise flow matching: one DiT block per VLM layer) on Qwen3-VL (whose final norm is unused)."""

    is_deterministic = False
    overfit_steps = 1500  # the flow-matching loss is noisy (random times and noise)

    def get_config(self):
        pi = LayerwiseFMHeadConfig(attention_head_dim=8, decoder_hidden_size=24, dropout=0.0, max_seq_len=8,
                                   num_future_tokens=3, num_inference_steps=8)  # fmt: skip
        return dataclasses.replace(tiny_config(self.tokenizer_file), head="pi", pi=pi)

    def test_one_block_per_vlm_layer_reading_that_layer(self):
        config = self.get_config()
        policy = StarVLAPolicy(config).eval()
        head = policy.head
        assert isinstance(head, LayerwiseFMHead)
        assert len(head.model.transformer_blocks) == config.backbone.text.num_layers == 2
        processor = self.get_processor(config)
        inputs = processor(make_samples(config, 2), mode="infer")
        context = policy.context(inputs)
        hidden = policy.hidden_states(inputs)
        assert len(context) == 2 and all(torch.equal(a, b) for a, b in zip(context, hidden[1:], strict=True))


class TestStarVLAFASTPolicy(TestStarVLAPolicy):
    """QwenFast on Qwen2.5-VL: the VLM generates FAST tokens; model-space actions are the generated ids."""

    roundtrip_atol = 0.1  # FAST's quantization (DCT coefficients x 10, rounded) times the half range
    overfit_steps = 600

    @pytest.fixture(autouse=True)
    def _tokenizer(self, tmp_path):
        self.tokenizer_file, self.fast_file, self.fast_vocab = fast_files(tmp_path)

    def get_config(self):
        tok = Tokenizer.from_file(str(self.tokenizer_file))
        first, im_end = tok.token_to_id("<robot_action_0>"), tok.token_to_id("<|im_end|>")
        assert first is not None and im_end is not None
        c = tiny_config_qwen2_5(self.tokenizer_file)
        assert isinstance(c.backbone, Qwen2_5VLConfig)
        text = dataclasses.replace(c.backbone.text, vocab_size=tok.get_vocab_size())
        backbone = dataclasses.replace(c.backbone, text=text)
        t = backbone.token_ids
        fast = FASTHeadConfig(action_token_min=first, vocab_size=self.fast_vocab,
                              min_token=-30, max_length=160, pad_token_id=t.endoftext,
                              eos_token_ids=(im_end, t.endoftext))  # fmt: skip
        return dataclasses.replace(c, backbone=backbone, head="fast", fast=fast)

    def get_processor(self, config):
        assert isinstance(config, StarVLAConfig)
        return StarVLAProcessor(config, tokenizer_file=self.tokenizer_file, fast_tokenizer_file=self.fast_file)

    def model_space_actions(self, model_inputs):
        """The answer's action ids (the labels in the action-token range), as generated ids."""
        f, labels = self.get_config().fast, model_inputs["labels"]
        is_action = (labels >= f.action_token_min) & (labels < f.action_token_min + f.vocab_size)
        return torch.where(is_action, labels, f.pad_token_id)

    def test_predict_action_shape_and_determinism(self):
        policy, processor, samples = self._build()
        a = self._predict(policy, processor, samples, seed=0)
        b = self._predict(policy, processor, samples, seed=0)
        assert (
            a.actions.dtype == torch.int64 and a.actions.shape[0] == len(samples) and torch.equal(a.actions, b.actions)
        )
        out = processor.postprocess_actions(a.actions, samples)
        c = processor.config
        assert isinstance(c, StarVLAConfig)
        assert out.shape == (len(samples), c.chunk, c.action_dim) and out.dtype == torch.float32

    def test_labels_start_at_the_first_action_token(self):
        config = self.get_config()
        processor = self.get_processor(config)
        out = processor(make_samples(config, 2), mode="train")
        f = config.fast
        for ids, labels in zip(out["input_ids"], out["labels"], strict=True):
            first = int(((ids >= f.action_token_min) & (ids < f.action_token_min + f.vocab_size)).nonzero()[0])
            assert (labels[:first] == -100).all() and torch.equal(labels[first:], ids[first:])
            tail = Tokenizer.from_file(str(self.tokenizer_file)).decode(
                ids[first:].tolist(), skip_special_tokens=False
            )
            assert tail.endswith("<|im_end|>\n<|im_start|>assistant\n")  # the generation prompt follows the answer

    def test_processor_train_infer_consistency(self):
        """Training appends the answer turn: the inference prompt is the training prompt's prefix (left padding
        aside)."""
        _, processor, samples = self._build()
        train, infer = processor(samples, mode="train"), processor(self._strip_targets(samples), mode="infer")
        for i in range(len(samples)):
            a = train["input_ids"][i][train["attention_mask"][i].bool()]
            b = infer["input_ids"][i][infer["attention_mask"][i].bool()]
            assert torch.equal(a[: len(b) - 2], b[:-2])  # (the answer turn sits before the final generation prompt)


class TestStarVLAQwen2_5Policy(TestStarVLAPolicy):
    """QwenOFT on Qwen2.5-VL: its `hidden_states[-1]` is after the final norm, which therefore gets gradients."""

    params_allowed_without_grad = ()

    def get_config(self):
        return tiny_config_qwen2_5(self.tokenizer_file)


def t5_tokenizer(path):
    """A T5-like word-level tokenizer over the test tasks: `</s>` appended, `<pad>` = 0."""
    from tokenizers import models, pre_tokenizers, processors

    words = ["<pad>", "</s>", "<unk>", *sorted({w for t in TASKS for w in t.split()})]
    tok = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()  # type: ignore[assignment]
    tok.post_processor = processors.TemplateProcessing(single="$A </s>", special_tokens=[("</s>", 1)])  # type: ignore[assignment]
    file = path / "tokenizer.json"
    tok.save(str(file))
    return file


def tiny_wan_config(tokenizer_file) -> StarVLAConfig:
    vocab = Tokenizer.from_file(str(tokenizer_file)).get_vocab_size()
    wan = WanWMConfig(
        dit=WanDiTConfig(diffusers=True, hidden_dim=24, ffn_dim=32, freq_dim=16, text_dim=16, num_heads=2,
                         attn_head_dim=12, num_layers=2, rope_max_seq_len=16),
        text=WanTextEncoderConfig(vocab=vocab, dim=16, dim_attn=16, dim_ffn=32, num_heads=2, num_layers=2, num_buckets=8),
        vae_dim=4, vae_dec_dim=4, text_len=8, height=64, width=64,
    )  # fmt: skip
    return StarVLAConfig(backbone=wan, chunk=2, image_size=16)


class TestStarVLAWanPolicy(TestStarVLAPolicy):
    """WanOFT: the Wan2.2 world model (UMT5 and VAE frozen; the VAE posterior is sampled, from the generator) read
    through the mean over its tokens and a linear map to the action queries."""

    is_deterministic = False  # the VAE posterior sample
    params_allowed_without_grad = ("backbone.dit.head",)  # the DiT's output layer: only the block features are read
    overfit_steps = 600

    @pytest.fixture(autouse=True)
    def _tokenizer(self, tmp_path):
        self.tokenizer_file = t5_tokenizer(tmp_path)

    def get_config(self):
        return tiny_wan_config(self.tokenizer_file)

    def model_space_actions(self, model_inputs):
        return model_inputs["actions"]

    def test_processor_train_infer_consistency(self):
        """The views are resized with PIL bicubic in training, cv2 INTER_AREA at inference (the reference's); the
        text is the same."""
        _, processor, samples = self._build()
        train, infer = processor(samples, mode="train"), processor(self._strip_targets(samples), mode="infer")
        for key in ("text_ids", "text_mask"):
            assert torch.equal(train[key], infer[key]), key
        assert train["video"].shape == infer["video"].shape == (len(samples), 3, 2, 64, 64)

    def test_the_vae_keeps_the_first_frame_only(self):
        """LIBERO's two views as a 2-frame video: the VAE encodes 1 + 4k frames, the wrist view never matters."""
        config = self.get_config()
        torch.manual_seed(0)
        policy, processor = StarVLAPolicy(config).eval(), self.get_processor(config)
        inputs = processor(self._strip_targets(make_samples(config, 2)), mode="infer")
        other = inputs | {"video": torch.cat([inputs["video"][:, :, :1], -inputs["video"][:, :, 1:]], dim=2)}
        a, b = (policy.predict_action(x, generator=torch.Generator().manual_seed(0)).actions for x in (inputs, other))
        assert torch.equal(a, b)


class TestStarVLAWanGR00TPolicy(TestStarVLAWanPolicy):
    """WanGR00T: the Wan world model's tokens cross-attended by the gr00t flow head (no query projection)."""

    params_allowed_without_grad = ("backbone.dit.head",)
    overfit_steps = 3000
    overfit_min_action_err_drop = 0.6  # the VAE posterior is sampled at every step

    def get_config(self):
        gr00t = GR00THeadConfig(input_embedding_dim=16, attention_head_dim=8, num_heads=2, num_layers=3, hidden_size=24,
                                dropout=0.0, max_seq_len=8, num_future_tokens=3, num_inference_steps=8,
                                repeated_diffusion_steps=2)  # fmt: skip
        return dataclasses.replace(tiny_wan_config(self.tokenizer_file), head="gr00t", gr00t=gr00t)

    def test_head_reads_the_wan_tokens(self):
        config = self.get_config()
        policy = StarVLAPolicy(config).eval()
        assert isinstance(policy.head, GR00THead)
        assert not hasattr(policy, "query_proj")
        processor = self.get_processor(config)
        inputs = processor(self._strip_targets(make_samples(config, 2)), mode="infer")
        features = policy.context(inputs, torch.Generator().manual_seed(0))
        assert features.ndim == 3 and features.shape[0] == 2 and features.shape[2] == 24


class TestStarVLAWanPIPolicy(TestStarVLAWanPolicy):
    """WanPI: one layerwise-flow block per Wan DiT block, reading that block's output."""

    params_allowed_without_grad = ("backbone.dit.head",)
    overfit_steps = 1500
    overfit_min_action_err_drop = 0.6

    def get_config(self):
        pi = LayerwiseFMHeadConfig(attention_head_dim=8, decoder_hidden_size=24, dropout=0.0, max_seq_len=8,
                                   num_future_tokens=3, num_inference_steps=8)  # fmt: skip
        return dataclasses.replace(tiny_wan_config(self.tokenizer_file), head="pi", pi=pi)

    def test_one_block_per_dit_block(self):
        config = self.get_config()
        policy = StarVLAPolicy(config).eval()
        head = policy.head
        assert isinstance(head, LayerwiseFMHead)
        assert isinstance(config.backbone, WanWMConfig)
        assert len(head.model.transformer_blocks) == config.backbone.dit.num_layers == 2
        processor = self.get_processor(config)
        inputs = processor(self._strip_targets(make_samples(config, 2)), mode="infer")
        context = policy.context(inputs, torch.Generator().manual_seed(0))
        assert len(context) == 2 and all(h.ndim == 3 and h.shape[0] == 2 and h.shape[2] == 24 for h in context)


def tiny_cosmos_config(tokenizer_file) -> StarVLAConfig:
    vocab = Tokenizer.from_file(str(tokenizer_file)).get_vocab_size()
    cosmos = CosmosWMConfig(
        dit=CosmosPredict2DiTConfig(diffusers=True, gradient_checkpointing=False, model_channels=24, num_blocks=2,
                                    num_heads=2, crossattn_emb_channels=16, adaln_lora_dim=8),
        text=CosmosTextEncoderConfig(vocab=vocab, dim=16, dim_attn=16, dim_ffn=32, num_heads=2, num_layers=2,
                                     num_buckets=8),
        vae_dim=4, text_len=8, height=64, width=64,
    )  # fmt: skip
    gr00t = GR00THeadConfig(input_embedding_dim=16, attention_head_dim=8, num_heads=2, num_layers=3, hidden_size=24,
                            dropout=0.0, max_seq_len=8, num_future_tokens=3, num_inference_steps=8,
                            repeated_diffusion_steps=2)  # fmt: skip
    return StarVLAConfig(backbone=cosmos, head="gr00t", gr00t=gr00t, chunk=2, image_size=16)


class TestStarVLACosmosPolicy(TestStarVLAPolicy):
    """CosmoPredict2GR00T: the Cosmos-Predict2 world model (T5 and the Wan2.1 VAE frozen; the VAE posterior is
    sampled, from the generator), its tokens cross-attended by the gr00t flow head."""

    is_deterministic = False  # the VAE posterior sample and the flow head's noise
    # the DiT's final layer never runs (the features are the last block's output); the head's state encoder is unused
    params_allowed_without_grad = ("backbone.dit.final_layer",)
    overfit_steps = 1500
    # the features are stochastic at every step (the VAE posterior is sampled, the reference's semantics), so the
    # action error floors higher than with deterministic features
    overfit_min_action_err_drop = 0.6

    @pytest.fixture(autouse=True)
    def _tokenizer(self, tmp_path):
        self.tokenizer_file = t5_tokenizer(tmp_path)

    def get_config(self):
        return tiny_cosmos_config(self.tokenizer_file)

    def model_space_actions(self, model_inputs):
        return model_inputs["actions"]

    def test_processor_train_infer_consistency(self):
        _, processor, samples = self._build()
        train, infer = processor(samples, mode="train"), processor(self._strip_targets(samples), mode="infer")
        for key in ("text_ids", "text_mask"):
            assert torch.equal(train[key], infer[key]), key
        assert train["video"].shape == infer["video"].shape == (len(samples), 3, 2, 64, 64)

    def test_features_are_the_last_block_tokens(self):
        """One latent frame (two views: the agentview alone), 64/8 = 8x8 latents, patch 2: 16 tokens of width 24."""
        config = self.get_config()
        torch.manual_seed(0)
        policy, processor = StarVLAPolicy(config).eval(), self.get_processor(config)
        inputs = processor(self._strip_targets(make_samples(config, 2)), mode="infer")
        features = policy.context(inputs, torch.Generator().manual_seed(0))
        assert features.shape == (2, 1 * 4 * 4, 24)

    def test_the_vae_keeps_the_first_frame_only(self):
        config = self.get_config()
        torch.manual_seed(0)
        policy, processor = StarVLAPolicy(config).eval(), self.get_processor(config)
        inputs = processor(self._strip_targets(make_samples(config, 2)), mode="infer")
        other = inputs | {"video": torch.cat([inputs["video"][:, :, :1], -inputs["video"][:, :, 1:]], dim=2)}
        a, b = (policy.predict_action(x, generator=torch.Generator().manual_seed(0)).actions for x in (inputs, other))
        assert torch.equal(a, b)

    def test_cosmos_rename_covers_the_reference_names(self):
        cases = {
            "backbone.text_encoder.shared.weight": "backbone.text_encoder.token_embedding.weight",
            "backbone.text_encoder.encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight":
                "backbone.text_encoder.blocks.0.pos_embedding.embedding.weight",
            "backbone.text_encoder.encoder.block.3.layer.1.DenseReluDense.wi.weight":
                "backbone.text_encoder.blocks.3.ffn.fc1.weight",
            "backbone.transformer.patch_embed.proj.weight": "backbone.dit.x_embedder.proj.1.weight",
            "backbone.transformer.time_embed.t_embedder.linear_2.weight": "backbone.dit.t_embedder.1.linear_2.weight",
            "backbone.transformer.time_embed.norm.weight": "backbone.dit.t_embedding_norm.weight",
            "backbone.transformer.transformer_blocks.5.norm2.linear_1.weight":
                "backbone.dit.blocks.5.adaln_modulation_cross_attn.1.weight",
            "backbone.transformer.transformer_blocks.5.attn1.to_q.weight":
                "backbone.dit.blocks.5.self_attn.q_proj.weight",
            "backbone.transformer.transformer_blocks.5.attn2.norm_k.weight":
                "backbone.dit.blocks.5.cross_attn.k_norm.weight",
            "backbone.transformer.transformer_blocks.5.ff.net.0.proj.weight":
                "backbone.dit.blocks.5.mlp.layer1.weight",
            "backbone.transformer.norm_out.linear_2.weight": "backbone.dit.final_layer.adaln_modulation.2.weight",
            "backbone.transformer.proj_out.weight": "backbone.dit.final_layer.linear.weight",
            "backbone.vae.quant_conv.weight": "backbone.vae.conv1.weight",
            "backbone.vae.encoder.conv_in.weight": "backbone.vae.encoder.conv1.weight",
            "backbone.vae.encoder.down_blocks.4.norm1.gamma": "backbone.vae.encoder.downsamples.4.residual.0.gamma",
            "backbone.vae.encoder.down_blocks.2.resample.1.weight":
                "backbone.vae.encoder.downsamples.2.resample.1.weight",
            "backbone.vae.encoder.mid_block.attentions.0.to_qkv.weight":
                "backbone.vae.encoder.middle.1.to_qkv.weight",
            "backbone.vae.encoder.mid_block.resnets.1.conv2.weight":
                "backbone.vae.encoder.middle.2.residual.6.weight",
            "backbone.vae.encoder.norm_out.gamma": "backbone.vae.encoder.head.0.gamma",
            "action_query_proj.weight": "query_proj.weight",
            "backbone.vae.decoder.conv_in.weight": None,
            "backbone.vae.post_quant_conv.weight": None,
            "backbone.text_encoder.encoder.embed_tokens.weight": None,
            "action_model.model.transformer_blocks.0.attn1.to_q.weight":
                "head.model.transformer_blocks.0.attn1.to_q.weight",
        }  # fmt: skip
        for ref, ours in cases.items():
            assert rename(ref, "gr00t", "cosmos") == ours, ref


class TestStarVLACosmosOFTPolicy(TestStarVLACosmosPolicy):
    """CosmoPredict2OFT: the Cosmos tokens averaged, projected to `chunk` queries, the OFT MLP head and its l1."""

    def get_config(self):
        return dataclasses.replace(tiny_cosmos_config(self.tokenizer_file), head="oft")

    def test_features_are_the_last_block_tokens(self):
        pass  # context is the oft path's queries here

    def test_queries_pool_the_tokens(self):
        config = self.get_config()
        policy = StarVLAPolicy(config).eval()
        processor = self.get_processor(config)
        inputs = processor(self._strip_targets(make_samples(config, 2)), mode="infer")
        queries = policy.action_queries(inputs, torch.Generator().manual_seed(0))
        assert queries.shape == (2, config.chunk, 24)


class TestStarVLACosmosPIPolicy(TestStarVLACosmosPolicy):
    """CosmoPredict2PI: one layerwise-flow block per Cosmos DiT block, reading that block's output."""

    def get_config(self):
        pi = LayerwiseFMHeadConfig(attention_head_dim=8, decoder_hidden_size=24, dropout=0.0, max_seq_len=8,
                                   num_future_tokens=3, num_inference_steps=8)  # fmt: skip
        return dataclasses.replace(tiny_cosmos_config(self.tokenizer_file), head="pi", pi=pi)

    def test_features_are_the_last_block_tokens(self):
        config = self.get_config()
        torch.manual_seed(0)
        policy, processor = StarVLAPolicy(config).eval(), self.get_processor(config)
        inputs = processor(self._strip_targets(make_samples(config, 2)), mode="infer")
        context = policy.context(inputs, torch.Generator().manual_seed(0))
        assert isinstance(config.backbone, CosmosWMConfig)
        assert len(context) == config.backbone.dit.num_blocks == 2
        assert all(h.shape == (2, 1 * 4 * 4, 24) for h in context)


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


@pytest.mark.parametrize("padding", ["first_last", "zero"])
def test_padded_targets(tmp_path, padding):
    """Steps past the episode end: the last valid step (f18fbc2) or zeros before normalization (2318d9d)."""
    file = tiny_tokenizer(tmp_path)
    config = dataclasses.replace(tiny_config(file), action_padding=padding, chunk=4)
    processor = StarVLAProcessor(config, tokenizer_file=file)
    (sample,) = make_samples(config, 1)
    sample["action.is_pad"] = torch.arange(4) >= 2
    sample["action"][2:] = 7.0  # what the reader returns there does not matter
    want = sample["action"].clone()
    want[2:] = want[1] if padding == "first_last" else 0.0
    unpadded = sample | {"action": want, "action.is_pad": torch.zeros(4, dtype=torch.bool)}
    assert torch.equal(processor([sample], mode="train")["actions"], processor([unpadded], mode="train")["actions"])


def test_rename_covers_the_release_layout():
    assert rename("qwen_vl_interface.model.lm_head.weight") is None
    assert (
        rename("qwen_vl_interface.model.model.visual.blocks.0.attn.qkv.weight")
        == "backbone.visual.blocks.0.attn.qkv.weight"
    )
    assert rename("action_model.model.mlp_resnet_blocks.1.ffn.1.bias") == "head.blocks.1.fc.bias"
    assert rename("action_model.model.layer_norm2.weight") == "head.norm_out.weight"
    # QwenGR00T
    assert rename("action_model.model.transformer_blocks.3.attn1.to_out.0.weight") == (
        "head.model.transformer_blocks.3.attn1.to_out.0.weight"
    )
    assert rename("action_model.model.timestep_encoder.timestep_embedder.linear_1.bias") == (
        "head.model.timestep_encoder.timestep_embedder.linear_1.bias"
    )
    assert rename("action_model.future_tokens.weight") == "head.future_tokens.weight"
    assert rename("action_model.action_decoder.layer2.bias") == "head.action_decoder.layer2.bias"
    assert rename("action_model.state_encoder.layer1.weight") is None
    assert rename("action_model.model.proj_out_1.weight") == "head.model.proj_out_1.weight"  # GR00T: used
    assert rename("action_model.model.proj_out_1.weight", "pi") is None  # QwenPI: unused
    # WanOFT (transformers' UMT5, diffusers' Wan DiT and VAE)
    assert rename("backbone.text_encoder.encoder.embed_tokens.weight") is None  # tied to `shared`
    assert rename("action_query_proj.weight") == "query_proj.weight"
    with pytest.raises(ValueError):
        rename("action_model.model.unknown.weight")
    with pytest.raises(ValueError):
        rename("action_model.model.extra.weight")


def test_rename_maps_the_wan_release_layout():
    """Release names of each kind (diffusers / transformers layout) map onto our tensors of the full-size model (the
    whole checkpoint loads strictly in `load_policy`)."""
    with torch.device("meta"):
        ours = set(StarVLAPolicy(StarVLAConfig(backbone=WanWMConfig())).state_dict())
    t, d, v = "backbone.text_encoder.", "backbone.transformer.", "backbone.vae."
    release = {
        t + "shared.weight": "text_encoder.token_embedding.weight",
        t + "encoder.block.3.layer.0.SelfAttention.q.weight": "text_encoder.blocks.3.attn.q.weight",
        t + "encoder.block.3.layer.0.SelfAttention.relative_attention_bias.weight":
            "text_encoder.blocks.3.pos_embedding.embedding.weight",
        t + "encoder.block.3.layer.0.layer_norm.weight": "text_encoder.blocks.3.norm1.weight",
        t + "encoder.block.3.layer.1.DenseReluDense.wi_0.weight": "text_encoder.blocks.3.ffn.gate.0.weight",
        t + "encoder.block.3.layer.1.DenseReluDense.wi_1.weight": "text_encoder.blocks.3.ffn.fc1.weight",
        t + "encoder.block.3.layer.1.DenseReluDense.wo.weight": "text_encoder.blocks.3.ffn.fc2.weight",
        t + "encoder.block.3.layer.1.layer_norm.weight": "text_encoder.blocks.3.norm2.weight",
        t + "encoder.final_layer_norm.weight": "text_encoder.norm.weight",
        d + "patch_embedding.weight": "dit.patch_embedding.weight",
        d + "condition_embedder.text_embedder.linear_2.bias": "dit.text_embedding.2.bias",
        d + "condition_embedder.time_embedder.linear_1.weight": "dit.time_embedding.0.weight",
        d + "condition_embedder.time_proj.weight": "dit.time_projection.1.weight",
        d + "blocks.7.attn1.to_q.weight": "dit.blocks.7.self_attn.q.weight",
        d + "blocks.7.attn2.to_out.0.bias": "dit.blocks.7.cross_attn.o.bias",
        d + "blocks.7.attn2.norm_k.weight": "dit.blocks.7.cross_attn.norm_k.weight",
        d + "blocks.7.norm2.weight": "dit.blocks.7.norm3.weight",
        d + "blocks.7.ffn.net.0.proj.weight": "dit.blocks.7.ffn.0.weight",
        d + "blocks.7.ffn.net.2.bias": "dit.blocks.7.ffn.2.bias",
        d + "blocks.7.scale_shift_table": "dit.blocks.7.modulation",
        d + "proj_out.weight": "dit.head.head.weight",
        d + "scale_shift_table": "dit.head.modulation",
        v + "quant_conv.weight": "vae.conv1.weight",
        v + "post_quant_conv.bias": "vae.conv2.bias",
        v + "encoder.conv_in.weight": "vae.encoder.conv1.weight",
        v + "encoder.down_blocks.1.resnets.0.conv_shortcut.weight": "vae.encoder.downsamples.1.downsamples.0.shortcut.weight",
        v + "encoder.down_blocks.1.resnets.1.norm2.gamma": "vae.encoder.downsamples.1.downsamples.1.residual.3.gamma",
        v + "encoder.down_blocks.1.downsampler.time_conv.weight": "vae.encoder.downsamples.1.downsamples.2.time_conv.weight",
        v + "encoder.mid_block.attentions.0.to_qkv.weight": "vae.encoder.middle.1.to_qkv.weight",
        v + "encoder.mid_block.resnets.1.conv1.weight": "vae.encoder.middle.2.residual.2.weight",
        v + "encoder.norm_out.gamma": "vae.encoder.head.0.gamma",
        v + "decoder.conv_out.bias": "vae.decoder.head.2.bias",
        v + "decoder.up_blocks.0.resnets.2.conv2.weight": "vae.decoder.upsamples.0.upsamples.2.residual.6.weight",
        v + "decoder.up_blocks.0.upsampler.resample.1.weight": "vae.decoder.upsamples.0.upsamples.3.resample.1.weight",
    }  # fmt: skip
    for name, want in release.items():
        assert rename(name) == "backbone." + want, name
        assert "backbone." + want in ours, want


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


def test_fast_warp_applies_only_the_active_processors():
    from openram.models.starvla.modeling_starvla import warp

    torch.manual_seed(0)
    scores, seq = torch.randn(2, 10), torch.tensor([[1, 3], [2, 2]])
    greedy = FASTHeadConfig(do_sample=False)  # the repetition penalty only (then argmax)
    penalized = warp(scores, seq, greedy)
    assert torch.isfinite(penalized).all() and not torch.equal(penalized, scores)
    off = FASTHeadConfig(repetition_penalty=1.0, temperature=1.0, top_k=0, top_p=1.0)  # every processor off
    assert torch.equal(warp(scores, seq, off), scores)
    one = warp(scores, seq, FASTHeadConfig())  # the released config: top_k 1 keeps the (penalized) argmax only
    assert (torch.isfinite(one).sum(-1) == 1).all() and torch.equal(one.argmax(-1), penalized.argmax(-1))
