"""LingBot-VA tests on a tiny config (CPU; float64 where outputs are compared across code paths)."""

import dataclasses

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer, models, pre_tokenizers, processors

from openram.models.backbone.wan.text_encoder import WanTextEncoderConfig
from openram.models.lingbot_va import modeling_lingbot_va as m
from openram.models.lingbot_va.configuration_lingbot_va import LingBotVAConfig, LingBotVATransformerConfig
from openram.models.lingbot_va.processing_lingbot_va import LingBotVAProcessor

TINY_T = LingBotVATransformerConfig(hidden_dim=24, ffn_dim=32, freq_dim=16, text_dim=12, num_heads=2, head_dim=12,
                                    num_layers=2, action_dim=5)  # fmt: skip
TINY = LingBotVAConfig(
    transformer=TINY_T,
    text_encoder=WanTextEncoderConfig(vocab=16, dim=12, dim_attn=8, dim_ffn=16, num_heads=2, num_layers=1),
    vae_dim=4, vae_dec_dim=4, text_len=6, image_size=(32, 32), used_action_channels=(0, 1, 2),
    action_q01=(-1.0, -0.5, 0.0), action_q99=(1.0, 0.5, 2.0), frame_chunk_size=2, action_per_frame=3,
    attn_window=4, num_inference_steps=2, action_num_inference_steps=3,
)  # fmt: skip


def test_schedule_is_the_shifted_linear_one():
    s = m.FlowMatchScheduler(5.0)
    s.set_timesteps(4)
    u = torch.tensor([1.0, 0.75, 0.5, 0.25])
    torch.testing.assert_close(s.sigmas, 5 * u / (1 + 4 * u))
    torch.testing.assert_close(s.timesteps, s.sigmas * 1000)
    x, v = torch.ones(3), torch.full((3,), 2.0)
    torch.testing.assert_close(s.step(v, s.timesteps[1], x), x + v * (s.sigmas[2] - s.sigmas[1]))
    torch.testing.assert_close(s.step(v, s.timesteps[3], x), x - v * s.sigmas[3])  # the last step goes to sigma 0


def test_training_weights_have_mean_one():
    s = m.FlowMatchScheduler(5.0)
    assert s.linear_timesteps_weights.min() == 0
    torch.testing.assert_close(s.linear_timesteps_weights.mean(), torch.tensor(1.0))


def test_action_positions_sit_between_latent_frames():
    g = m.mesh_id(2, 3, 1, f_shift=4, action=True)
    torch.testing.assert_close(g[0], torch.tensor([4.25, 4.5, 4.75, 5.25, 5.5, 5.75]))
    assert (g[1:] == -1).all()
    v = m.mesh_id(1, 2, 2, f_shift=3)
    assert v.dtype == torch.int64 and v.tolist() == [[3] * 4, [0, 0, 1, 1], [0, 1, 0, 1]]


def test_cache_slots_eviction_and_temporary_writes():
    c = m.LayerKVCache(4, 1, 1, 1, "cpu", torch.float64)
    kv = [torch.full((1, 2, 1, 1), float(i), dtype=torch.float64) for i in range(4)]
    slots, k, _ = c.write(kv[0], kv[0], is_pred=False)
    assert slots.tolist() == [0, 1] and k.flatten().tolist() == [0, 0]
    c.write(kv[1], kv[1], is_pred=True)
    c.clear_pred()  # predicted entries are dropped
    assert c.mask.tolist() == [True, True, False, False]
    c.write(kv[2], kv[2], is_pred=False)
    _, k, _ = c.write(kv[3], kv[3], is_pred=False)  # full: the oldest write (ids 0) is evicted, its slots reused
    assert k.flatten().tolist() == [3, 3, 2, 2] and c.id.tolist() == [2, 2, 1, 1]


def _dense_masks(*args, device):
    self_mod, cross_mod, n, n_text = m.mask_mods(*args, device=device)
    q, zero = torch.arange(n)[:, None], torch.tensor(0)
    return self_mod(zero, zero, q, torch.arange(n)[None]), cross_mod(zero, zero, q, torch.arange(n_text)[None])


def _dense_attn(q, k, v, *, block_mask):
    return F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                                          attn_mask=block_mask).transpose(1, 2)  # fmt: skip


@torch.no_grad()
def test_cached_inference_equals_the_teacher_forced_training_forward(monkeypatch):
    """Two chunks of one sample: the training forward (noisy chunk 1 attends to the clean chunk 0 copy; its actions also
    to the clean chunk-1 video) equals inference on a cache holding exactly those clean K/V."""
    monkeypatch.setattr(m, "flex_masks", _dense_masks)
    monkeypatch.setattr(m, "flex_attn", _dense_attn)
    torch.manual_seed(0)
    model = m.LingBotVATransformer(TINY_T).double().eval()
    g = torch.Generator().manual_seed(1)
    fr, h, w, n, a = 4, 2, 4, 3, TINY_T.action_dim  # 2 chunks of 2 latent frames, 3 actions per frame

    def rnd(*s):
        return torch.randn(*s, generator=g, dtype=torch.float64)

    clean_v, noisy_v = rnd(1, 48, fr, h, w), rnd(1, 48, fr, h, w)
    clean_a, noisy_a = rnd(1, a, fr, n, 1), rnd(1, a, fr, n, 1)
    t_v, t_a, text = torch.rand(1, fr, generator=g) * 1000, torch.rand(1, fr, generator=g) * 1000, rnd(1, 5, 12)
    zeros = torch.zeros(1, fr)
    video = {"noisy": noisy_v, "clean": clean_v, "timesteps": t_v, "cond_timesteps": zeros,
             "grid": m.mesh_id(fr, h // 2, w // 2)[None]}  # fmt: skip
    actions = {"noisy": noisy_a, "clean": clean_a, "timesteps": t_a, "cond_timesteps": zeros,
               "grid": m.mesh_id(fr, n, 1, action=True)[None]}  # fmt: skip
    pred_v, pred_a = model.forward_train(video, actions, text, chunk_size=2, window_size=64)

    caches = [m.LayerKVCache(64, 1, 2, 12, "cpu", torch.float64) for _ in range(2)]

    def run(x, t, f0, action, update):
        grid = m.mesh_id(2, n, 1, f0, action=True) if action else m.mesh_id(2, h // 2, w // 2, f0)
        return model(x, t, grid[None], text, action=action, caches=caches, update_cache=update)

    c0, c1 = slice(0, 2), slice(2, 4)
    v0 = run(noisy_v[:, :, c0], t_v[:, c0], 0, False, 0)
    torch.testing.assert_close(v0, pred_v[:, : v0.shape[1]])
    run(clean_v[:, :, c0], zeros[:, c0], 0, False, 2)
    a0 = run(noisy_a[:, :, c0], t_a[:, c0], 0, True, 0)
    torch.testing.assert_close(a0, pred_a[:, : a0.shape[1]])
    run(clean_a[:, :, c0], zeros[:, c0], 0, True, 2)
    torch.testing.assert_close(run(noisy_v[:, :, c1], t_v[:, c1], 2, False, 0), pred_v[:, v0.shape[1] :])
    run(clean_v[:, :, c1], zeros[:, c1], 2, False, 1)  # the chunk's video, as the final t = 0 pass writes it
    torch.testing.assert_close(run(noisy_a[:, :, c1], t_a[:, c1], 2, True, 0), pred_a[:, a0.shape[1] :])


@pytest.fixture
def tokenizer_file(tmp_path):
    words = ["<pad>", "</s>", "<unk>", "pick", "up", "the", "bowl"]
    tok = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok.post_processor = processors.TemplateProcessing(single="$A </s>", special_tokens=[("</s>", 1)])
    tok.save(str(tmp_path / "tok.json"))
    return tmp_path / "tok.json"


def _sample(t, seed):
    g = np.random.default_rng(seed)
    images = {f"observation.images.{c}": g.integers(0, 256, (t, 32, 32, 3), dtype=np.uint8) for c in TINY.cameras}
    return images | {"task": "pick up the bowl"}


@torch.no_grad()
def test_episode_calls(tokenizer_file):
    """First call: 1 frame -> the chunk minus its first latent frame's actions; then the executed steps' frames go in
    and replace the predicted K/V; the cache never outgrows its window."""
    torch.manual_seed(0)
    policy = m.LingBotVAPolicy(TINY).eval()
    processor = LingBotVAProcessor(TINY, tokenizer_file=tokenizer_file)
    state = None
    for call, frames in enumerate([1, 4, 8, 8, 8]):  # the env executes 4 (then 6) steps; 4 frames per latent
        state = policy.encode_observation(processor([_sample(frames, call)], mode="infer"), state=state)
        assert not any(c.is_pred[c.mask].any() for c in state.caches)
        out = policy.sample_actions(state)
        state = out.state
        assert out.actions.shape == (1, 3 if call == 0 else 6, 3)
        assert state.frame_st_id == 2 * call
        assert all(c.is_pred[c.mask].sum() == 2 * 2 + 2 * 3 for c in state.caches)  # the chunk's video + actions
        assert state.actions is not None and state.actions.shape == (3, 2, 3)
    q01, q99 = torch.tensor(TINY.action_q01), torch.tensor(TINY.action_q99)
    assert ((out.actions >= q01 - 3 * (q99 - q01)) & (out.actions <= q99 + 3 * (q99 - q01))).all()


def test_action_normalization_roundtrip():
    policy = m.LingBotVAPolicy(dataclasses.replace(TINY))
    x = np.random.default_rng(0).uniform(-1, 1, (3, 2, 3)).astype(np.float32)
    z = policy.normalize_actions(x)
    assert z.shape == (1, TINY_T.action_dim, 2, 3, 1) and (z[0, 3:] == -1).all()  # unused channels
    np.testing.assert_allclose(policy.denormalize_actions(z), x, atol=1e-5)


def test_processor_frames_and_prompts(tokenizer_file):
    processor = LingBotVAProcessor(TINY, tokenizer_file=tokenizer_file)
    s = _sample(3, 0)
    out = processor([s], mode="infer")
    assert out["frames"].shape == (1, 2, 3, 3, 32, 32) and out["frames"].dtype == torch.float32
    cam = torch.from_numpy(s["observation.images.eye_in_hand_rgb"]).float().permute(3, 0, 1, 2)
    torch.testing.assert_close(out["frames"][0, 1], cam / 255.0 * 2.0 - 1.0)  # the resize is the identity here
    assert out["text_ids"][0, :5].tolist() == [3, 4, 5, 6, 1] and out["null_text_ids"][0, :2].tolist() == [1, 0]


def test_training_loss_reaches_every_trained_weight(monkeypatch):
    monkeypatch.setattr(m, "flex_masks", _dense_masks)
    monkeypatch.setattr(m, "flex_attn", _dense_attn)
    torch.manual_seed(0)
    policy = m.LingBotVAPolicy(dataclasses.replace(TINY, gradient_checkpointing=False))
    mask = torch.zeros(1, TINY_T.action_dim, 4, 3, 1, dtype=torch.bool)
    mask[:, :3] = True
    out = policy(latents=torch.randn(1, 48, 4, 2, 4), text_emb=torch.randn(1, 6, 12),
                 actions=torch.randn(1, TINY_T.action_dim, 4, 3, 1) * mask, actions_mask=mask)  # fmt: skip
    out.loss.backward()
    assert torch.isfinite(out.loss) and set(out.loss_dict) == {"video", "action"}
    unused = {n for n, p in policy.transformer.named_parameters() if p.grad is None or not p.grad.any()}
    assert unused == {"condition_embedder_action.text_embedder." + k for k in ("linear_1.weight", "linear_1.bias",
                                                                              "linear_2.weight", "linear_2.bias")}  # fmt: skip


def test_processor_makes_one_pass_per_latent_sample(tokenizer_file):
    """Episodes differ in length: one training pass per sample (the reference's batches of one)."""
    processor = LingBotVAProcessor(TINY, tokenizer_file=tokenizer_file)
    s = {"latents": torch.zeros(48, 4, 2, 4), "text_emb": torch.zeros(6, 12),
         "actions": torch.zeros(5, 4, 3, 1), "actions_mask": torch.ones(5, 4, 3, 1, dtype=torch.bool)}  # fmt: skip
    longer = s | {"latents": torch.zeros(48, 6, 2, 4)}
    out = processor([s, longer], mode="train")
    assert [tuple(p["latents"].shape) for p in out] == [(1, 48, 4, 2, 4), (1, 48, 6, 2, 4)]
    assert {k: tuple(v.shape) for k, v in out[0].items()} == {
        "latents": (1, 48, 4, 2, 4), "text_emb": (1, 6, 12), "actions": (1, 5, 4, 3, 1), "actions_mask": (1, 5, 4, 3, 1)
    }  # fmt: skip
