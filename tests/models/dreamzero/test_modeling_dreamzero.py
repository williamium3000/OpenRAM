"""DreamZero tests on a tiny config (CPU)."""

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from openram.models.backbone.wan.text_encoder import WanTextEncoderConfig
from openram.models.dreamzero.configuration_dreamzero import DreamZeroConfig, DreamZeroDiTConfig
from openram.models.dreamzero.modeling_dreamzero import (
    DreamZeroPolicy,
    Layout,
    SelfAttention,
    UniPCScheduler,
    rope_apply,
    rope_tables,
    video_freqs,
)
from openram.models.dreamzero.processing_dreamzero import (
    CAMERAS,
    DreamZeroProcessor,
    RoboArenaFrames,
    q99_normalize,
    q99_unnormalize,
)
from openram.models.dreamzero.wan21 import WanVAEEncoder

TINY = DreamZeroConfig(
    dit=DreamZeroDiTConfig(dim=48, ffn_dim=64, freq_dim=16, text_dim=24, clip_dim=32, num_heads=4, num_layers=2,
                           action_dim=6, state_dim=5, hidden_size=8),
    text_encoder=WanTextEncoderConfig(vocab=50, dim=24, dim_attn=16, dim_ffn=32, num_heads=2, num_layers=1),
    clip_layers=2, vae_dim=8, actions_per_chunk=4, max_chunks=2, num_frames=17, text_len=7,
)  # fmt: skip
H, W = 32, 64  # pixels of the tiled views -> latent 4 x 8 -> 2 x 4 tokens per frame


@pytest.fixture(scope="module")
def policy():
    torch.manual_seed(0)
    return DreamZeroPolicy(TINY)


def _train_inputs(seed=0):
    g = torch.Generator().manual_seed(seed)
    return dict(
        images=torch.randint(0, 255, (1, TINY.num_frames, H, W, 3), dtype=torch.uint8, generator=g),
        state=torch.randn(1, TINY.max_chunks, 5, generator=g), text_ids=torch.randint(0, 50, (1, 7), generator=g),
        text_mask=torch.ones(1, 7, dtype=torch.long), action=torch.rand(1, 8, 6, generator=g) * 2 - 1,
        action_mask=torch.ones(1, 8, 6), has_real_action=torch.ones(1, dtype=torch.bool),
    )  # fmt: skip


def test_training_loss_and_gradients(policy):
    policy.train()
    torch.manual_seed(1)
    out = policy(**_train_inputs())
    assert torch.isfinite(out.loss) and set(out.loss_dict) == {"dynamics", "action"}
    out.loss.backward()
    assert policy.dit.action_encoder.W1.W.grad is not None and policy.dit.blocks[0].self_attn.q.weight.grad is not None
    assert all(p.grad is None for p in policy.vae.parameters())
    policy.zero_grad()
    policy.eval()


def _dense_train_mask(fs, n_blocks, fpc, na, ns):
    """The training visibility, written as one boolean mask over [clean; noisy; actions; states]."""
    half = fs * (1 + n_blocks * fpc)
    n = 2 * half + n_blocks * (na + ns)
    m = torch.zeros(n, n, dtype=torch.bool)
    m[:fs, :fs] = True
    m[half : half + fs, half : half + fs] = True
    a0, s0 = 2 * half, 2 * half + n_blocks * na
    for i in range(n_blocks):
        start, end = fs + i * fs * fpc, fs + (i + 1) * fs * fpc
        m[start:end, :end] = True  # clean chunk: causal over clean frames
        a, s = slice(a0 + i * na, a0 + (i + 1) * na), slice(s0 + i * ns, s0 + (i + 1) * ns)
        for rows in (slice(half + start, half + end), a):
            m[rows, :start] = True
            m[rows, half + start : half + end] = True
            m[rows, a] = True
            m[rows, s] = True
        m[s, s] = True
    return m


def test_training_attention_equals_dense_mask():
    torch.manual_seed(0)
    attn = SelfAttention(48, 4, 1e-6).double()
    lay = Layout(tokens_per_frame=3, frames_per_chunk=2, actions_per_chunk=4, states_per_chunk=1, window_frames=5)
    n_blocks, half = 2, 3 * 5
    x = torch.randn(1, 2 * half + n_blocks * 5, 48, dtype=torch.float64)
    tables, fa, fs_ = rope_tables(12, torch.device("cpu"))
    fv = video_freqs(tables, 5, 1, 3, 0)
    freg = torch.cat([fv, fa[:8].view(8, 1, -1), fs_[:2].view(2, 1, -1)])
    out = attn.forward_train(x, fv, freg, 10, lay)

    q, k, v = attn.qkv(x)
    rq = torch.cat([rope_apply(q[:, :half], fv), rope_apply(q[:, half:], freg)], 1)
    rk = torch.cat([rope_apply(k[:, :half], fv), rope_apply(k[:, half:], freg)], 1)
    mask = _dense_train_mask(3, n_blocks, 2, 4, 1)
    ref = F.scaled_dot_product_attention(rq.transpose(1, 2), rk.transpose(1, 2), v.transpose(1, 2), attn_mask=mask)
    torch.testing.assert_close(out, attn.o(ref.transpose(1, 2).flatten(2)))


def test_unipc_recovers_x0_from_exact_flow():
    # With the exact flow v = noise - x0 every step's x0 estimate is exact, so the sampler must land on x0.
    g = torch.Generator().manual_seed(0)
    x0, noise = (
        torch.randn(1, 3, 4, generator=g, dtype=torch.float64),
        torch.randn(1, 3, 4, generator=g, dtype=torch.float64),
    )
    sched = UniPCScheduler(16, 5.0, "cpu")
    sched.sigmas = sched.sigmas.double()
    x = (1 - sched.sigmas[0]) * x0 + sched.sigmas[0] * noise  # the schedule starts at sigma 0.999..., not 1
    for i in range(16):
        x = sched.step(noise - x0, x, i)
    torch.testing.assert_close(x, x0)


def test_vae_encoder_is_causal():
    torch.manual_seed(0)
    vae = WanVAEEncoder(dim=4).double()
    video = torch.rand(1, 3, 9, 16, 16, dtype=torch.float64) * 2 - 1
    torch.testing.assert_close(vae(video)[:, :, :2], vae(video[:, :, :5]))


def test_inference_episode(policy):
    policy = DreamZeroPolicy(TINY).to(torch.bfloat16).eval()  # inference runs in bf16 (noise and caches are bf16)
    g = torch.Generator().manual_seed(3)
    frames = torch.randint(0, 255, (1, 4, H, W, 3), dtype=torch.uint8, generator=g)
    inp = dict(images=frames[:, :1], state=torch.randn(1, 1, 5, dtype=torch.float64, generator=g),
               text_ids=torch.randint(0, 50, (1, 7), generator=g), text_mask=torch.ones(1, 7, dtype=torch.long))  # fmt: skip
    inp |= {"negative_ids": inp["text_ids"].flip(1), "negative_mask": inp["text_mask"]}
    out = policy.predict_action(inp, state=None)
    assert out.actions.shape == (1, 4, 6) and out.aux["video"].shape == (1, 16, 3, 4, 8)
    starts = [out.state.start_frame]
    state = out.state
    for _ in range(3):
        out = policy.predict_action(inp | {"images": frames}, state=state)
        state = out.state
        starts.append(state.start_frame)
        assert out.aux["video"].shape == (1, 16, 3 if starts[-1] == 3 else 2, 4, 8)  # a restart adds its first frame
    assert starts == [3, 5, 3, 5]  # the KV window (1 + 2 * 2 frames) is full after two chunks: restart
    assert state.caches[0][0].shape[2] == 3 * 8  # 3 frames of 8 tokens cached
    # deterministic: a fresh episode repeats the first call exactly (fixed per-call noise seed)
    again = policy.predict_action(inp, state=None)
    first = policy.predict_action(inp, state=None)
    torch.testing.assert_close(again.actions, first.actions, rtol=0, atol=0)


def test_processor_layout_state_and_actions(tmp_path):
    tok = tmp_path / "tokenizer.json"
    from tokenizers import Tokenizer, models, pre_tokenizers

    t = Tokenizer(models.WordLevel({"<pad>": 0, "</s>": 1, "<unk>": 2}, unk_token="<unk>"))
    t.pre_tokenizer = pre_tokenizers.Whitespace()
    t.save(str(tok))
    q = {"q01": torch.tensor([-1.0] * 7), "q99": torch.tensor([2.0] * 7)}
    stats = {"oxe_droid": {"state.joint_position": q, "action.joint_position": q,
                           "state.gripper_position": {"q01": torch.tensor([0.0]), "q99": torch.tensor([1.0])},
                           "action.gripper_position": {"q01": torch.tensor([0.0]), "q99": torch.tensor([1.0])}}}  # fmt: skip
    proc = DreamZeroProcessor(DreamZeroConfig(), stats, tokenizer_file=tok)
    cams = {c: torch.full((1, 180, 320, 3), i * 50, dtype=torch.uint8) for i, c in enumerate(CAMERAS)}
    sample = {**{f"observation.images.{c}": v for c, v in cams.items()},
              "observation.state": torch.tensor([[0.5] * 7 + [0.25]], dtype=torch.float64), "task": "Pick"}  # fmt: skip
    out = proc([sample], "infer")
    img = out["images"][0, 0]
    assert img.shape == (352, 640, 3)

    def px(v):  # uint8 -> /255 -> *255 -> truncated, as the reference
        return int((torch.tensor(float(v)) / 255.0 * 255).to(torch.uint8))

    assert (img[:176] == px(100)).all() and (img[176:, :320] == 0).all() and (img[176:, 320:] == px(50)).all()
    assert out["state"].shape == (1, 1, 64) and out["state"].dtype == torch.float64
    torch.testing.assert_close(out["state"][0, 0, :8], torch.tensor([0.0] * 7 + [-0.5], dtype=torch.float64))
    actions = torch.zeros(1, 24, 32)
    back = proc.postprocess_actions(actions, [sample])
    torch.testing.assert_close(back[0, 0], torch.tensor([1.0] * 7 + [0.5]))  # relative 0.5 + joints 0.5; gripper


def test_processor_train_stacks_reference_samples(tmp_path):
    """`mode="train"`: samples already in the reference's training format, stacked into the policy's inputs."""
    tok = tmp_path / "tokenizer.json"
    from tokenizers import Tokenizer, models

    Tokenizer(models.WordLevel({"<pad>": 0, "</s>": 1, "<unk>": 2}, unk_token="<unk>")).save(str(tok))
    proc = DreamZeroProcessor(DreamZeroConfig(), None, tokenizer_file=tok)
    samples = [{k: v[0] for k, v in _train_inputs(seed).items()} for seed in range(2)]
    out = proc(samples, "train")
    for k, v in _train_inputs(1).items():
        assert torch.equal(out[k][1], v[0]), k


def test_q99_roundtrip():
    stats = {"q01": torch.tensor([-2.0, 0.0]), "q99": torch.tensor([2.0, 0.0])}
    x = torch.tensor([[1.0, 0.3]], dtype=torch.float64)
    y = q99_normalize(x, stats)
    torch.testing.assert_close(y, torch.tensor([[0.5, 0.3]], dtype=torch.float64))  # q01 == q99: passed through
    torch.testing.assert_close(q99_unnormalize(y[:, :1], {k: v[:1] for k, v in stats.items()}), x[:, :1])


def test_roboarena_frames():
    buf = RoboArenaFrames()
    seen = []
    for i in range(3):
        out = buf({c: torch.full((1,), i) for c in CAMERAS})
        seen.append(out[CAMERAS[0]].flatten().tolist())
    assert seen == [[0], [0, 0, 0, 1], [0, 0, 1, 2]]
    assert np.isscalar(buf.frames_per_call)
