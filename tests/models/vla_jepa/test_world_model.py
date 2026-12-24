"""VLA-JEPA latent world model (tiny random config, CPU). The bit comparison with the reference
`VisionTransformerPredictorAC` runs on the JEPA server: `scripts/parity/vla_jepa_modules.py` (the reference env is
py3.10, openram needs 3.11+; two processes over fixtures)."""

from __future__ import annotations

import pytest
import torch

from openram.models.vla_jepa.modeling_vla_jepa import WorldModel, WorldModelConfig, block_causal_mask

CONFIG = WorldModelConfig(embed_dim=6, hidden_size=28, num_layers=2, num_heads=2, action_embed_dim=10,
                          action_tokens=2, steps=3, grid_size=2)  # head dim 14: thirds rotate 4 dims, 2 pass  # fmt: skip


@pytest.fixture(scope="module")
def model() -> WorldModel:
    torch.manual_seed(0)
    return WorldModel(CONFIG).eval()


def test_block_causal_mask():
    """Step t attends to every token of steps <= t, over blocks of (action_tokens + frame_tokens)."""
    mask = block_causal_mask(2, 1, 1, add_tokens=1)  # 2 steps of 1 action + 1 frame token
    want = [[1, 1, 0, 0], [1, 1, 0, 0], [1, 1, 1, 1], [1, 1, 1, 1]]
    assert mask.tolist() == [[bool(v) for v in row] for row in want]


def test_shapes(model):
    x = torch.randn(1, 2 * 4, 6)  # 2 steps of 2x2 frame tokens
    actions = torch.randn(1, 2 * 2, 10)  # 2 steps of 2 action tokens
    with torch.no_grad():
        out = model(x, actions)
    assert out.shape == (1, 2 * 4, 6)


def test_future_does_not_change_the_past(model):
    """Block causality across the interleaved (action, frame) sequence: step 2's inputs must not move step 1."""
    torch.manual_seed(1)
    x, actions = torch.randn(1, 8, 6), torch.randn(1, 4, 10)
    later_x, later_actions = x.clone(), actions.clone()
    later_x[:, 4:] += 1.0
    later_actions[:, 2:] += 1.0
    with torch.no_grad():
        past = model(x, actions)[:, :4]
        past_with_changed_future = model(later_x, later_actions)[:, :4]
    assert torch.equal(past, past_with_changed_future)


def test_actions_condition_their_own_step(model):
    torch.manual_seed(2)
    x, actions = torch.randn(1, 8, 6), torch.randn(1, 4, 10)
    changed = actions.clone()
    changed[:, :2] += 1.0  # step 1's action tokens
    with torch.no_grad():
        out = model(x, actions)
        out_changed = model(x, changed)
    assert not torch.equal(out[:, :4], out_changed[:, :4])
