"""VLA-JEPA action head: GR00T's flow-matching head (already bit-verified in models/starvla) plus the state token.
The bit comparison with the reference `FlowmatchingActionHead` runs on the JEPA server:
`scripts/parity/vla_jepa_modules.py`."""

from __future__ import annotations

import pytest
import torch

from openram.models.starvla.configuration_starvla import GR00THeadConfig
from openram.models.vla_jepa.modeling_vla_jepa import ActionHead

CONFIG = GR00THeadConfig()  # the released run's values = VLA-JEPA's LIBERO config.yaml (DiT-B, 16 layers)


@pytest.fixture(scope="module")
def head() -> ActionHead:
    torch.manual_seed(0)
    return ActionHead(CONFIG, context_dim=64, action_dim=7, chunk=7, state_dim=8).eval()


def test_sample_shape_and_token_layout(head: ActionHead):
    embodied, state = torch.randn(2, 32, 64), torch.randn(2, 1, 8)
    with torch.no_grad():
        actions = head.sample((embodied, state), generator=None)
    assert actions.shape == (2, 7, 7)


def test_state_conditions_the_velocity(head: ActionHead):
    torch.manual_seed(1)
    embodied, state = torch.randn(1, 32, 64), torch.randn(1, 1, 8)
    actions, timesteps = torch.randn(1, 7, 7), torch.tensor([500])
    with torch.no_grad():
        v = head.velocity(actions, (embodied, state), timesteps)
        v_other_state = head.velocity(actions, (embodied, state + 1.0), timesteps)
    assert v.shape == (1, 7, 7) and not torch.equal(v, v_other_state)


def test_loss_rng_order_is_noise_then_time(head: ActionHead):
    """The reference draws the action noise from the device generator first, then the Beta time on CPU."""
    torch.manual_seed(2)
    embodied, state, actions = torch.randn(1, 32, 64), torch.randn(1, 1, 8), torch.randn(1, 7, 7)
    torch.manual_seed(3)
    with torch.no_grad():
        loss = head.loss((embodied, state), actions)
    torch.manual_seed(3)
    noise = torch.randn(actions.shape)
    sample = torch.distributions.Beta(CONFIG.noise_beta_alpha, CONFIG.noise_beta_beta).sample(torch.Size([1]))
    t = ((CONFIG.noise_s - sample) / CONFIG.noise_s)[:, None, None]
    with torch.no_grad():
        pred = head.velocity((1 - t) * noise + t * actions, (embodied, state),
                             (t[:, 0, 0] * CONFIG.num_timestep_buckets).long())  # fmt: skip
    torch.testing.assert_close(loss, ((pred - (actions - noise)) ** 2).mean())
