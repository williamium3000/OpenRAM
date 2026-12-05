"""Wan2.2 VAE: shapes, checkpoint keys and the causal chunking contract (tiny random weights, CPU)."""

import pytest
import torch

from openram.models.backbone.wan.vae import WanVAE


@pytest.fixture(scope="module")
def vae():
    torch.manual_seed(0)
    vae = WanVAE(dim=4, dec_dim=4).eval()
    for p in vae.parameters():  # larger than the default init so every path contributes
        p.data.normal_(0, 0.3)
    return vae


@pytest.fixture(scope="module")
def video():
    return torch.rand(2, 3, 9, 32, 48, generator=torch.Generator().manual_seed(0)) * 2 - 1


@torch.no_grad()
def test_shapes(vae, video):
    z = vae.encode(video)
    assert z.shape == (2, 48, 3, 2, 3)
    x = vae.decode(z)
    assert x.shape == video.shape
    assert x.abs().max() <= 1


@torch.no_grad()
def test_encoding_is_causal_in_chunks(vae, video):
    # first frame alone, then chunks of 4 frames: a prefix of 1 + 4k frames gives the first 1 + k latents
    z = vae.encode(video)
    torch.testing.assert_close(vae.encode(video[:, :, :1]), z[:, :, :1])
    torch.testing.assert_close(vae.encode(video[:, :, :5]), z[:, :, :2])


@torch.no_grad()
def test_decoding_is_causal(vae, video):
    z = vae.encode(video)
    x = vae.decode(z)
    torch.testing.assert_close(vae.decode(z[:, :, :1]), x[:, :, :1])
    torch.testing.assert_close(vae.decode(z[:, :, :2]), x[:, :, :5])


@torch.no_grad()
def test_sampling_draws_from_the_posterior(vae, video):
    """`sample`: mean + exp(logvar / 2) * N(0, 1) from the generator (with logvar = 0 here: mean + noise)."""
    v = video[:, :, :1]
    a = vae.encode(v, sample=True, generator=torch.Generator().manual_seed(0))
    assert torch.equal(a, vae.encode(v, sample=True, generator=torch.Generator().manual_seed(0)))
    assert not torch.equal(a, vae.encode(v))
    unit = WanVAE(dim=4, dec_dim=4).eval()
    unit.load_state_dict(vae.state_dict())
    bias = unit.conv1.bias
    assert bias is not None
    unit.conv1.weight.data[48:], bias.data[48:] = 0, 0  # logvar = 0
    mean = unit.encode(v, normalize=False)
    noise = torch.randn(mean.shape, generator=torch.Generator().manual_seed(0))
    torch.testing.assert_close(unit.encode(v, sample=True, generator=torch.Generator().manual_seed(0), normalize=False),
                               mean + noise)  # fmt: skip
    torch.testing.assert_close(vae.encode(v), (vae.encode(v, normalize=False) - vae.mean) * vae.inv_std)


def test_rejects_frame_counts_the_chunking_would_drop(vae, video):
    with pytest.raises(ValueError, match="1 \\+ 4k"):
        vae.encode(video[:, :, :8])


def test_state_dict_matches_converted_checkpoint():
    # Wan-Series-Converted-Safetensors/Wan2.2_VAE.safetensors: 196 tensors, keys without a prefix
    with torch.device("meta"):
        sd = WanVAE().state_dict()
    assert len(sd) == 196
    assert sd["conv1.weight"].shape == (96, 96, 1, 1, 1)
    assert sd["decoder.conv1.weight"].shape == (1024, 48, 3, 3, 3)
    assert sd["encoder.middle.2.residual.6.weight"].shape == (640, 640, 3, 3, 3)
    assert sd["decoder.head.2.weight"].shape == (12, 256, 3, 3, 3)
    assert "mean" not in sd and "inv_std" not in sd
