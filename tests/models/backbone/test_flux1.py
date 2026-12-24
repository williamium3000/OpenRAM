"""FLUX.1 AE encoder (diffusers layout): shapes, checkpoint keys, the posterior (tiny random weights, CPU)."""

import torch

from openram.models.backbone.flux1.autoencoder import AutoEncoder, AutoEncoderConfig

TINY = AutoEncoderConfig(block_out_channels=(8, 16), layers_per_block=1, latent_channels=4, norm_num_groups=4)


def test_encoder_shapes_and_posterior():
    torch.manual_seed(0)
    ae = AutoEncoder(TINY).eval()
    x = torch.rand(2, 3, 16, 12) * 2 - 1
    with torch.no_grad():
        mean, std = ae.encode(x)
        moments = ae.encoder(x)
    assert mean.shape == std.shape == (2, 4, 8, 6)  # one downsample per level after the first
    torch.testing.assert_close(mean, moments[:, :4], rtol=0, atol=0)
    torch.testing.assert_close(std, torch.exp(0.5 * moments[:, 4:].clamp(-30, 20)), rtol=0, atol=0)


def test_keys_follow_diffusers():
    keys = set(AutoEncoder(TINY).state_dict())
    for k in (
        "encoder.conv_in.weight",
        "encoder.down_blocks.0.resnets.0.norm1.weight",
        "encoder.down_blocks.0.downsamplers.0.conv.weight",
        "encoder.down_blocks.1.resnets.0.conv_shortcut.weight",  # 8 -> 16 channels
        "encoder.mid_block.attentions.0.to_q.weight",
        "encoder.mid_block.attentions.0.to_out.0.weight",
        "encoder.mid_block.resnets.1.conv2.bias",
        "encoder.conv_norm_out.weight",
        "encoder.conv_out.weight",
    ):
        assert k in keys, k
    assert not any("down_blocks.1.downsamplers" in k for k in keys)  # the last level does not downsample
