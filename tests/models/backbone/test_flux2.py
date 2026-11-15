"""FLUX.2 transformer pieces and AE: shapes, checkpoint keys, numerics contracts (tiny random weights, CPU)."""

import pytest
import torch

from actionkit.models.backbone.flux2.autoencoder import AutoEncoder, AutoEncoderConfig
from actionkit.models.backbone.flux2.model import EmbedND, Flux2, Flux2Config, rope

TINY_AE = AutoEncoderConfig(ch=32, ch_mult=(1, 2), num_res_blocks=1, z_channels=4)


@pytest.fixture(scope="module")
def ae():
    torch.manual_seed(0)
    ae = AutoEncoder(TINY_AE).eval()
    ae.bn.running_mean = torch.randn(16)
    ae.bn.running_var = torch.rand(16) + 0.5
    return ae


@torch.no_grad()
def test_ae_shapes_and_normalization(ae):
    x = torch.rand(2, 3, 16, 32, generator=torch.Generator().manual_seed(0)) * 2 - 1
    z = ae.encode(x)
    assert z.shape == (2, 16, 4, 8)  # one downsample (ch_mult has 2 levels) + 2x2 patchify: H / 4 here, H / 16 real
    # encode = posterior mean -> 2x2 patchify (channel-major) -> frozen BatchNorm with the running stats
    mean = ae.encoder(x)[:, :4]
    patch = mean[:, :, :2, :2].reshape(2, 4, 4)  # top-left 2x2 patch of each channel -> its 4 latent channels
    expected = (patch.flatten(1) - ae.bn.running_mean) / torch.sqrt(ae.bn.running_var + 1e-4)
    torch.testing.assert_close(z[:, :, 0, 0], expected)
    assert ae.decode(z).shape == x.shape


def test_ae_batchnorm_stays_frozen_in_train_mode(ae):
    ae.train()
    before = ae.bn.running_mean.clone()
    with torch.no_grad():
        ae.encode(torch.rand(1, 3, 16, 16))
    ae.eval()
    assert torch.equal(before, ae.bn.running_mean)


def test_state_dicts_match_the_released_safetensors():
    with torch.device("meta"):
        flux = Flux2(Flux2Config()).state_dict()
        ae = AutoEncoder(AutoEncoderConfig()).state_dict()
    # FLUX.2-klein-base-4B/flux-2-klein-base-4b.safetensors: 149 tensors, keys as-is
    assert len(flux) == 149
    assert flux["double_blocks.4.img_mlp.0.weight"].shape == (18432, 3072)
    assert flux["single_blocks.19.linear1.weight"].shape == (27648, 3072)
    assert flux["single_blocks.19.linear2.weight"].shape == (3072, 12288)
    assert flux["final_layer.adaLN_modulation.1.weight"].shape == (6144, 3072)
    assert flux["txt_in.weight"].shape == (3072, 7680)
    # FLUX.2-dev/ae.safetensors: 251 tensors incl. the BatchNorm buffers
    assert len(ae) == 251
    assert ae["encoder.conv_out.weight"].shape == (64, 512, 3, 3)
    assert ae["decoder.up.0.block.0.nin_shortcut.weight"].shape == (128, 256, 1, 1)
    assert ae["bn.running_var"].shape == (128,) and "bn.num_batches_tracked" in ae


def test_rope_runs_in_the_dtype_of_the_positions():
    # The reference builds position ids in the model dtype; in bf16 positions above 256 round (257 -> 256).
    pos = torch.tensor([[257.0]])
    assert torch.equal(rope(pos.bfloat16(), 8, 2000), rope(torch.tensor([[256.0]]).bfloat16(), 8, 2000))
    assert not torch.equal(rope(pos.bfloat16(), 8, 2000), rope(pos, 8, 2000))
    pe = EmbedND(dim=16, theta=2000, axes_dim=(4, 4, 4, 4))(torch.zeros(2, 5, 4))
    assert pe.shape == (2, 1, 5, 8, 2, 2) and pe.dtype == torch.float32
