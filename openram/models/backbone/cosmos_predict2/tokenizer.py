# Ported from Cosmos Policy (github.com/NVlabs/cosmos-policy @18a2acc, Apache-2.0): cosmos_policy/_src/predict2/
# tokenizers/wan2pt1.py and cosmos_policy/tokenizers/wan2pt1.py (the Wan2.1 VAE as Cosmos-Predict2 runs it: bf16
# weights, no autocast, the first frame alone then chunks of `temporal_window` frames). Encoder only; its blocks are those of the Wan2.2 VAE
# (`openram.models.backbone.wan.vae`), which shares them with Wan2.1.
"""Cosmos-Predict2's tokenizer: the Wan2.1 video VAE encoder. Video [B, 3, 1+4k, H, W] in [-1, 1] -> latents
[B, 16, 1+k, H/8, W/8], normalized per channel.

Weights: `Wan-AI/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth` (= `nvidia/Cosmos-Predict2-2B-Video2World/tokenizer/tokenizer.pth`,
same sha256), decoder keys dropped.
"""

import torch
from torch import nn

from openram.models.backbone.wan.vae import (
    AttentionBlock,
    CausalConv3d,
    Resample,
    ResidualBlock,
    RMSNorm,
    _cached_conv,
)

LATENT_MEAN = [
    -0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508,
    0.4134, -0.0715, 0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921,
]  # fmt: skip
LATENT_STD = [
    2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743,
    3.2687, 2.1526, 2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.9160,
]  # fmt: skip


class Encoder3d(nn.Module):
    def __init__(self, dim: int = 96, z_dim: int = 32):
        super().__init__()
        dims = [dim * u for u in (1, 1, 2, 4, 4)]
        self.conv1 = CausalConv3d(3, dims[0], 3, padding=1)
        layers: list[nn.Module] = []
        for i, mode in enumerate(("downsample2d", "downsample3d", "downsample3d", None)):
            layers += [ResidualBlock(dims[i], dims[i + 1]), ResidualBlock(dims[i + 1], dims[i + 1])]
            if mode:
                layers.append(Resample(dims[i + 1], mode))
        self.downsamples = nn.Sequential(*layers)
        d = dims[-1]
        self.middle = nn.Sequential(ResidualBlock(d, d), AttentionBlock(d), ResidualBlock(d, d))
        self.head = nn.Sequential(RMSNorm(d, images=False), nn.SiLU(), CausalConv3d(d, z_dim, 3, padding=1))

    def forward(self, x, feat_cache, feat_idx):
        x = _cached_conv(self.conv1, x, feat_cache, feat_idx)
        for layer in self.downsamples:
            x = layer(x, feat_cache, feat_idx)
        for layer in self.middle:
            x = layer(x, feat_cache, feat_idx) if isinstance(layer, ResidualBlock) else layer(x)
        return _cached_conv(self.head[2], self.head[1](self.head[0](x)), feat_cache, feat_idx)


class Wan21VAEEncoder(nn.Module):
    """Frozen; run it in eval mode under `torch.no_grad()`, with weights in the dtype of the reference (bf16).
    `dim`: the encoder width (96; tests shrink it)."""

    z_dim = 16

    def __init__(self, dim: int = 96):
        super().__init__()
        self.encoder = Encoder3d(dim, self.z_dim * 2)
        self.conv1 = CausalConv3d(self.z_dim * 2, self.z_dim * 2, 1)

    def encode(
        self,
        video: torch.Tensor,
        temporal_window: int = 4,
        sample: bool = False,
        generator: torch.Generator | None = None,
        normalize: bool = True,
    ) -> torch.Tensor:
        """The posterior mean (`normalize`: (mu - mean) * (1 / std), the constants rounded to the video's dtype first),
        or with `sample` a draw from the posterior as diffusers' `latent_dist.sample()` (mean + exp(clamped logvar / 2)
        * N(0, 1), the noise drawn in the latents' dtype from `generator`, else from the default generator of the
        latents' device; StarVLA's WM4A normalizes with a division afterwards, not here). The first frame is encoded
        alone, then chunks of `temporal_window` frames (a multiple of 4; the last may be shorter)."""
        if video.shape[2] % 4 != 1 or temporal_window % 4:
            raise ValueError(
                f"Need 1 + 4k frames and a window multiple of 4, got {video.shape[2]}, {temporal_window}."
            )
        feat_cache: list = [None] * sum(isinstance(m, CausalConv3d) for m in self.encoder.modules())
        w = temporal_window
        chunks = [video[:, :, :1]] + [video[:, :, i : i + w] for i in range(1, video.shape[2], w)]
        out = torch.cat([self.encoder(chunk, feat_cache, [0]) for chunk in chunks], 2)
        mu, logvar = self.conv1(out).chunk(2, dim=1)
        if sample:
            std = torch.exp(0.5 * torch.clamp(logvar, -30.0, 20.0))
            device = mu.device if generator is None else generator.device
            mu = mu + std * torch.randn(mu.shape, generator=generator, device=device, dtype=mu.dtype).to(mu.device)
        if not normalize:
            return mu
        mean = torch.tensor(LATENT_MEAN, dtype=video.dtype, device=video.device).view(1, -1, 1, 1, 1)
        inv_std = 1.0 / torch.tensor(LATENT_STD, dtype=video.dtype, device=video.device).view(1, -1, 1, 1, 1)
        return (mu - mean) * inv_std
