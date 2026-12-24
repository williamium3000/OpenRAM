# Copied from FastWAM (github.com/yuantianyuan01/FastWAM @7faa711, MIT): src/fastwam/models/wan22/wan_video_vae.py
# Trimmed to the Wan2.2 VAE path FastWAM uses (`vae.model.encode(video, vae.scale)`, non-tiled `vae.decode`):
# dropped the Wan2.1 VAE, tiled encode/decode, the DiffSynth wrapper and its `model.` key prefix (so the converted
# safetensors load strictly as-is), the never-taken no-cache branches, init helpers, dropout and unused options.
# einops is replaced by the equivalent reshape/permute; the chunk feature cache is a local list instead of module state.
"""Wan2.2 video VAE: video [B, 3, 1+4k, H, W] in [-1, 1] <-> normalized latents [B, 48, 1+k, H/16, W/16].

Weights: `DiffSynth-Studio/Wan-Series-Converted-Safetensors/Wan2.2_VAE.safetensors` (no key conversion needed).
Encoding is causal: the first frame is encoded alone, then chunks of 4 frames, each conv carrying the last frames of
the previous chunk in a feature cache. Decoding goes one latent frame at a time the same way.
"""

import torch
import torch.nn.functional as F
from torch import nn

CACHE_T = 2
LATENT_MEAN = [
    -0.2289, -0.0052, -0.1323, -0.2339, -0.2799, 0.0174, 0.1838, 0.1557,
    -0.1382, 0.0542, 0.2813, 0.0891, 0.1570, -0.0098, 0.0375, -0.1825,
    -0.2246, -0.1207, -0.0698, 0.5109, 0.2665, -0.2108, -0.2158, 0.2502,
    -0.2055, -0.0322, 0.1109, 0.1567, -0.0729, 0.0899, -0.2799, -0.1230,
    -0.0313, -0.1649, 0.0117, 0.0723, -0.2839, -0.2083, -0.0520, 0.3748,
    0.0152, 0.1957, 0.1433, -0.2944, 0.3573, -0.0548, -0.1681, -0.0667,
]  # fmt: skip
LATENT_STD = [
    0.4765, 1.0364, 0.4514, 1.1677, 0.5313, 0.4990, 0.4818, 0.5013,
    0.8158, 1.0344, 0.5894, 1.0901, 0.6885, 0.6165, 0.8454, 0.4978,
    0.5759, 0.3523, 0.7135, 0.6804, 0.5833, 1.4146, 0.8986, 0.5659,
    0.7069, 0.5338, 0.4889, 0.4917, 0.4069, 0.4999, 0.6866, 0.4093,
    0.5709, 0.6065, 0.6415, 0.4944, 0.5726, 1.2042, 0.5458, 1.6887,
    0.3971, 1.0600, 0.3943, 0.5537, 0.5444, 0.4089, 0.7468, 0.7744,
]  # fmt: skip


def _to_frames(x):  # b c t h w -> (b t) c h w
    b, c, t, h, w = x.shape
    return x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)


def _from_frames(x, t):  # (b t) c h w -> b c t h w
    bt, c, h, w = x.shape
    return x.reshape(bt // t, t, c, h, w).permute(0, 2, 1, 3, 4)


def _patchify(x):  # b c t (h q) (w r) -> b (c r q) t h w, q = r = 2
    b, c, t, h, w = x.shape
    x = x.reshape(b, c, t, h // 2, 2, w // 2, 2)
    return x.permute(0, 1, 6, 4, 2, 3, 5).reshape(b, c * 4, t, h // 2, w // 2)


def _unpatchify(x):  # b (c r q) t h w -> b c t (h q) (w r), q = r = 2
    b, c4, t, h, w = x.shape
    x = x.reshape(b, c4 // 4, 2, 2, t, h, w)
    return x.permute(0, 1, 4, 5, 3, 6, 2).reshape(b, c4 // 4, t, h * 2, w * 2)


class CausalConv3d(nn.Conv3d):
    """Conv3d padded only on the past side in time; `cache_x` (previous chunk's last frames) replaces that padding."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        p = self.padding
        self._padding = [p[2], p[2], p[1], p[1], 2 * p[0], 0]
        self.padding = (0, 0, 0)

    def forward(self, input, cache_x=None):
        padding = list(self._padding)
        if cache_x is not None:
            input = torch.cat([cache_x, input], dim=2)
            padding[4] -= cache_x.shape[2]
        return super().forward(F.pad(input, padding))


def _cached_conv(conv, x, feat_cache, feat_idx):
    """Apply `conv` to one chunk with its cache slot `feat_cache[feat_idx[0]]`, then store this chunk's tail there."""
    idx = feat_idx[0]
    cache_x = x[:, :, -CACHE_T:].clone()
    if cache_x.shape[2] < 2 and feat_cache[idx] is not None:  # one-frame chunk: keep the previous chunk's last frame
        cache_x = torch.cat([feat_cache[idx][:, :, -1:], cache_x], dim=2)
    x = conv(x, feat_cache[idx])
    feat_cache[idx] = cache_x
    feat_idx[0] += 1
    return x


class RMSNorm(nn.Module):
    def __init__(self, dim, images=True):
        super().__init__()
        self.scale = dim**0.5
        self.gamma = nn.Parameter(torch.ones(dim, *((1, 1) if images else (1, 1, 1))))

    def forward(self, x):
        return F.normalize(x, dim=1) * self.scale * self.gamma


class Upsample(nn.Upsample):
    def forward(self, input):  # nearest-exact in float32 (bf16 support)
        return super().forward(input.float()).type_as(input)


class Resample(nn.Module):
    def __init__(self, dim, mode):
        super().__init__()
        self.mode = mode
        if mode.startswith("upsample"):
            self.resample = nn.Sequential(
                Upsample(scale_factor=(2.0, 2.0), mode="nearest-exact"), nn.Conv2d(dim, dim, 3, padding=1)
            )
        else:
            self.resample = nn.Sequential(nn.ZeroPad2d((0, 1, 0, 1)), nn.Conv2d(dim, dim, 3, stride=(2, 2)))
        if mode == "upsample3d":
            self.time_conv = CausalConv3d(dim, dim * 2, (3, 1, 1), padding=(1, 0, 0))
        elif mode == "downsample3d":
            self.time_conv = CausalConv3d(dim, dim, (3, 1, 1), stride=(2, 1, 1), padding=(0, 0, 0))

    def forward(self, x, feat_cache, feat_idx):
        b, c, t, h, w = x.shape
        if self.mode == "upsample3d":
            idx = feat_idx[0]
            prev = feat_cache[idx]
            if prev is None:  # first chunk: no temporal upsampling
                feat_cache[idx] = "Rep"
            else:
                first = isinstance(prev, str)  # previous chunk was the first one
                cache_x = x[:, :, -CACHE_T:].clone()
                if cache_x.shape[2] < 2:
                    cache_x = torch.cat([torch.zeros_like(cache_x) if first else prev[:, :, -1:], cache_x], dim=2)
                x = self.time_conv(x, None if first else prev)
                feat_cache[idx] = cache_x
                x = x.reshape(b, 2, c, t, h, w)
                x = torch.stack((x[:, 0], x[:, 1]), 3).reshape(b, c, t * 2, h, w)
            feat_idx[0] += 1
        t = x.shape[2]
        x = _from_frames(self.resample(_to_frames(x)), t)
        if self.mode == "downsample3d":
            idx = feat_idx[0]
            cache_x = x[:, :, -1:].clone()
            if feat_cache[idx] is not None:  # the first chunk is passed through without temporal downsampling
                x = self.time_conv(torch.cat([feat_cache[idx][:, :, -1:], x], 2))
            feat_cache[idx] = cache_x
            feat_idx[0] += 1
        return x


class ResidualBlock(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.residual = nn.Sequential(
            RMSNorm(in_dim, images=False),
            nn.SiLU(),
            CausalConv3d(in_dim, out_dim, 3, padding=1),
            RMSNorm(out_dim, images=False),
            nn.SiLU(),
            nn.Identity(),  # dropout(0.0) in the reference; keeps the checkpoint's module indices
            CausalConv3d(out_dim, out_dim, 3, padding=1),
        )
        self.shortcut = CausalConv3d(in_dim, out_dim, 1) if in_dim != out_dim else nn.Identity()

    def forward(self, x, feat_cache, feat_idx):
        h = self.shortcut(x)
        for layer in self.residual:
            x = _cached_conv(layer, x, feat_cache, feat_idx) if isinstance(layer, CausalConv3d) else layer(x)
        return x + h


class AttentionBlock(nn.Module):
    """Single-head self-attention over the pixels of each frame."""

    def __init__(self, dim):
        super().__init__()
        self.norm = RMSNorm(dim)
        self.to_qkv = nn.Conv2d(dim, dim * 3, 1)
        self.proj = nn.Conv2d(dim, dim, 1)

    def forward(self, x):
        identity = x
        b, c, t, h, w = x.shape
        x = self.norm(_to_frames(x))
        q, k, v = self.to_qkv(x).reshape(b * t, 1, c * 3, -1).permute(0, 1, 3, 2).contiguous().chunk(3, dim=-1)
        x = F.scaled_dot_product_attention(q, k, v)
        x = x.squeeze(1).permute(0, 2, 1).reshape(b * t, c, h, w)
        return _from_frames(self.proj(x), t) + identity


class AvgDown3D(nn.Module):
    """Parameter-free shortcut: space/time-to-channel then average channel groups."""

    def __init__(self, in_channels, out_channels, factor_t, factor_s):
        super().__init__()
        self.out_channels = out_channels
        self.factor_t = factor_t
        self.factor_s = factor_s
        self.factor = factor_t * factor_s * factor_s
        self.group_size = in_channels * self.factor // out_channels

    def forward(self, x):
        pad_t = (self.factor_t - x.shape[2] % self.factor_t) % self.factor_t
        x = F.pad(x, (0, 0, 0, 0, pad_t, 0))
        B, C, T, H, W = x.shape
        ft, fs = self.factor_t, self.factor_s
        x = x.view(B, C, T // ft, ft, H // fs, fs, W // fs, fs)
        x = x.permute(0, 1, 3, 5, 7, 2, 4, 6).contiguous()
        x = x.view(B, C * self.factor, T // ft, H // fs, W // fs)
        x = x.view(B, self.out_channels, self.group_size, T // ft, H // fs, W // fs)
        return x.mean(dim=2)


class DupUp3D(nn.Module):
    """Parameter-free shortcut: repeat channels then channel-to-space/time."""

    def __init__(self, in_channels, out_channels, factor_t, factor_s):
        super().__init__()
        self.out_channels = out_channels
        self.factor_t = factor_t
        self.factor_s = factor_s
        self.repeats = out_channels * factor_t * factor_s * factor_s // in_channels

    def forward(self, x, first_chunk):
        ft, fs = self.factor_t, self.factor_s
        x = x.repeat_interleave(self.repeats, dim=1)
        x = x.view(x.size(0), self.out_channels, ft, fs, fs, x.size(2), x.size(3), x.size(4))
        x = x.permute(0, 1, 5, 2, 6, 3, 7, 4).contiguous()
        x = x.view(x.size(0), self.out_channels, x.size(2) * ft, x.size(4) * fs, x.size(6) * fs)
        if first_chunk:
            x = x[:, :, ft - 1 :]
        return x


class DownResidualBlock(nn.Module):
    def __init__(self, in_dim, out_dim, num_res_blocks, temporal, spatial):
        super().__init__()
        self.avg_shortcut = AvgDown3D(in_dim, out_dim, factor_t=2 if temporal else 1, factor_s=2 if spatial else 1)
        blocks: list[nn.Module] = [
            ResidualBlock(in_dim if i == 0 else out_dim, out_dim) for i in range(num_res_blocks)
        ]
        if spatial:
            blocks.append(Resample(out_dim, "downsample3d" if temporal else "downsample2d"))
        self.downsamples = nn.Sequential(*blocks)

    def forward(self, x, feat_cache, feat_idx):
        x_in = x
        for module in self.downsamples:
            x = module(x, feat_cache, feat_idx)
        return x + self.avg_shortcut(x_in)


class UpResidualBlock(nn.Module):
    def __init__(self, in_dim, out_dim, num_res_blocks, temporal, spatial):
        super().__init__()
        self.avg_shortcut = DupUp3D(in_dim, out_dim, factor_t=2 if temporal else 1, factor_s=2) if spatial else None
        blocks: list[nn.Module] = [
            ResidualBlock(in_dim if i == 0 else out_dim, out_dim) for i in range(num_res_blocks)
        ]
        if spatial:
            blocks.append(Resample(out_dim, "upsample3d" if temporal else "upsample2d"))
        self.upsamples = nn.Sequential(*blocks)

    def forward(self, x, feat_cache, feat_idx, first_chunk):
        x_main = x
        for module in self.upsamples:
            x_main = module(x_main, feat_cache, feat_idx)
        if self.avg_shortcut is not None:
            x_main = x_main + self.avg_shortcut(x, first_chunk)
        return x_main


class Encoder3d(nn.Module):
    def __init__(self, dim, z_dim):
        super().__init__()
        dims = [dim * u for u in (1, 1, 2, 4, 4)]
        temporal = (False, True, True, False)
        self.conv1 = CausalConv3d(12, dims[0], 3, padding=1)
        self.downsamples = nn.Sequential(
            *(DownResidualBlock(dims[i], dims[i + 1], 2, temporal[i], spatial=i != 3) for i in range(4))
        )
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


class Decoder3d(nn.Module):
    def __init__(self, dim, z_dim):
        super().__init__()
        dims = [dim * u for u in (4, 4, 4, 2, 1)]
        temporal = (True, True, False, False)
        self.conv1 = CausalConv3d(z_dim, dims[0], 3, padding=1)
        d = dims[0]
        self.middle = nn.Sequential(ResidualBlock(d, d), AttentionBlock(d), ResidualBlock(d, d))
        self.upsamples = nn.Sequential(
            *(UpResidualBlock(dims[i], dims[i + 1], 3, temporal[i], spatial=i != 3) for i in range(4))
        )
        self.head = nn.Sequential(RMSNorm(dims[-1], images=False), nn.SiLU(), CausalConv3d(dims[-1], 12, 3, padding=1))

    def forward(self, x, feat_cache, feat_idx, first_chunk):
        x = _cached_conv(self.conv1, x, feat_cache, feat_idx)
        for layer in self.middle:
            x = layer(x, feat_cache, feat_idx) if isinstance(layer, ResidualBlock) else layer(x)
        for layer in self.upsamples:
            x = layer(x, feat_cache, feat_idx, first_chunk)
        return _cached_conv(self.head[2], self.head[1](self.head[0](x)), feat_cache, feat_idx)


def _num_causal_convs(module):  # upper bound on the feature-cache slots one chunk uses
    return sum(isinstance(m, CausalConv3d) for m in module.modules())


class WanVAE(nn.Module):
    """Wan2.2 VAE (TI2V-5B). Frozen; run it in eval mode under `torch.no_grad()`."""

    z_dim = 48
    temporal_downsample_factor = 4
    spatial_downsample_factor = 16

    def __init__(self, dim=160, dec_dim=256):
        super().__init__()
        self.encoder = Encoder3d(dim, self.z_dim * 2)
        self.conv1 = CausalConv3d(self.z_dim * 2, self.z_dim * 2, 1)
        self.conv2 = CausalConv3d(self.z_dim, self.z_dim, 1)
        self.decoder = Decoder3d(dec_dim, self.z_dim)
        # Not in the checkpoint; float32 here and cast by `.to(dtype)`, as in the reference.
        shape = (1, self.z_dim, 1, 1, 1)
        self.register_buffer("mean", torch.tensor(LATENT_MEAN).view(shape), persistent=False)
        self.register_buffer("inv_std", torch.tensor(LATENT_STD).reciprocal().view(shape), persistent=False)

    def encode(self, video, sample=False, generator=None, normalize=True):
        """[B, 3, 1+4k, H, W] in [-1, 1] -> latents [B, 48, 1+k, H/16, W/16] (`normalize`: by LATENT_MEAN / STD): the
        posterior mean, or with `sample` a draw from the posterior as diffusers' `latent_dist.sample()` (mean +
        exp(logvar / 2) * N(0, 1), the noise drawn in the latents' dtype from `generator`, else from the default
        generator of the latents' device)."""
        if video.shape[2] % 4 != 1:  # the reference silently drops the trailing frames
            raise ValueError(f"Number of frames must be 1 + 4k, got {video.shape[2]}.")
        x = _patchify(video)
        feat_cache = [None] * _num_causal_convs(self.encoder)
        chunks = [x[:, :, :1]] + [x[:, :, 1 + 4 * i : 5 + 4 * i] for i in range(x.shape[2] // 4)]
        out = torch.cat([self.encoder(chunk, feat_cache, [0]) for chunk in chunks], 2)
        mu, logvar = self.conv1(out).chunk(2, dim=1)
        if sample:
            std = torch.exp(0.5 * torch.clamp(logvar, -30.0, 20.0))
            device = mu.device if generator is None else generator.device
            mu = mu + std * torch.randn(mu.shape, generator=generator, device=device, dtype=mu.dtype).to(mu.device)
        return (mu - self.mean.to(mu.dtype)) * self.inv_std.to(mu.dtype) if normalize else mu

    def decode(self, latents):
        """Normalized latents [B, 48, T, h, w] -> video [B, 3, 1+4(T-1), 16h, 16w] clamped to [-1, 1]."""
        z = latents / self.inv_std.to(latents.dtype) + self.mean.to(latents.dtype)
        x = self.conv2(z)
        feat_cache = [None] * _num_causal_convs(self.decoder)
        frames = [self.decoder(x[:, :, i : i + 1], feat_cache, [0], first_chunk=i == 0) for i in range(x.shape[2])]
        return _unpatchify(torch.cat(frames, 2)).clamp_(-1, 1)
