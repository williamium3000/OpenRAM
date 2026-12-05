# Ported from DreamZero (github.com/dreamzero0/dreamzero @ab790c1, Apache-2.0):
# groot/vla/model/dreamzero/modules/{wan_video_vae.py, wan_video_image_encoder.py} (DiffSynth / Wan2.1 code).
# Only what DreamZero runs: the Wan2.1 VAE *encoder* (non-tiled, its `VideoVAE_.encode`) and the CLIP ViT-H/14 vision
# tower up to its 31st block (`WanImageEncoder.encode_image`). Dropout (p = 0), init and the text tower are dropped.
"""Frozen Wan2.1-I2V encoders: the video VAE encoder and the open-clip XLM-RoBERTa ViT-H/14 image encoder.

Weights: the DreamZero checkpoint's `action_head.vae.model.{encoder,conv1}.*` and
`action_head.image_encoder.model.visual.*` (= Wan2.1-I2V-14B-480P's `Wan2.1_VAE.pth` / CLIP `.pth`).
"""

from __future__ import annotations

import itertools

import torch
import torch.nn.functional as F
from torch import nn

CACHE_T = 2
LATENT_MEAN = [
    -0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508,
    0.4134, -0.0715, 0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921,
]  # fmt: skip
LATENT_STD = [
    2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743,
    3.2687, 2.1526, 2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.9160,
]  # fmt: skip


# ---- VAE encoder ------------------------------------------------------------------------------------------------------
class CausalConv3d(nn.Conv3d):
    """Conv3d padded only on the past side in time; `cache_x` (the previous chunk's last frames) replaces that pad."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        p = tuple(int(v) for v in self.padding)
        self._padding = (p[2], p[2], p[1], p[1], 2 * p[0], 0)
        self.padding = (0, 0, 0)

    def forward(self, x, cache_x=None):
        padding = list(self._padding)
        if cache_x is not None and self._padding[4] > 0:
            x = torch.cat([cache_x, x], dim=2)
            padding[4] -= cache_x.shape[2]
        return super().forward(F.pad(x, padding))


def _cached(conv, x, feat_cache, feat_idx):
    """Run `conv` on this chunk with its cache slot, then keep this chunk's last frames (2) in the slot."""
    idx = feat_idx[0]
    cache_x = x[:, :, -CACHE_T:].clone()
    if cache_x.shape[2] < 2 and feat_cache[idx] is not None:  # one-frame chunk: prepend the previous last frame
        cache_x = torch.cat([feat_cache[idx][:, :, -1].unsqueeze(2), cache_x], dim=2)
    x = conv(x, feat_cache[idx])
    feat_cache[idx] = cache_x
    feat_idx[0] += 1
    return x


class RMSNorm(nn.Module):
    def __init__(self, dim, images=True):
        super().__init__()
        self.scale = dim**0.5
        self.gamma = nn.Parameter(torch.ones((dim, 1, 1) if images else (dim, 1, 1, 1)))

    def forward(self, x):
        return F.normalize(x, dim=1) * self.scale * self.gamma


class Resample(nn.Module):
    """Spatial stride-2 downsample per frame; `temporal` adds a stride-2 causal time conv from the second chunk on."""

    def __init__(self, dim, temporal):
        super().__init__()
        self.temporal = temporal
        self.resample = nn.Sequential(nn.ZeroPad2d((0, 1, 0, 1)), nn.Conv2d(dim, dim, 3, stride=(2, 2)))
        if temporal:
            self.time_conv = CausalConv3d(dim, dim, (3, 1, 1), stride=(2, 1, 1), padding=(0, 0, 0))

    def forward(self, x, feat_cache, feat_idx):
        b, c, t, h, w = x.shape
        x = self.resample(x.transpose(1, 2).reshape(b * t, c, h, w))
        x = x.reshape(b, t, *x.shape[1:]).transpose(1, 2)
        if self.temporal:
            idx = feat_idx[0]
            if feat_cache[idx] is None:
                feat_cache[idx] = x.clone()
            else:
                cache_x = x[:, :, -1:].clone()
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
            nn.Identity(),
            CausalConv3d(out_dim, out_dim, 3, padding=1),
        )  # fmt: skip  (nn.Identity holds the reference's Dropout(0) slot so the parameter names match)
        self.shortcut = CausalConv3d(in_dim, out_dim, 1) if in_dim != out_dim else nn.Identity()

    def forward(self, x, feat_cache, feat_idx):
        h = self.shortcut(x)
        for layer in self.residual:
            x = _cached(layer, x, feat_cache, feat_idx) if isinstance(layer, CausalConv3d) else layer(x)
        return x + h


class AttentionBlock(nn.Module):
    """Single-head self-attention within each frame."""

    def __init__(self, dim):
        super().__init__()
        self.norm = RMSNorm(dim)
        self.to_qkv = nn.Conv2d(dim, dim * 3, 1)
        self.proj = nn.Conv2d(dim, dim, 1)

    def forward(self, x):
        identity = x
        b, c, t, h, w = x.shape
        x = self.norm(x.transpose(1, 2).reshape(b * t, c, h, w))
        q, k, v = self.to_qkv(x).reshape(b * t, 1, c * 3, -1).permute(0, 1, 3, 2).contiguous().chunk(3, dim=-1)
        x = F.scaled_dot_product_attention(q, k, v)
        x = self.proj(x.squeeze(1).permute(0, 2, 1).reshape(b * t, c, h, w))
        return x.reshape(b, t, c, h, w).transpose(1, 2) + identity


class Encoder3d(nn.Module):
    def __init__(self, dim, z_dim):
        super().__init__()
        dims = [dim * u for u in (1, 1, 2, 4, 4)]
        self.conv1 = CausalConv3d(3, dims[0], 3, padding=1)
        downsamples = []
        for i, (in_dim, out_dim) in enumerate(itertools.pairwise(dims)):
            for _ in range(2):
                downsamples.append(ResidualBlock(in_dim, out_dim))
                in_dim = out_dim
            if i != 3:
                downsamples.append(Resample(out_dim, temporal=i > 0))
        self.downsamples = nn.Sequential(*downsamples)
        self.middle = nn.Sequential(ResidualBlock(dims[-1], dims[-1]), AttentionBlock(dims[-1]),
                                    ResidualBlock(dims[-1], dims[-1]))  # fmt: skip
        self.head = nn.Sequential(RMSNorm(dims[-1], images=False), nn.SiLU(),
                                  CausalConv3d(dims[-1], z_dim, 3, padding=1))  # fmt: skip

    def forward(self, x, feat_cache):
        feat_idx = [0]
        x = _cached(self.conv1, x, feat_cache, feat_idx)
        for layer in self.downsamples:
            x = layer(x, feat_cache, feat_idx)
        for layer in self.middle:
            x = layer(x, feat_cache, feat_idx) if isinstance(layer, ResidualBlock) else layer(x)
        for layer in self.head:
            x = _cached(layer, x, feat_cache, feat_idx) if isinstance(layer, CausalConv3d) else layer(x)
        return x


class WanVAEEncoder(nn.Module):
    """Wan2.1 VAE encoder: video [B, 3, 1 + 4k, H, W] in [-1, 1] -> normalized latent means [B, 16, 1 + k, H/8, W/8].

    Causal: the first frame is encoded alone, then chunks of 4 frames, carrying a feature cache. Each sample is
    encoded on its own, as the reference's per-video loop."""

    def __init__(self, dim=96, z_dim=16):
        super().__init__()
        self.encoder = Encoder3d(dim, z_dim * 2)
        self.conv1 = CausalConv3d(z_dim * 2, z_dim * 2, 1)
        self.z_dim = z_dim
        self.num_cached = sum(isinstance(m, CausalConv3d) for m in self.encoder.modules())

    def encode_one(self, x, scale):
        """One video [1, 3, T, H, W] (`VideoVAE_.encode`; the reference torch.compiles this function)."""
        feat_cache = [None] * self.num_cached
        out = self.encoder(x[:, :, :1], feat_cache)
        for i in range(1, 1 + (x.shape[2] - 1) // 4):
            out = torch.cat([out, self.encoder(x[:, :, 1 + 4 * (i - 1) : 1 + 4 * i], feat_cache)], dim=2)
        mu = self.conv1(out).chunk(2, dim=1)[0]
        mean, inv_std = (t.to(dtype=mu.dtype, device=mu.device) for t in scale)
        return (mu - mean.view(1, self.z_dim, 1, 1, 1)) * inv_std.view(1, self.z_dim, 1, 1, 1)

    def forward(self, videos):
        # The reference keeps mean / std as float32 CUDA tensors (not buffers), cast to the latent dtype when used.
        mean = torch.tensor(LATENT_MEAN, device=videos.device)
        scale = [mean, 1.0 / torch.tensor(LATENT_STD, device=videos.device)]
        return torch.stack([self.encode_one(v.unsqueeze(0), scale).clone().squeeze(0) for v in videos])


# ---- CLIP ViT-H/14 vision tower ---------------------------------------------------------------------------------------
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


class LayerNorm(nn.LayerNorm):
    def forward(self, x):
        return super().forward(x).type_as(x)


class CLIPAttention(nn.Module):
    def __init__(self, dim, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.to_qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        b, s, _ = x.shape
        q, k, v = (t.view(b, s, self.num_heads, -1).transpose(1, 2) for t in self.to_qkv(x).chunk(3, dim=-1))
        x = F.scaled_dot_product_attention(q, k, v)
        return self.proj(x.transpose(1, 2).reshape(b, s, -1))


class CLIPBlock(nn.Module):
    def __init__(self, dim, num_heads, eps=1e-5):
        super().__init__()
        self.norm1 = LayerNorm(dim, eps=eps)
        self.attn = CLIPAttention(dim, num_heads)
        self.norm2 = LayerNorm(dim, eps=eps)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * 4), nn.GELU(), nn.Linear(dim * 4, dim))

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class CLIPVisionEncoder(nn.Module):
    """open-clip XLM-RoBERTa ViT-H/14 vision tower, as `WanImageEncoder.encode_image`: `forward(preprocess(images))`
    -> tokens [B, 257, 1280] after block 31 of 32 (the last block, post norm and head are loaded but unused)."""

    def __init__(self, dim=1280, num_heads=16, num_layers=32, image_size=224, patch_size=14):
        super().__init__()
        self.image_size = image_size
        self.patch_embedding = nn.Conv2d(3, dim, kernel_size=patch_size, stride=patch_size, bias=False)
        self.cls_embedding = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embedding = nn.Parameter(torch.zeros(1, (image_size // patch_size) ** 2 + 1, dim))
        self.pre_norm = LayerNorm(dim)
        self.transformer = nn.Sequential(*[CLIPBlock(dim, num_heads) for _ in range(num_layers)])
        self.post_norm = LayerNorm(dim)
        self.head = nn.Parameter(torch.zeros(dim, 1024))

    def preprocess(self, images):
        """[B, 3, H, W] in [-1, 1] -> bicubic 224 x 224, CLIP-normalized (torchvision `Normalize`: mean / std in the
        images' dtype), in the weights' dtype."""
        size = (self.image_size,) * 2
        x = torch.cat([F.interpolate(u, size=size, mode="bicubic", align_corners=False) for u in images.split(1)])
        x = x.mul_(0.5).add_(0.5)
        mean = torch.as_tensor(CLIP_MEAN, dtype=x.dtype, device=x.device).view(-1, 1, 1)
        std = torch.as_tensor(CLIP_STD, dtype=x.dtype, device=x.device).view(-1, 1, 1)
        return x.clone().sub_(mean).div_(std).to(self.patch_embedding.weight.dtype)

    def forward(self, x):
        """Preprocessed images -> tokens (`VisionTransformer.forward(use_31_block=True)`, compiled in the reference)."""
        x = self.patch_embedding(x).flatten(2).permute(0, 2, 1)
        x = torch.cat([self.cls_embedding.expand(x.shape[0], -1, -1).to(dtype=x.dtype), x], dim=1)
        x = self.pre_norm(x + self.pos_embedding.to(dtype=x.dtype))
        return self.transformer[:-1](x)
