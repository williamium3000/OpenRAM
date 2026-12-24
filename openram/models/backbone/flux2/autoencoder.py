# Copied from black-forest-labs/flux2 @50fe516 (Apache-2.0): src/flux2/autoencoder.py
# Trimmed: the unused `resolution` bookkeeping and the always-empty per-level `attn` lists (no weights); the anonymous
# `nn.Module()` containers became the typed `Mid` / `Level` modules (same keys); einops replaced by torch ops.
"""FLUX.2 AE: image [B, 3, H, W] in [-1, 1] <-> normalized latents [B, 4 z, H / 16, W / 16].

Encoding takes the posterior mean, patchifies 2x2 and applies a frozen BatchNorm (running stats from the checkpoint).
Weights: `black-forest-labs/FLUX.2-dev/ae.safetensors` (keys as-is).
"""

from __future__ import annotations

import dataclasses

import torch
from torch import Tensor, nn


@dataclasses.dataclass(frozen=True, kw_only=True)
class AutoEncoderConfig:
    """Defaults are the FLUX.2-dev AE."""

    ch: int = 128
    out_ch: int = 3
    ch_mult: tuple[int, ...] = (1, 2, 4, 4)
    num_res_blocks: int = 2
    z_channels: int = 32


def swish(x: Tensor) -> Tensor:
    return x * torch.sigmoid(x)


class AttnBlock(nn.Module):
    def __init__(self, in_channels: int):
        super().__init__()
        self.norm = nn.GroupNorm(num_groups=32, num_channels=in_channels, eps=1e-6, affine=True)
        self.q = nn.Conv2d(in_channels, in_channels, kernel_size=1)
        self.k = nn.Conv2d(in_channels, in_channels, kernel_size=1)
        self.v = nn.Conv2d(in_channels, in_channels, kernel_size=1)
        self.proj_out = nn.Conv2d(in_channels, in_channels, kernel_size=1)

    def attention(self, h_: Tensor) -> Tensor:
        h_ = self.norm(h_)
        q, k, v = self.q(h_), self.k(h_), self.v(h_)
        b, c, h, w = q.shape
        # b c h w -> b 1 (h w) c and back, op for op as einops does: the strides (also of size-1 dims) pick the
        # conv kernel of `proj_out`, so other equivalent reshapes change bits
        q, k, v = (t.permute(0, 2, 3, 1).reshape(b, 1, h * w, c).contiguous() for t in (q, k, v))
        h_ = nn.functional.scaled_dot_product_attention(q, k, v)
        return h_.reshape(b, h, w, c).permute(0, 3, 1, 2)

    def forward(self, x: Tensor) -> Tensor:
        return x + self.proj_out(self.attention(x))


class ResnetBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.norm1 = nn.GroupNorm(num_groups=32, num_channels=in_channels, eps=1e-6, affine=True)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self.norm2 = nn.GroupNorm(num_groups=32, num_channels=out_channels, eps=1e-6, affine=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1)
        if self.in_channels != self.out_channels:
            self.nin_shortcut = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        h = self.conv1(swish(self.norm1(x)))
        h = self.conv2(swish(self.norm2(h)))
        if self.in_channels != self.out_channels:
            x = self.nin_shortcut(x)
        return x + h


class Downsample(nn.Module):
    def __init__(self, in_channels: int):
        super().__init__()
        # no asymmetric padding in torch conv, must do it ourselves
        self.conv = nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=2, padding=0)

    def forward(self, x: Tensor):
        return self.conv(nn.functional.pad(x, (0, 1, 0, 1), mode="constant", value=0))


class Upsample(nn.Module):
    def __init__(self, in_channels: int):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=1, padding=1)

    def forward(self, x: Tensor):
        return self.conv(nn.functional.interpolate(x, scale_factor=2.0, mode="nearest"))


class Mid(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.block_1 = ResnetBlock(in_channels=ch, out_channels=ch)
        self.attn_1 = AttnBlock(ch)
        self.block_2 = ResnetBlock(in_channels=ch, out_channels=ch)

    def forward(self, h: Tensor) -> Tensor:
        return self.block_2(self.attn_1(self.block_1(h)))


class Level(nn.Module):
    """One resolution level: ResNet blocks, then an optional 2x `downsample` (encoder) or `upsample` (decoder)."""

    def __init__(
        self, blocks: list[ResnetBlock], downsample: Downsample | None = None, upsample: Upsample | None = None
    ):
        super().__init__()
        self.block = nn.ModuleList(blocks)
        self.downsample = downsample
        self.upsample = upsample

    def forward(self, h: Tensor) -> Tensor:
        for block in self.block:
            h = block(h)
        if self.downsample is not None:
            h = self.downsample(h)
        if self.upsample is not None:
            h = self.upsample(h)
        return h


class Encoder(nn.Module):
    def __init__(self, ch: int, ch_mult: tuple[int, ...], num_res_blocks: int, z_channels: int):
        super().__init__()
        self.quant_conv = torch.nn.Conv2d(2 * z_channels, 2 * z_channels, 1)
        self.conv_in = nn.Conv2d(3, ch, kernel_size=3, stride=1, padding=1)
        in_ch_mult = (1, *ch_mult)
        self.down = nn.ModuleList()
        for i_level, mult in enumerate(ch_mult):
            block_in, block_out = ch * in_ch_mult[i_level], ch * mult
            blocks = [ResnetBlock(block_in if i == 0 else block_out, block_out) for i in range(num_res_blocks)]
            last = i_level == len(ch_mult) - 1
            self.down.append(Level(blocks, downsample=None if last else Downsample(block_out)))
        block_in = ch * ch_mult[-1]
        self.mid = Mid(block_in)
        self.norm_out = nn.GroupNorm(num_groups=32, num_channels=block_in, eps=1e-6, affine=True)
        self.conv_out = nn.Conv2d(block_in, 2 * z_channels, kernel_size=3, stride=1, padding=1)

    def forward(self, x: Tensor) -> Tensor:
        h = self.conv_in(x)
        for down in self.down:
            h = down(h)
        h = self.conv_out(swish(self.norm_out(self.mid(h))))
        return self.quant_conv(h)


class Decoder(nn.Module):
    def __init__(self, ch: int, out_ch: int, ch_mult: tuple[int, ...], num_res_blocks: int, z_channels: int):
        super().__init__()
        self.post_quant_conv = torch.nn.Conv2d(z_channels, z_channels, 1)
        block_in = ch * ch_mult[-1]
        self.conv_in = nn.Conv2d(z_channels, block_in, kernel_size=3, stride=1, padding=1)
        self.mid = Mid(block_in)
        self.up = nn.ModuleList()
        for i_level in reversed(range(len(ch_mult))):
            block_out = ch * ch_mult[i_level]
            blocks = [ResnetBlock(block_in if i == 0 else block_out, block_out) for i in range(num_res_blocks + 1)]
            block_in = block_out
            self.up.insert(0, Level(blocks, upsample=Upsample(block_out) if i_level != 0 else None))  # prepend
        self.norm_out = nn.GroupNorm(num_groups=32, num_channels=block_in, eps=1e-6, affine=True)
        self.conv_out = nn.Conv2d(block_in, out_ch, kernel_size=3, stride=1, padding=1)

    def forward(self, z: Tensor) -> Tensor:
        z = self.post_quant_conv(z)
        upscale_dtype = next(self.up.parameters()).dtype
        h = self.mid(self.conv_in(z)).to(upscale_dtype)
        for i_level in reversed(range(len(self.up))):
            h = self.up[i_level](h)
        return self.conv_out(swish(self.norm_out(h)))


class AutoEncoder(nn.Module):
    def __init__(self, config: AutoEncoderConfig):
        super().__init__()
        c = config
        self.encoder = Encoder(c.ch, c.ch_mult, c.num_res_blocks, c.z_channels)
        self.decoder = Decoder(c.ch, c.out_ch, c.ch_mult, c.num_res_blocks, c.z_channels)
        self.bn_eps = 1e-4
        self.bn = torch.nn.BatchNorm2d(4 * c.z_channels, eps=self.bn_eps, momentum=0.1, affine=False)

    def normalize(self, z):
        self.bn.eval()
        return self.bn(z)

    def inv_normalize(self, z):
        self.bn.eval()
        mean, var = self.bn.running_mean, self.bn.running_var
        assert mean is not None and var is not None
        s = torch.sqrt(var.view(1, -1, 1, 1) + self.bn_eps)
        m = mean.view(1, -1, 1, 1)
        return z * s + m

    def encode(self, x: Tensor) -> Tensor:
        mean = torch.chunk(self.encoder(x), 2, dim=1)[0]
        b, c, h, w = mean.shape  # ... c (i pi) (j pj) -> ... (c pi pj) i j
        z = mean.reshape(b, c, h // 2, 2, w // 2, 2).permute(0, 1, 3, 5, 2, 4).reshape(b, c * 4, h // 2, w // 2)
        return self.normalize(z)

    def decode(self, z: Tensor) -> Tensor:
        z = self.inv_normalize(z)
        b, c4, i, j = z.shape  # ... (c pi pj) i j -> ... c (i pi) (j pj)
        z = z.reshape(b, c4 // 4, 2, 2, i, j).permute(0, 1, 4, 2, 5, 3).reshape(b, c4 // 4, i * 2, j * 2)
        return self.decoder(z)
