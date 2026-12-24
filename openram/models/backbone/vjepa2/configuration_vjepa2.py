"""V-JEPA 2 encoder config. Defaults are `facebook/vjepa2-vitl-fpc64-256` (config.json), the frozen target / context
encoder of the JEPA line (VLA-JEPA; later V-JEPA Policy / JEPA-WAM at ViT-L 384). `frames_per_clip` only sizes the
pretraining grid, never the forward: positions come from the token index."""

from __future__ import annotations

import dataclasses


@dataclasses.dataclass(frozen=True, kw_only=True)
class VJEPA2Config:
    hidden_size: int = 1024
    num_layers: int = 24
    num_heads: int = 16
    mlp_ratio: int = 4
    patch_size: int = 16
    tubelet_size: int = 2  # frames per temporal patch (the Conv3d kernel's depth)
    crop_size: int = 256
    layer_norm_eps: float = 1e-6
