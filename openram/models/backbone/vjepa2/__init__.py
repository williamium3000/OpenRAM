"""V-JEPA 2 (transformers 4.57 port): the frozen video encoder the JEPA line builds on, and its weights loader."""

from openram.models.backbone.vjepa2.configuration_vjepa2 import VJEPA2Config
from openram.models.backbone.vjepa2.modeling_vjepa2 import VJEPA2Encoder, load_vjepa2

__all__ = ["VJEPA2Config", "VJEPA2Encoder", "load_vjepa2"]
