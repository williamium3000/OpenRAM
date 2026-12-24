from openram.models.dreamzero.configuration_dreamzero import DreamZeroConfig
from openram.models.dreamzero.modeling_dreamzero import DreamZeroPolicy
from openram.models.dreamzero.processing_dreamzero import DreamZeroProcessor

config_class, policy_class, processor_class = DreamZeroConfig, DreamZeroPolicy, DreamZeroProcessor

__all__ = ["DreamZeroConfig", "DreamZeroPolicy", "DreamZeroProcessor"]
