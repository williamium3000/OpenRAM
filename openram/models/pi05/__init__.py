from openram.models.pi05.configuration_pi05 import Pi05Config
from openram.models.pi05.modeling_pi05 import Pi05Policy
from openram.models.pi05.processing_pi05 import Pi05Processor

config_class, policy_class, processor_class = Pi05Config, Pi05Policy, Pi05Processor

__all__ = ["Pi05Config", "Pi05Policy", "Pi05Processor"]
