from openram.models.fast_wam.configuration_fast_wam import FastWAMConfig
from openram.models.fast_wam.modeling_fast_wam import FastWAMPolicy
from openram.models.fast_wam.processing_fast_wam import FastWAMProcessor

config_class, policy_class, processor_class = FastWAMConfig, FastWAMPolicy, FastWAMProcessor

__all__ = ["FastWAMConfig", "FastWAMPolicy", "FastWAMProcessor"]
