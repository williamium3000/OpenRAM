from actionkit.models.image_wam.configuration_image_wam import ImageWAMConfig
from actionkit.models.image_wam.modeling_image_wam import ImageWAMPolicy
from actionkit.models.image_wam.processing_image_wam import ImageWAMProcessor

config_class, policy_class, processor_class = ImageWAMConfig, ImageWAMPolicy, ImageWAMProcessor

__all__ = ["ImageWAMConfig", "ImageWAMPolicy", "ImageWAMProcessor"]
