"""Auto classes: dispatch on `model_type` (plan §4.9).

`model_type` is the name of the package `actionkit.models.<model_type>`, which exports `config_class`,
`policy_class` and `processor_class`. Models living outside the repo call `register`.
"""

from __future__ import annotations

import importlib
import importlib.util
from pathlib import Path
from typing import Any

from actionkit.configuration_utils import PolicyConfig, load_config_dict
from actionkit.modeling_utils import PreTrainedPolicy
from actionkit.processing_utils import PolicyProcessor

_REGISTERED: dict[str, tuple[type[PolicyConfig], type[PreTrainedPolicy], type[PolicyProcessor]]] = {}


def register(
    config_class: type[PolicyConfig], policy_class: type[PreTrainedPolicy], processor_class: type[PolicyProcessor]
) -> None:
    _REGISTERED[config_class.model_type] = (config_class, policy_class, processor_class)


def model_classes(model_type: str) -> tuple[type[PolicyConfig], type[PreTrainedPolicy], type[PolicyProcessor]]:
    if model_type in _REGISTERED:
        return _REGISTERED[model_type]
    name = f"actionkit.models.{model_type}"
    if model_type in ("auto", "backbone") or importlib.util.find_spec(name) is None:
        raise ValueError(f"unknown model_type {model_type!r}")
    module = importlib.import_module(name)  # import errors inside the package propagate
    return module.config_class, module.policy_class, module.processor_class


class AutoConfig:
    @staticmethod
    def from_pretrained(path: str | Path) -> PolicyConfig:
        data = load_config_dict(path)
        return model_classes(data["model_type"])[0].from_dict(data)


class AutoPolicy:
    @staticmethod
    def from_config(config: PolicyConfig) -> PreTrainedPolicy:
        return model_classes(config.model_type)[1](config)

    @staticmethod
    def from_pretrained(path: str | Path, **kwargs: Any) -> PreTrainedPolicy:
        return model_classes(load_config_dict(path)["model_type"])[1].from_pretrained(path, **kwargs)


class AutoProcessor:
    @staticmethod
    def from_pretrained(path: str | Path) -> PolicyProcessor:
        return model_classes(load_config_dict(path)["model_type"])[2].from_pretrained(path)
