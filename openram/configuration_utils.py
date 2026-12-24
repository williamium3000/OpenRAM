"""`PolicyConfig`: the base class of every model config.

Configs are frozen, typed dataclasses, so unknown keys, missing fields and wrong types fail loudly
when loading (P1). Declare subclasses with `@dataclasses.dataclass(kw_only=True, frozen=True)` and set
`model_type`; override fields with `dataclasses.replace` (which re-runs `validate`).

Field types: bool / int / float / str, Literal, `X | None`, unions of dataclasses (the one that loads strictly),
`tuple[X, ...]`, `list[X]`, `dict[str, X]`, nested frozen dataclasses, Any.
"""

from __future__ import annotations

import dataclasses
import json
import types
import typing
from pathlib import Path
from typing import Any, ClassVar, Literal, Self

import openram

if typing.TYPE_CHECKING:
    from openram.data.requirements import DataRequirements

CONFIG_NAME = "config.json"


def to_jsonable(value: Any) -> Any:
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: to_jsonable(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if isinstance(value, tuple | list):
        return [to_jsonable(v) for v in value]
    if isinstance(value, dict):
        return {k: to_jsonable(v) for k, v in value.items()}
    return value


def _convert(tp: Any, value: Any, path: str) -> Any:
    """JSON value -> annotated type `tp`; raises ValueError naming the field on mismatch."""
    origin, args = typing.get_origin(tp), typing.get_args(tp)
    if tp is Any:
        return value
    if origin is types.UnionType or origin is typing.Union:  # `X | None`, or dataclasses `A | B` (one must match)
        if value is None and type(None) in args:
            return None
        matches, errors = [], []
        for inner in (a for a in args if a is not type(None)):
            try:
                matches.append(_convert(inner, value, path))
            except ValueError as e:
                errors.append(str(e))
        if len(matches) != 1:
            raise ValueError(f"{path}: matches {len(matches)} of {args}, not exactly one ({'; '.join(errors)})")
        return matches[0]
    if origin is Literal:
        if not any(value == a and type(value) is type(a) for a in args):
            raise ValueError(f"{path}: {value!r} is not one of {args}")
        return value
    if dataclasses.is_dataclass(tp):
        if not isinstance(value, dict):
            raise ValueError(f"{path}: expected an object, got {value!r}")
        return dataclass_from_dict(tp, value, path)
    if origin in (tuple, list) and isinstance(value, list):
        homogeneous = origin is list or args[-1] is Ellipsis
        if not homogeneous and len(args) != len(value):
            raise ValueError(f"{path}: expected {len(args)} items, got {len(value)}")
        types_ = [args[0]] * len(value) if homogeneous else args
        items = [_convert(t, v, f"{path}[{i}]") for i, (t, v) in enumerate(zip(types_, value, strict=True))]
        return tuple(items) if origin is tuple else items
    if origin is dict and args[0] is str and isinstance(value, dict):
        return {k: _convert(args[1], v, f"{path}.{k}") for k, v in value.items()}
    if tp is float and type(value) is int:
        return float(value)
    if tp in (bool, int, float, str) and type(value) is tp:
        return value
    raise ValueError(f"{path}: {value!r} does not match type {tp}")


def dataclass_from_dict(cls: Any, data: dict[str, Any], path: str | None = None) -> Any:
    """Strictly build dataclass `cls` from JSON data: unknown / missing keys and wrong types raise."""
    path = path or cls.__name__
    hints = typing.get_type_hints(cls)
    unknown = set(data) - {f.name for f in dataclasses.fields(cls)}
    if unknown:
        raise ValueError(f"{path}: unknown keys {sorted(unknown)}")
    try:
        return cls(**{k: _convert(hints[k], v, f"{path}.{k}") for k, v in data.items()})
    except TypeError as e:  # missing required fields
        raise ValueError(f"{path}: {e}") from e


@dataclasses.dataclass(kw_only=True, frozen=True)
class PolicyConfig:
    model_type: ClassVar[str] = ""

    def __post_init__(self) -> None:
        if "__dataclass_fields__" not in type(self).__dict__:
            # Without the decorator, the subclass's fields are silently not serialized.
            raise TypeError(
                f"{type(self).__name__} must be decorated with @dataclasses.dataclass(kw_only=True, frozen=True)"
            )
        self.validate()

    def validate(self) -> None:
        """Cross-field checks; raise ValueError."""

    def data_requirements(self) -> DataRequirements:
        """Which frames / actions / cameras this model needs from the data layer."""
        raise NotImplementedError

    def to_dict(self) -> dict[str, Any]:
        return {"model_type": self.model_type, **to_jsonable(self)}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Self:
        data = dict(data)
        model_type = data.pop("model_type", cls.model_type)
        data.pop("openram_version", None)
        data.pop("actionkit_version", None)  # checkpoints exported before the rename to openram
        if model_type != cls.model_type:
            raise ValueError(f"config has model_type={model_type!r} but {cls.__name__} expects {cls.model_type!r}")
        return dataclass_from_dict(cls, data)

    def save_pretrained(self, save_directory: str | Path) -> None:
        Path(save_directory).mkdir(parents=True, exist_ok=True)
        data = {**self.to_dict(), "openram_version": openram.__version__}
        (Path(save_directory) / CONFIG_NAME).write_text(json.dumps(data, indent=2) + "\n")

    @classmethod
    def from_pretrained(cls, path: str | Path) -> Self:
        return cls.from_dict(load_config_dict(path))


def load_config_dict(path: str | Path) -> dict[str, Any]:
    return json.loads((Path(path) / CONFIG_NAME).read_text())
