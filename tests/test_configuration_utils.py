"""Tests for `openram.configuration_utils.PolicyConfig`.

The config base class is a strict, typed dataclass: unknown keys, missing required fields and
model_type mismatches must fail loudly (design principle P1/P4).
"""

import dataclasses
import json
from typing import ClassVar, Literal

import pytest

from openram.configuration_utils import PolicyConfig
from openram.data.requirements import DataRequirements


@dataclasses.dataclass(kw_only=True, frozen=True)
class _EncoderConfig:
    width: int = 32
    kind: Literal["resnet", "vit"] = "resnet"


@dataclasses.dataclass(kw_only=True, frozen=True)
class _DummyConfig(PolicyConfig):
    model_type: ClassVar[str] = "dummy_cfg"

    action_dim: int
    horizon: int = 4
    obs_offsets: tuple[int, ...] = (-1, 0)
    encoder: _EncoderConfig = dataclasses.field(default_factory=_EncoderConfig)
    optional_encoder: _EncoderConfig | None = None
    lr_scale: float | None = None
    mode: Literal["a", "b"] = "a"
    names: list[str] = dataclasses.field(default_factory=list)

    def validate(self) -> None:
        if self.horizon < 1:
            raise ValueError(f"horizon must be >= 1, got {self.horizon}")

    def data_requirements(self) -> DataRequirements:
        return DataRequirements(fps=None, obs_offsets=self.obs_offsets, action_horizon=self.horizon)


@dataclasses.dataclass(kw_only=True, frozen=True)
class _OtherConfig(PolicyConfig):
    model_type: ClassVar[str] = "other_cfg"
    action_dim: int = 2


def test_to_dict_contains_model_type_and_nested_fields():
    cfg = _DummyConfig(action_dim=7)
    d = cfg.to_dict()
    assert d["model_type"] == "dummy_cfg"
    assert d["action_dim"] == 7
    assert d["encoder"] == {"width": 32, "kind": "resnet"}
    assert d["obs_offsets"] == [-1, 0]  # JSON-friendly
    json.dumps(d)  # must be serializable


def test_from_dict_roundtrip_restores_types():
    cfg = _DummyConfig(
        action_dim=3,
        obs_offsets=(-2, -1, 0),
        encoder=_EncoderConfig(width=8, kind="vit"),
        optional_encoder=_EncoderConfig(width=4),
        lr_scale=0.5,
        mode="b",
        names=["x", "y"],
    )
    restored = _DummyConfig.from_dict(json.loads(json.dumps(cfg.to_dict())))
    assert restored == cfg
    assert isinstance(restored.obs_offsets, tuple)
    assert isinstance(restored.encoder, _EncoderConfig)
    assert isinstance(restored.optional_encoder, _EncoderConfig)


def test_from_dict_rejects_unknown_key():
    d = _DummyConfig(action_dim=3).to_dict()
    d["actoin_dim"] = 3  # typo must not be silently ignored
    with pytest.raises(ValueError, match="actoin_dim"):
        _DummyConfig.from_dict(d)


def test_from_dict_rejects_unknown_nested_key():
    d = _DummyConfig(action_dim=3).to_dict()
    d["encoder"]["depth"] = 3
    with pytest.raises(ValueError, match="depth"):
        _DummyConfig.from_dict(d)


def test_from_dict_rejects_missing_required_field():
    d = _DummyConfig(action_dim=3).to_dict()
    del d["action_dim"]
    with pytest.raises(ValueError, match="action_dim"):
        _DummyConfig.from_dict(d)


def test_from_dict_rejects_model_type_mismatch():
    d = _OtherConfig().to_dict()
    with pytest.raises(ValueError, match="other_cfg"):
        _DummyConfig.from_dict(d)


def test_from_dict_rejects_bad_literal():
    d = _DummyConfig(action_dim=3).to_dict()
    d["mode"] = "c"
    with pytest.raises(ValueError, match="mode"):
        _DummyConfig.from_dict(d)


def test_validate_hook_runs_on_construction():
    with pytest.raises(ValueError, match="horizon"):
        _DummyConfig(action_dim=3, horizon=0)


def test_save_and_from_pretrained(tmp_path):
    cfg = _DummyConfig(action_dim=5, mode="b")
    cfg.save_pretrained(tmp_path)
    assert (tmp_path / "config.json").is_file()
    on_disk = json.loads((tmp_path / "config.json").read_text())
    assert on_disk["model_type"] == "dummy_cfg"
    assert "openram_version" in on_disk
    assert _DummyConfig.from_pretrained(tmp_path) == cfg


def test_configs_saved_before_the_rename_load(tmp_path):
    cfg = _DummyConfig(action_dim=5, mode="b")
    (tmp_path / "config.json").write_text(json.dumps({**cfg.to_dict(), "actionkit_version": "0.0.1"}))
    assert _DummyConfig.from_pretrained(tmp_path) == cfg


def test_data_requirements_returned():
    req = _DummyConfig(action_dim=3, horizon=8).data_requirements()
    assert isinstance(req, DataRequirements)
    assert req.action_horizon == 8


@pytest.mark.parametrize(
    ("field", "bad"),
    [
        ("action_dim", True),  # bool is not an int
        ("action_dim", 3.0),
        ("obs_offsets", [-1, "0"]),
        ("lr_scale", "0.5"),
        ("encoder", 3),
    ],
)
def test_from_dict_rejects_wrong_types(field, bad):
    d = _DummyConfig(action_dim=3).to_dict()
    d[field] = bad
    with pytest.raises(ValueError, match=field):
        _DummyConfig.from_dict(d)


def test_fixed_length_tuple_and_int_dict_keys():
    @dataclasses.dataclass(kw_only=True, frozen=True)
    class _T(PolicyConfig):
        model_type: ClassVar[str] = "t_cfg"
        size: tuple[int, int] = (224, 224)
        by_id: dict[int, float] = dataclasses.field(default_factory=dict)

    assert _T.from_dict({"size": [96, 128]}).size == (96, 128)
    with pytest.raises(ValueError, match="size"):
        _T.from_dict({"size": [96]})
    with pytest.raises(ValueError, match="by_id"):  # JSON keys are strings: int keys cannot round-trip
        _T.from_dict({"by_id": {"3": 0.1}})


def test_configs_are_frozen():
    cfg = _DummyConfig(action_dim=3)
    with pytest.raises(dataclasses.FrozenInstanceError):
        cfg.horizon = -1  # type: ignore[misc]
    with pytest.raises(ValueError, match="horizon"):  # dataclasses.replace re-runs validate()
        dataclasses.replace(cfg, horizon=0)


def test_subclass_without_dataclass_decorator_is_rejected():
    class _Undecorated(_DummyConfig):
        extra: int = 5

    with pytest.raises(TypeError, match="dataclass"):
        _Undecorated(action_dim=3)


@dataclasses.dataclass(kw_only=True, frozen=True)
class _ViTConfig:
    width: int = 32
    patch: int = 16


@dataclasses.dataclass(kw_only=True, frozen=True)
class _ChoiceConfig(PolicyConfig):
    model_type: ClassVar[str] = "choice_cfg"
    backbone: _EncoderConfig | _ViTConfig = dataclasses.field(default_factory=_EncoderConfig)


def test_union_of_dataclasses_loads_the_one_that_matches():
    for backbone in (_EncoderConfig(width=8), _ViTConfig(patch=14)):
        cfg = _ChoiceConfig(backbone=backbone)
        restored = _ChoiceConfig.from_dict(json.loads(json.dumps(cfg.to_dict())))
        assert restored == cfg and type(restored.backbone) is type(backbone)


def test_union_of_dataclasses_rejects_no_or_several_matches():
    with pytest.raises(ValueError, match="matches 0"):
        _ChoiceConfig.from_dict({"model_type": "choice_cfg", "backbone": {"width": 8, "depth": 2}})
    with pytest.raises(ValueError, match="matches 2"):  # both accept {"width": ...}: ambiguous
        _ChoiceConfig.from_dict({"model_type": "choice_cfg", "backbone": {"width": 8}})
