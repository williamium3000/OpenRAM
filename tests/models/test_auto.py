"""Tests for the Auto classes (plan §4.9)."""

import pytest

from actionkit.models import auto
from actionkit.models.auto import AutoConfig, AutoPolicy, AutoProcessor
from tests.toy_policy import ToyConfig, ToyPolicy, ToyProcessor


def test_dispatch_on_model_type(tmp_path):
    config = ToyConfig(hidden=8)
    ToyPolicy(config).save_pretrained(tmp_path)
    ToyProcessor(config).save_pretrained(tmp_path)
    assert AutoConfig.from_pretrained(tmp_path) == config
    assert isinstance(AutoPolicy.from_pretrained(tmp_path), ToyPolicy)
    assert isinstance(AutoProcessor.from_pretrained(tmp_path), ToyProcessor)
    assert isinstance(AutoPolicy.from_config(config), ToyPolicy)


@pytest.mark.parametrize("model_type", ["no_such_model", "auto", "backbone"])
def test_unknown_or_reserved_model_type(model_type):
    with pytest.raises(ValueError, match=model_type):
        auto.model_classes(model_type)


def test_import_errors_inside_a_model_package_propagate(tmp_path, monkeypatch):
    pkg = tmp_path / "actionkit_ext"
    (pkg / "broken").mkdir(parents=True)
    (pkg / "broken" / "__init__.py").write_text("import not_installed_dependency\n")
    import actionkit.models

    monkeypatch.setattr(actionkit.models, "__path__", [*actionkit.models.__path__, str(pkg)])
    with pytest.raises(ModuleNotFoundError, match="not_installed_dependency"):
        auto.model_classes("broken")
