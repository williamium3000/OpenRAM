"""scripts/eval_libero.py: every model's path reaches `openram.eval.libero.evaluate` with its own settings (a
model-specific config attribute read for another model once broke every FastWAM / ImageWAM eval)."""

import argparse
import dataclasses
import importlib.util
from pathlib import Path

import pytest

from openram.models.fast_wam import FastWAMConfig
from openram.models.image_wam import ImageWAMConfig
from openram.models.pi05 import Pi05Config
from openram.models.simvla import SimVLAConfig
from openram.models.smolvla import SmolVLAConfig

spec = importlib.util.spec_from_file_location("eval_libero", Path(__file__).parents[2] / "scripts" / "eval_libero.py")
assert spec is not None and spec.loader is not None
eval_libero = importlib.util.module_from_spec(spec)
spec.loader.exec_module(eval_libero)


@dataclasses.dataclass
class Stub:
    config: object


@pytest.mark.parametrize(
    ("model", "config", "size", "raw"),
    [("fast_wam", FastWAMConfig(), (224, 224), False), ("image_wam", ImageWAMConfig(), (224, 224), False),
     ("pi05", Pi05Config(), (224, 224), True), ("smolvla", SmolVLAConfig(), (256, 256), True),
     ("simvla", SimVLAConfig(), (224, 224), True)],
)  # fmt: skip
def test_evaluate_passes_each_models_settings(monkeypatch, tmp_path, model, config, size, raw):
    seen = {}
    monkeypatch.setattr(eval_libero.libero, "evaluate", lambda *a, **kw: seen.update(kw) or {})
    args = argparse.Namespace(model=model, num_trials=50, seed=42, replan_steps=10, num_workers=1, sim_python="x",
                              run_dir=tmp_path, num_steps_wait=30, max_steps=None, episodes_per_env=None, preset=None)  # fmt: skip
    eval_libero.evaluate(Stub(config), None, {}, args, [("libero_goal", 0)], None)
    assert seen["image_size"] == size and seen["raw_actions"] is raw and seen["num_steps_wait"] == 30
    assert seen["noise_per_episode"] is (model in ("pi05", "smolvla", "simvla")) and seen["lerobot"] is False
