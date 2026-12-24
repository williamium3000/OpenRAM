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
     ("pi05", Pi05Config(), (224, 224), True)],
)  # fmt: skip
def test_evaluate_passes_each_models_settings(monkeypatch, tmp_path, model, config, size, raw):
    seen = {}
    monkeypatch.setattr(eval_libero.libero, "evaluate", lambda *a, **kw: seen.update(kw) or {})
    monkeypatch.setenv("OPENRAM_ROOT", str(tmp_path))
    args = argparse.Namespace(model=model, num_trials=50, seed=42, replan_steps=10, num_workers=1, sim_env="x",
                              run_dir=tmp_path, num_steps_wait=30, max_steps=None, episodes_per_env=None, preset=None,
                              batch_policy=False)  # fmt: skip
    eval_libero.evaluate(Stub(config), None, {}, args, [("libero_goal", 0)], None)
    assert seen["image_size"] == size and seen["raw_actions"] is raw and seen["num_steps_wait"] == 30
    assert seen["noise_per_episode"] is (model == "pi05")


def test_gr00t_runs_its_own_protocol(monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setattr(eval_libero, "load_gr00t", lambda ckpt, vlm: ("policy", "processor", {"ckpt": ckpt}))
    monkeypatch.setattr(eval_libero.gr00t_libero, "evaluate", lambda *a, **kw: seen.update(kw) or
                        {"suites": {}, "average": 0.0, "wall_time_s": 0.0})  # fmt: skip
    argv = ["x", "--model", "gr00t", "--ckpt", "c", "--suites", "libero_goal", "--run-dir", str(tmp_path)]
    monkeypatch.setattr("sys.argv", argv)
    eval_libero.main()
    assert seen["seed"] == 0 and seen["num_trials"] == 10 and seen["params"] == {"ckpt": "c"}
    assert seen["tasks"] == [("libero_goal", i) for i in range(10)]
    monkeypatch.setattr("sys.argv", [*argv, "--replan-steps", "4"])
    with pytest.raises(SystemExit):
        eval_libero.main()
