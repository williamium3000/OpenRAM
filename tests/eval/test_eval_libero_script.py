"""`scripts/eval_libero.py`'s model-specific glue, for every `--model`: the image size and action convention it hands
to `openram.eval.libero.evaluate`, read from each model's real (default) config."""

import argparse
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

from openram.models.auto import model_classes

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "eval_libero.py"


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location("eval_libero_script", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ("model", "raw"),
    [("fast_wam", False), ("image_wam", False), ("pi05", True), ("smolvla", True), ("simvla", True)],
)
def test_evaluate_glue_for_every_model(script, monkeypatch, tmp_path, model, raw):
    captured = {}
    monkeypatch.setattr(script.libero, "evaluate", lambda *a, **kw: captured.update(kw))
    config = model_classes(model)[0]()
    args = argparse.Namespace(model=model, num_trials=1, seed=7, replan_steps=1, num_workers=1, sim_python="x",
                              run_dir=tmp_path, num_steps_wait=10, max_steps=None, episodes_per_env=None,
                              preset=None)  # fmt: skip
    script.evaluate(SimpleNamespace(config=config), None, {}, args, [("libero_goal", 0)], None)
    size = captured["image_size"]
    assert len(size) == 2 and all(isinstance(x, int) and x > 0 for x in size)
    assert captured["raw_actions"] is raw


L = "libero_goal"
OPENPI_MAX = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520, "libero_90": 400}
LEROBOT_MAX = {"libero_spatial": 280, "libero_object": 280, "libero_goal": 300, "libero_10": 520, "libero_90": 400}
SIMVLA_MAX = {"libero_spatial": 800, "libero_object": 800, "libero_goal": 800, "libero_10": 900, "libero_90": 900}


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        (["--model", "fast_wam", "--sigma-shift", "1"], ("s", 42, 10, 50, 30, None, None)),
        (["--model", "image_wam"], ("s", 42, 10, 50, 30, None, None)),
        (["--model", "fast_wam", "--sigma-shift", "1", "--libero-plus"], ("s", 42, 10, 1, 30, None, None)),
        (["--model", "pi05", "--preset", "openpi"], ("s", 7, 5, 50, 10, OPENPI_MAX, None)),
        (["--model", "smolvla", "--preset", "lerobot"], ("s", 1000, 1, 50, 10, LEROBOT_MAX, None)),
        (["--model", "simvla", "--preset", "simvla"], ("s", 7, 5, 50, 10, SIMVLA_MAX, None)),
        (["--model", "pi05", "--sim-python", "e", "--seed", "3", "--replan-steps", "2", "--num-trials", "4",
          "--num-steps-wait", "6", "--max-steps", f"{L}=12", "--episodes-per-env", "2"],
         ("e", 3, 2, 4, 6, {L: 12}, 2)),
    ],
)  # fmt: skip
def test_main_resolves_the_protocol(script, monkeypatch, tmp_path, argv, expected):
    """`main()`'s defaults per model / preset / LIBERO-Plus: simulator Python, seed, replan, trials, no-op steps, max steps,
    episodes per env (what reaches `evaluate`)."""
    seen = {}
    for name in ("load_fast_wam", "load_fast_wam_trained", "load_image_wam", "load_image_wam_trained", "load_pi05",
                 "load_smolvla", "load_simvla"):  # fmt: skip
        monkeypatch.setattr(script, name, lambda *a: (None, None, {}))
    monkeypatch.setattr(script, "libero_plus_tasks", lambda root: {(L, 0): "Light"})
    monkeypatch.setattr(script, "evaluate", lambda p, q, params, args, tasks, cats: seen.update(vars(args)) or {})
    monkeypatch.setenv("SIM_PYTHON", "s")
    monkeypatch.setattr("sys.argv", ["eval_libero.py", *argv, "--ckpt", "x.pt", "--run-dir", str(tmp_path)])
    script.main()
    keys = ("sim_python", "seed", "replan_steps", "num_trials", "num_steps_wait", "max_steps", "episodes_per_env")
    assert tuple(seen[k] for k in keys) == expected
