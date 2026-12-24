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
    [
        ("fast_wam", False),
        ("image_wam", False),
        ("pi05", True),
        ("vla0", True),
        ("starvla", False),
        ("smolvla", True),
        ("simvla", True),
        ("lingbot_va", True),
        ("cosmos_policy", True),
        ("vla_jepa", False),
        ("vla0_smol", True),
    ],
)
def test_evaluate_glue_for_every_model(script, monkeypatch, tmp_path, model, raw):
    captured = {}
    monkeypatch.setattr(script.libero, "evaluate", lambda *a, **kw: captured.update(kw))
    monkeypatch.setenv("OPENRAM_ROOT", str(tmp_path))
    config = model_classes(model)[0]()
    args = argparse.Namespace(model=model, num_trials=1, seed=7, replan_steps=1, num_workers=1, sim_env="x",
                              run_dir=tmp_path, num_steps_wait=10, max_steps=None, episodes_per_env=None,
                              preset=None, batch_policy=False)  # fmt: skip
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
        (["--model", "fast_wam", "--sigma-shift", "1"], ("libero", 42, 10, 50, 30, None, None)),
        (["--model", "image_wam"], ("imagewam_eval", 42, 10, 50, 30, None, None)),
        (["--model", "fast_wam", "--sigma-shift", "1", "--libero-plus"], ("libero_plus", 42, 10, 1, 30, None, None)),
        (["--model", "pi05", "--preset", "openpi"], ("pi05_libero", 7, 5, 50, 10, OPENPI_MAX, None)),
        (["--model", "vla0", "--preset", "vla0"], ("vla0_ref", 7, 1, 50, 10, OPENPI_MAX, 5)),
        (["--model", "smolvla", "--preset", "lerobot"], ("smolvla_ref", 1000, 1, 50, 10, LEROBOT_MAX, None)),
        (["--model", "simvla", "--preset", "simvla"], ("simvla_libero", 7, 5, 50, 10, SIMVLA_MAX, None)),
        (["--model", "cosmos_policy", "--preset", "cosmos"], ("cosmos_ref", 0, 16, 50, 10, OPENPI_MAX, None)),
        (["--model", "vla0", "--sim-env", "e", "--seed", "3", "--replan-steps", "2", "--num-trials", "4",
          "--num-steps-wait", "6", "--max-steps", f"{L}=12", "--episodes-per-env", "2"],
         ("e", 3, 2, 4, 6, {L: 12}, 2)),
    ],
)  # fmt: skip
def test_main_resolves_the_protocol(script, monkeypatch, tmp_path, argv, expected):
    """`main()`'s defaults per model / preset / LIBERO-Plus: sim env, seed, replan, trials, no-op steps, max steps,
    episodes per env (what reaches `evaluate`)."""
    seen = {}
    for name in ("load_fast_wam", "load_fast_wam_trained", "load_image_wam", "load_image_wam_trained", "load_pi05",
                 "load_vla0", "load_smolvla", "load_simvla", "load_cosmos_policy"):  # fmt: skip
        monkeypatch.setattr(script, name, lambda *a: (None, None, {}))
    monkeypatch.setattr(script, "libero_plus_tasks", lambda: {(L, 0): "Light"})
    monkeypatch.setattr(script, "evaluate", lambda p, q, params, args, tasks, cats: seen.update(vars(args)) or {})
    monkeypatch.setattr("sys.argv", ["eval_libero.py", *argv, "--ckpt", "x.pt", "--run-dir", str(tmp_path)])
    script.main()
    keys = ("sim_env", "seed", "replan_steps", "num_trials", "num_steps_wait", "max_steps", "episodes_per_env")
    assert tuple(seen[k] for k in keys) == expected


@pytest.mark.parametrize(("argv", "noise_seed"), [([], 195), (["--seed", "197"], 197)])
def test_cosmos_preset(script, monkeypatch, tmp_path, argv, noise_seed):
    """`--preset cosmos`: env seed 0 reseeded every step, 256x256 renders; `--seed` is the sampler noise seed."""
    loads, captured = [], {}
    monkeypatch.setattr(script, "load_cosmos_policy", lambda ckpt, seed: loads.append(seed) or (None, None, {}))
    monkeypatch.setattr(script.libero, "evaluate", lambda *a, **kw: captured.update(kw) or {})
    monkeypatch.setenv("OPENRAM_ROOT", str(tmp_path))
    monkeypatch.setattr("sys.argv", ["eval_libero.py", "--model", "cosmos_policy", "--preset", "cosmos", *argv,
                                     "--ckpt", "x", "--run-dir", str(tmp_path)])  # fmt: skip
    script.main()
    assert loads == [noise_seed] and captured["seed"] == 0 and captured["reseed"] is True
    assert captured["image_size"] == (256, 256) and captured["replan_steps"] == 16 and captured["raw_actions"] is True
