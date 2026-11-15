"""The SFT trainer on CPU (gloo, one process, FSDP2 over a 1-rank mesh) with the toy policy."""

from __future__ import annotations

import json

import pytest
import torch
import torch.distributed as dist

from actionkit.outputs import PolicyOutput
from actionkit.trainer import train
from tests.toy_policy import ToyPolicy, ToyProcessor
from tests.trainer import toy_recipe


@pytest.fixture(autouse=True)
def process_group(tmp_path):
    dist.init_process_group("gloo", init_method=f"file://{tmp_path / 'store'}", rank=0, world_size=1)
    yield
    dist.destroy_process_group()


def _metrics(run) -> list[dict]:
    return [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]


def _full_state(policy) -> dict[str, torch.Tensor]:
    return {k: v.full_tensor() if hasattr(v, "full_tensor") else v for k, v in policy.state_dict().items()}


def test_loss_decreases_and_run_files(tmp_path):
    run = tmp_path / "run"
    train(*toy_recipe.recipe(str(run), num_samples=8, batch_size=8, num_epochs=300))  # one batch, reshuffled
    metrics = _metrics(run)
    assert [m["step"] for m in metrics] == list(range(1, 301))
    losses = [m["loss"] for m in metrics]
    assert sum(losses[-20:]) < 0.5 * sum(losses[:20])
    assert {"step", "epoch", "loss", "loss/action", "lr", "grad_norm", "samples_per_s"} <= metrics[0].keys()
    status = json.loads((run / "status.json").read_text())
    assert (status["state"], status["step"], status["total_steps"]) == ("done", 300, 300)
    assert (run / "config.yaml").is_file()


def test_resume_gives_identical_steps(tmp_path):
    # 10 samples, batch 4: 3 steps per epoch (the last batch is padded), so the runs cross epoch boundaries.
    a, b = tmp_path / "a", tmp_path / "b"
    train(*toy_recipe.recipe(str(a), max_steps=7, save_every=4))
    train(*toy_recipe.recipe(str(b), max_steps=4))
    args, policy, processor, data = toy_recipe.recipe(str(b), max_steps=7)
    train(args, policy, processor, data)  # resumes from b/ckpt/step_000004

    keys = ("step", "loss", "grad_norm", "lr")
    assert [[m[k] for k in keys] for m in _metrics(b)] == [[m[k] for k in keys] for m in _metrics(a)]
    assert sorted(p.name for p in (a / "ckpt").iterdir()) == ["step_000007"]  # older training states are pruned
    assert (a / "ckpt" / "step_000007" / ".complete").is_file()
    assert sorted(p.name for p in (a / "policy").iterdir()) == ["step_000007"]  # exported at the end

    exported = ToyPolicy.from_pretrained(a / "policy" / "step_000007")
    ToyProcessor.from_pretrained(a / "policy" / "step_000007")
    for name, value in _full_state(policy).items():
        assert torch.equal(exported.state_dict()[name], value), name


class _ModeCheckingToy(ToyPolicy):
    def forward(self, **inputs):
        assert self.denoiser.training and not self.frozen_bias.training
        return super().forward(**inputs)


def test_frozen_modules_unchanged_and_in_eval(tmp_path):
    args, policy, processor, data = toy_recipe.recipe(str(tmp_path / "run"), max_steps=5)
    policy = _ModeCheckingToy(policy.config)
    policy.eval()  # the trainer must switch to train mode itself
    frozen = {k: v.clone() for k, v in policy.frozen_bias.state_dict().items()}
    trained = {k: v.clone() for k, v in policy.denoiser.state_dict().items()}
    train(args, policy, processor, data)
    for k, v in policy.frozen_bias.state_dict().items():
        assert torch.equal(v, frozen[k])
    assert not any(torch.equal(_full_state(policy.denoiser)[k], v) for k, v in trained.items())


class _NoiselessToy(ToyPolicy):
    """A deterministic loss (no noise, no timestep draw), so micro-batching can be compared to the full batch."""

    def forward(self, **inputs):
        action = inputs["action"]
        pred = self._velocity(torch.zeros_like(action), torch.zeros(action.shape[0]), self.encode_observation(inputs))
        loss = ((pred - action) ** 2).mean()
        return PolicyOutput(loss=loss, loss_dict={"action": loss.detach()})


def test_micro_batches_match_the_full_batch(tmp_path):
    runs = {}
    for n in (1, 2):
        args, policy, processor, data = toy_recipe.recipe(str(tmp_path / f"m{n}"), max_steps=6, micro_batches=n)
        policy = _NoiselessToy(policy.config)
        train(args, policy, processor, data)
        runs[n] = (_metrics(tmp_path / f"m{n}"), _full_state(policy))
    for a, b in zip(runs[1][0], runs[2][0], strict=True):
        assert a["loss"] == pytest.approx(b["loss"], rel=1e-5)
        assert a["grad_norm"] == pytest.approx(b["grad_norm"], rel=1e-5)
    for k, v in runs[1][1].items():
        torch.testing.assert_close(runs[2][1][k], v)


class _DrawingProcessor(ToyProcessor):
    """A processor drawing random numbers, as an augmentation does (in the dataloader workers)."""

    def __call__(self, samples, mode):
        return super().__call__(samples, mode) | {"draw": torch.rand(len(samples))}


class _DrawRecordingToy(ToyPolicy):
    def __init__(self, config):
        super().__init__(config)
        self.draws = []

    def forward(self, draw, **inputs):
        self.draws.append(draw.tolist())
        return super().forward(**inputs)


def _draws(run, max_steps: int) -> list:
    args, policy, processor, data = toy_recipe.recipe(str(run), max_steps=max_steps, num_workers=1)
    policy = _DrawRecordingToy(policy.config)
    train(args, policy, _DrawingProcessor(processor.config, processor.stats), data)
    return policy.draws


def test_worker_draws_are_seeded_by_the_step_their_pass_starts_at(tmp_path):
    # 10 samples, batch 4: epochs start at steps 0, 3 and 6; run b resumes mid-epoch at step 4.
    a = _draws(tmp_path / "a", max_steps=7)
    b = _draws(tmp_path / "b", max_steps=4) + _draws(tmp_path / "b", max_steps=7)
    assert len({tuple(d) for d in a}) == 7  # fresh draws every step and epoch
    assert b[:4] == a[:4]
    assert b[4] not in a  # the resumed pass is seeded by its start step: it does not replay the run's first draws
    assert b[6] == a[6]  # and the next epoch draws as in the uninterrupted run
