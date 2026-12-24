"""The SFT trainer on CPU (gloo, one process, FSDP2 over a 1-rank mesh) with the toy policy."""

from __future__ import annotations

import json
import math

import pytest
import torch
import torch.distributed as dist
from torch.distributed.checkpoint.filesystem import FileSystemReader
from torch.distributed.tensor import DTensor

from openram.outputs import PolicyOutput
from openram.trainer import train
from openram.trainer.lora import merged_weight
from tests.toy_policy import ToyPolicy, ToyProcessor
from tests.trainer import toy_recipe


@pytest.fixture(autouse=True)
def process_group(tmp_path):
    dist.init_process_group("gloo", init_method=f"file://{tmp_path / 'store'}", rank=0, world_size=1)
    yield
    dist.destroy_process_group()
    # DTensor caches op output specs per mesh, and the 1-rank meshes of successive process groups compare equal: a
    # cached spec would carry a destroyed group (seen on a GPU host, torch 2.7.1). One process group per run in training.
    DTensor._op_dispatcher.sharding_propagator.propagate_op_sharding.cache.cache_clear()  # pyright: ignore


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
    assert sorted(p.name for p in (a / "policy").iterdir()) == ["step_000007"]

    exported = ToyPolicy.from_pretrained(a / "policy" / "step_000007")
    ToyProcessor.from_pretrained(a / "policy" / "step_000007")
    for name, value in _full_state(policy).items():
        assert torch.equal(exported.state_dict()[name], value), name


@pytest.mark.parametrize(("save_max", "kept"), [(2, [6, 7]), (None, [2, 4, 6, 7])])
def test_save_max_keeps_the_newest_saves(tmp_path, save_max, kept):
    train(*toy_recipe.recipe(str(tmp_path), max_steps=7, save_every=2, save_max=save_max))
    for sub in ("ckpt", "policy"):
        assert sorted(p.name for p in (tmp_path / sub).iterdir()) == [f"step_{k:06d}" for k in kept]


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


class _PassesProcessor(ToyProcessor):
    """Returns the passes itself: one input dict per sample (as for samples of different shapes)."""

    def __call__(self, samples, mode):
        return [super(_PassesProcessor, self).__call__([s], mode) for s in samples]


def test_processor_passes_match_micro_batches(tmp_path):
    """A processor returning one input dict per sample = `micro_batches` = batch size."""
    runs = {}
    for name in ("micro", "passes"):
        args, policy, processor, data = toy_recipe.recipe(
            str(tmp_path / name), max_steps=4, micro_batches=4 if name == "micro" else 1
        )
        if name == "passes":
            processor = _PassesProcessor(processor.config, processor.stats)
        policy = _NoiselessToy(policy.config)
        train(args, policy, processor, data)
        runs[name] = (_metrics(tmp_path / name), _full_state(policy))
    assert [m["loss"] for m in runs["micro"][0]] == [m["loss"] for m in runs["passes"][0]]
    for k, v in runs["micro"][1].items():
        assert torch.equal(runs["passes"][1][k], v), k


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


class _UnitToy(ToyPolicy):
    _fsdp_modules = ("Sequential",)  # obs_encoder and denoiser: FSDP units of their own


def test_fsdp_modules_train_as_one_unit(tmp_path):
    runs = []
    for cls in (ToyPolicy, _UnitToy):
        run = tmp_path / cls.__name__
        args, policy, processor, data = toy_recipe.recipe(str(run), max_steps=6, micro_batches=2)
        policy = cls(policy.config)
        train(args, policy, processor, data)
        runs.append(([[m[k] for k in ("loss", "grad_norm")] for m in _metrics(run)], _full_state(policy)))
    assert runs[1][0] == runs[0][0]
    assert all(torch.equal(runs[1][1][k], v) for k, v in runs[0][1].items())


def test_hf_warmup_starts_at_lr_zero(tmp_path):
    run = tmp_path / "run"
    train(*toy_recipe.recipe(str(run), max_steps=4, hf_warmup=True, min_lr_ratio=0.0))  # 9 steps, warmup ceil(0.9)
    assert [m["lr"] for m in _metrics(run)] == [0.0, *(3e-3 * (1 + math.cos(math.pi * s / 8)) / 2 for s in (0, 1, 2))]


class _Seeded(Exception):
    pass


@pytest.mark.parametrize("seed_per_rank", [True, False])
def test_seed_per_rank(tmp_path, monkeypatch, seed_per_rank):
    """Rank r seeds the training RNG with seed + r, or with seed on every rank (HF Trainer's `set_seed`: the ranks then
    draw the same noise)."""
    import openram.trainer.trainer as trainer_module

    seeds = []

    def record(seed):
        seeds.append(seed)
        raise _Seeded

    monkeypatch.setattr(trainer_module, "_seed", record)
    monkeypatch.setattr(trainer_module.dist, "get_rank", lambda: 3)
    args, policy, processor, data = toy_recipe.recipe(str(tmp_path), max_steps=1, seed=7, seed_per_rank=seed_per_rank)
    with pytest.raises(_Seeded):
        trainer_module._train(args, policy, processor, data, tmp_path)
    assert seeds == [10 if seed_per_rank else 7]


def test_ema_is_exported_and_resumes(tmp_path):
    """openpi's EMA (decay * ema + (1 - decay) * weights after each update) is exported instead of the weights, and a
    resumed run continues it."""
    args, policy, processor, data = toy_recipe.recipe(str(tmp_path / "one"), max_steps=1, ema_decay=0.75)
    w0 = {k: v.clone() for k, v in policy.state_dict().items() if not k.startswith("frozen_bias")}
    train(args, policy, processor, data)
    w1 = _full_state(policy)  # the weights after the update (the trainer swapped the EMA in for the export)
    exported = ToyPolicy.from_pretrained(tmp_path / "one" / "policy" / "step_000001").state_dict()
    for k, v in w0.items():
        assert torch.equal(exported[k], v * 0.75 + w1[k] * 0.25)  # same ops as the trainer (mul_, add_ alpha)

    a, b = tmp_path / "a", tmp_path / "b"
    train(*toy_recipe.recipe(str(a), max_steps=5, ema_decay=0.9))
    train(*toy_recipe.recipe(str(b), max_steps=3, save_every=3, ema_decay=0.9))
    train(*toy_recipe.recipe(str(b), max_steps=5, ema_decay=0.9))
    ea = ToyPolicy.from_pretrained(a / "policy" / "step_000005").state_dict()
    eb = ToyPolicy.from_pretrained(b / "policy" / "step_000005").state_dict()
    assert all(torch.equal(ea[k], eb[k]) for k in ea)


def test_masters_from_unrounded_weights(tmp_path):
    """`round_master_weights=False`: the fp32 masters start from the policy's own weights, not their bf16 rounding
    (a zero learning rate leaves them unchanged)."""
    for rounded in (True, False):
        args, policy, processor, data = toy_recipe.recipe(str(tmp_path / str(rounded)), max_steps=1, lr=0.0,
                                                          param_dtype="bfloat16", round_master_weights=rounded)  # fmt: skip
        w0 = {k: v.clone() for k, v in policy.state_dict().items() if not k.startswith("frozen_bias")}
        train(args, policy, processor, data)
        final = _full_state(policy)
        expected = {k: v.bfloat16().float() if rounded else v for k, v in w0.items()}
        assert all(torch.equal(final[k], expected[k]) for k in w0)


def test_no_master_weights_trains_the_bf16_weights(tmp_path):
    """`master_weights=False`: AdamW updates the bf16 weights themselves (no fp32 copies)."""
    for masters in (True, False):
        args, policy, processor, data = toy_recipe.recipe(str(tmp_path / str(masters)), max_steps=2,
                                                          param_dtype="bfloat16", master_weights=masters)  # fmt: skip
        trainable = [k for k, p in policy.named_parameters() if p.requires_grad]
        train(args, policy, processor, data)
        final = _full_state(policy)
        assert {final[k].dtype for k in trainable} == {torch.float32 if masters else torch.bfloat16}


def test_tied_weights_export_loads(tmp_path):
    """A tied weight is exported once, as `save_pretrained` writes it, and loads back tied."""
    args, policy, processor, data = toy_recipe.recipe(str(tmp_path), tied=True, max_steps=1)
    train(args, policy, processor, data)
    exported = toy_recipe.TiedPolicy.from_pretrained(tmp_path / "policy" / "step_000001")
    assert exported.head.weight is exported.denoiser[2].weight
    torch.testing.assert_close(exported.denoiser[2].weight, _full_state(policy)["denoiser.2.weight"], rtol=0, atol=0)


def test_float32_kept_modules_are_computed_and_exported_in_float32(tmp_path):
    args, policy, processor, data = toy_recipe.recipe(
        str(tmp_path / "run"), fp32_layer=True, max_steps=2, param_dtype="bfloat16"
    )
    assert args.master_weights
    train(args, policy, processor, data)
    from safetensors.torch import load_file

    exported = load_file(str(tmp_path / "run" / "policy" / "step_000002" / "model.safetensors"))
    assert exported["denoiser.0.weight"].dtype == torch.float32  # as computed (not rounded to bf16)
    assert exported["denoiser.2.weight"].dtype == torch.bfloat16
    torch.testing.assert_close(exported["denoiser.0.weight"], _full_state(policy)["denoiser.0.weight"], rtol=0, atol=0)


def test_lr_groups_give_modules_their_own_lr(tmp_path):
    run = tmp_path / "run"
    args, policy, processor, data = toy_recipe.recipe(
        str(run), max_steps=1, lr=0.0, warmup_ratio=0.0, lr_groups={"obs_encoder": 1e-2}
    )
    before = {k: v.clone() for k, v in policy.state_dict().items()}
    train(args, policy, processor, data)
    after = _full_state(policy)
    changed = {k for k in before if not torch.equal(before[k], after[k])}
    assert changed == {k for k in before if k.startswith("obs_encoder.")}


def test_lr_delays_hold_parameters_at_lr_zero(tmp_path):
    """SimVLA's freeze_steps: the delayed parameters keep their values for the first steps, the others train."""
    run = tmp_path / "run"
    args, policy, processor, data = toy_recipe.recipe(str(run), max_steps=2, warmup_ratio=0.0,
                                                      lr_delays={"obs_encoder": 2, "denoiser.0.bias": 2})  # fmt: skip
    before = {k: v.clone() for k, v in policy.state_dict().items()}
    train(args, policy, processor, data)
    changed = {k for k, v in _full_state(policy).items() if not torch.equal(before[k], v)}
    assert changed == {k for k in before if k.startswith("denoiser.") and k != "denoiser.0.bias"}


def test_lr_delays_resume_and_reject_unknown_names(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    train(*toy_recipe.recipe(str(a), max_steps=4, lr_delays={"obs_encoder": 2}))
    train(*toy_recipe.recipe(str(b), max_steps=2, lr_delays={"obs_encoder": 2}))
    train(*toy_recipe.recipe(str(b), max_steps=4, lr_delays={"obs_encoder": 2}))  # resumes at step 2
    assert [m["loss"] for m in _metrics(b)] == [m["loss"] for m in _metrics(a)]
    with pytest.raises(ValueError, match="obs_encodr"):
        train(*toy_recipe.recipe(str(tmp_path / "c"), max_steps=1, lr_delays={"obs_encodr": 2}))


def test_lerobot_schedule(tmp_path):
    run = tmp_path / "run"
    train(*toy_recipe.recipe(str(run), max_steps=5, lerobot_schedule=(2, 4), min_lr_ratio=0.1))
    want = [
        1 / 3,
        (1 / 3 - 1) * 0.5 + 1,
        *((0.9 * 0.5 * (1 + math.cos(math.pi * min(s, 4) / 4)) + 0.1) for s in (2, 3, 4)),
    ]
    assert [m["lr"] for m in _metrics(run)] == [3e-3 * w for w in want]


def test_total_steps_sets_the_schedule_and_the_run_length(tmp_path):
    run = tmp_path / "run"
    train(*toy_recipe.recipe(str(run), total_steps=5, hf_warmup=True, warmup_ratio=0.2, min_lr_ratio=0.0))
    lrs = [m["lr"] for m in _metrics(run)]  # 10 samples / batch 4: 3 steps per epoch, 5 steps over 2 epochs
    assert lrs == [0.0, *(3e-3 * (1 + math.cos(math.pi * s / 4)) / 2 for s in (0, 1, 2, 3))]


def test_torch_clipping_is_torchs_clip_grad_norm():
    from openram.trainer.trainer import clip_grad_norm_torch

    torch.manual_seed(0)
    a = [torch.nn.Parameter(torch.randn(5, dtype=d)) for d in (torch.bfloat16, torch.float32, torch.bfloat16)]
    b = [torch.nn.Parameter(p.detach().clone()) for p in a]
    for p, q in zip(a, b, strict=True):
        p.grad = torch.randn_like(p) * 3
        q.grad = p.grad.clone()
    assert torch.equal(clip_grad_norm_torch(a, 1.0), torch.nn.utils.clip_grad_norm_(b, 1.0))
    assert all(torch.equal(p.grad, q.grad) for p, q in zip(a, b, strict=True))  # pyright: ignore[reportArgumentType]


def test_default_clipping_scales_the_replicated_gradients():
    """The default path with replicated (float32-kept) parameters clips them too (a regression: it once passed the
    gradients to `clip_grads_with_norm_`, which reads `.grad`, so nothing was clipped)."""
    from openram.trainer.trainer import clip_grad_norm

    torch.manual_seed(0)
    a = [torch.nn.Parameter(torch.randn(5)) for _ in range(3)]
    b = [torch.nn.Parameter(p.detach().clone()) for p in a]
    for p, q in zip(a, b, strict=True):
        p.grad = torch.randn_like(p) * 3
        q.grad = p.grad.clone()
    norm = clip_grad_norm(a, a, 1.0)  # (single process: every parameter replicated, none sharded)
    torch.testing.assert_close(norm, torch.nn.utils.clip_grad_norm_(b, 1.0))
    assert norm > 1 and all(torch.allclose(p.grad, q.grad) for p, q in zip(a, b, strict=True))  # pyright: ignore[reportArgumentType]
    assert torch.nn.utils.get_total_norm([p.grad for p in a]) < 1.0 + 1e-5  # pyright: ignore[reportArgumentType]


def test_deepspeed_clipping_formula():
    """DeepSpeed 0.16.9 ZeRO-1/2 (`scaled_global_norm`, `get_grad_norm_direct`, `unscale_and_clip_grads`): per param
    group the float64 norms of the gradients, squared, summed, as float32 (summed over ranks), square root; the L2
    norm over the groups; gradients times 1 / max((norm + 1e-6) / max_norm, 1)."""
    from openram.trainer.trainer import clip_grad_norm_deepspeed

    g = torch.Generator().manual_seed(0)
    groups = [[torch.nn.Parameter(torch.zeros(n)) for n in (7, 300)], [torch.nn.Parameter(torch.zeros(50))]]
    grads = [[torch.randn(p.shape, generator=g) * 3 for p in group] for group in groups]
    norms = [torch.stack([torch.linalg.vector_norm(x.double()) for x in gs]).square().sum().float().sqrt()
             for gs in grads]  # fmt: skip
    norm = torch.linalg.vector_norm(torch.stack(norms))
    scale = torch.clamp((norm + 1e-6) / 1.0, min=1.0)
    for group, gs in zip(groups, grads, strict=True):
        for p, x in zip(group, gs, strict=True):
            p.grad = x.clone()
    assert torch.equal(clip_grad_norm_deepspeed(groups, 1.0), norm)
    for group, gs in zip(groups, grads, strict=True):
        for p, x in zip(group, gs, strict=True):
            assert p.grad is not None and torch.equal(p.grad, x.mul_(1.0 / scale))


def test_autocast_runs_the_forward_in_the_autocast_dtype(tmp_path, monkeypatch):
    """float32 weights, forward under autocast (Lightning's bf16-mixed, LeWM); gradients and weights stay float32."""
    seen = []
    forward = ToyPolicy.forward

    def recording_forward(self, **inputs):
        seen.append((torch.is_autocast_enabled("cpu"), torch.get_autocast_dtype("cpu")))
        return forward(self, **inputs)

    monkeypatch.setattr(ToyPolicy, "forward", recording_forward)
    args, policy, processor, data = toy_recipe.recipe(str(tmp_path / "run"), max_steps=2, autocast_dtype="bfloat16")
    train(args, policy, processor, data)
    assert seen == [(True, torch.bfloat16)] * 2
    assert all(p.dtype == torch.float32 for p in policy.parameters())


LORA = {"r": 2, "alpha": 4, "targets": "denoiser.2"}


def test_lora_trains_the_adapters_and_train_modules_only(tmp_path):
    run = tmp_path / "run"
    args, policy, processor, data = toy_recipe.recipe(str(run), max_steps=4, lora=LORA, train_modules=("denoiser.4",))
    before = {k: v.clone() for k, v in policy.state_dict().items()}
    train(args, policy, processor, data)
    after = _full_state(policy)
    trained = {"denoiser.2.lora_A.weight", "denoiser.2.lora_B.weight", "denoiser.4.weight", "denoiser.4.bias"}
    assert {k for k in after if k not in before or not torch.equal(after[k], before[k])} == trained
    saved = FileSystemReader(run / "ckpt" / "step_000004" / "dcp").read_metadata().state_dict_metadata
    assert {k.removeprefix("model.") for k in saved if k.startswith("model.")} == trained  # adapters, not the base

    exported = ToyPolicy.from_pretrained(run / "policy" / "step_000004")  # strict: the plain policy's weights
    a, b = after["denoiser.2.lora_A.weight"], after["denoiser.2.lora_B.weight"]
    merged = merged_weight(after["denoiser.2.weight"], a, b, 2.0)
    assert torch.equal(exported.state_dict()["denoiser.2.weight"], merged)
    for k, v in exported.state_dict().items():
        if k != "denoiser.2.weight":
            assert torch.equal(v, after[k]), k


def test_lora_resume_gives_identical_steps(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    kw = {"lora": LORA, "train_modules": ("denoiser.4",)}
    train(*toy_recipe.recipe(str(a), max_steps=6, **kw))
    train(*toy_recipe.recipe(str(b), max_steps=3, **kw))
    train(*toy_recipe.recipe(str(b), max_steps=6, **kw))  # resumes from b/ckpt/step_000003
    keys = ("step", "loss", "grad_norm")
    assert [[m[k] for k in keys] for m in _metrics(b)] == [[m[k] for k in keys] for m in _metrics(a)]


def test_frozen_params_without_ignored_params_support(tmp_path, monkeypatch):
    """torch 2.6 (the parity stacks) has no `fully_shard(ignored_params=...)`: frozen weights are sharded as float32
    next to the masters instead — an exact round-trip from the compute dtype."""
    from openram.trainer import trainer as trainer_module

    real = trainer_module.fully_shard

    def fully_shard_2_6(module, *, mesh, mp_policy):  # torch 2.6's signature: no ignored_params
        return real(module, mesh=mesh, mp_policy=mp_policy)

    monkeypatch.setattr(trainer_module, "fully_shard", fully_shard_2_6)
    args, policy, processor, data = toy_recipe.recipe(str(tmp_path / "run"), max_steps=2, param_dtype="bfloat16")
    frozen = {k: v.clone() for k, v in policy.frozen_bias.state_dict().items()}
    train(args, policy, processor, data)
    for k, v in _full_state(policy.frozen_bias).items():
        assert v.dtype == torch.float32 and torch.equal(v, frozen[k].bfloat16().float())
    from safetensors.torch import load_file

    exported = load_file(str(tmp_path / "run" / "policy" / "step_000002" / "model.safetensors"))
    assert exported["frozen_bias.weight"].dtype == torch.bfloat16  # the export writes the compute dtype back


def test_lora_in_fsdp_units_keeps_the_frozen_weights_in_the_compute_dtype(tmp_path):
    """A unit with frozen bf16 weights and float32 adapter masters (FSDP2 wants one dtype per unit)."""
    args, policy, processor, data = toy_recipe.recipe(
        str(tmp_path / "run"), max_steps=3, param_dtype="bfloat16", lora=LORA, train_modules=("denoiser.4",)
    )
    policy = _UnitToy(policy.config)
    train(args, policy, processor, data)
    state = _full_state(policy)
    assert state["denoiser.2.weight"].dtype == torch.bfloat16 and state["denoiser.4.weight"].dtype == torch.float32
    assert state["denoiser.2.lora_B.weight"].dtype == torch.float32 and state["denoiser.2.lora_B.weight"].any()


class _BypassingToy(ToyPolicy):
    """Computes obs_encoder.0 from its weight directly: an adapter on it would never run."""

    def encode_observation(self, inputs, *, state=None):
        s, w, b = inputs["state"], self.obs_encoder.get_parameter("0.weight"), self.obs_encoder.get_parameter("0.bias")
        h = torch.nn.functional.linear(s.reshape(s.shape[0], -1), w, b)
        return torch.nn.functional.silu(h) + self.frozen_bias(torch.ones(s.shape[0], 1, dtype=s.dtype))


def test_adapters_without_gradient_raise_if_all_listed_if_some(tmp_path, capsys):
    args, policy, processor, data = toy_recipe.recipe(  # (`train_modules`: something to backpropagate into)
        str(tmp_path / "run"),
        max_steps=2,
        lora={"r": 2, "alpha": 2, "targets": "obs_encoder.0"},
        train_modules=("denoiser",),
    )
    with pytest.raises(RuntimeError, match="any LoRA adapter"):
        train(args, _BypassingToy(policy.config), processor, data)
    args, policy, processor, data = toy_recipe.recipe(
        str(tmp_path / "run2"), max_steps=2, lora={"r": 2, "alpha": 2, "targets": "obs_encoder.0,denoiser.2"}
    )
    train(args, _BypassingToy(policy.config), processor, data)
    assert "not trained: ['obs_encoder.0']" in capsys.readouterr().out


def test_resume_with_parameters_that_never_got_a_gradient(tmp_path):
    """Adapters outside the loss's graph have no optimizer state: the resumed run must not expect any."""
    a, b = tmp_path / "a", tmp_path / "b"
    lora = {"r": 2, "alpha": 2, "targets": "obs_encoder.0,denoiser.2"}
    groups = {"denoiser": 2e-3}  # (two param groups: torch 2.7 loads them group by group, wanting every state)
    args, policy, processor, data = toy_recipe.recipe(str(a), max_steps=4, lora=lora, lr_groups=groups)
    train(args, _BypassingToy(policy.config), processor, data)
    for steps in (2, 4):
        args, policy, processor, data = toy_recipe.recipe(str(b), max_steps=steps, lora=lora, lr_groups=groups)
        train(args, _BypassingToy(policy.config), processor, data)  # the second resumes from b/ckpt/step_000002
    keys = ("step", "loss", "grad_norm")
    assert [[m[k] for k in keys] for m in _metrics(b)] == [[m[k] for k in keys] for m in _metrics(a)]


def test_train_modules_without_gradient_raise(tmp_path):
    args, policy, processor, data = toy_recipe.recipe(
        str(tmp_path / "run"), max_steps=2, train_modules=("obs_encoder",)
    )
    policy.obs_encoder.register_forward_hook(lambda m, a, o: o.detach())
    with pytest.raises(RuntimeError, match=r"train_modules \['obs_encoder'\]"):
        train(args, policy, processor, data)


class _TrainedFrozenToy(ToyPolicy):
    def forward(self, **inputs):
        assert self.frozen_bias.training  # a module trained by `train_modules` leaves eval mode
        return super().forward(**inputs)


def test_train_modules_train_a_frozen_module(tmp_path):
    args, policy, processor, data = toy_recipe.recipe(
        str(tmp_path / "run"), max_steps=3, train_modules=("frozen_bias",)
    )
    policy = _TrainedFrozenToy(policy.config)
    before = policy.frozen_bias.weight.clone()
    train(args, policy, processor, data)
    assert not torch.equal(_full_state(policy)["frozen_bias.weight"], before)


def test_train_modules_must_exist(tmp_path):
    args, policy, processor, data = toy_recipe.recipe(str(tmp_path / "run"), max_steps=1, train_modules=("nope",))
    with pytest.raises(AttributeError, match="nope"):
        train(args, policy, processor, data)


def test_train_modules_with_a_tied_weight(tmp_path):
    """`head.weight` is `denoiser.2.weight` (registered first): the gradient check finds it under either name."""
    args, policy, processor, data = toy_recipe.recipe(str(tmp_path / "run"), max_steps=1, tied=True,
                                                      train_modules=("head",))  # fmt: skip
    train(args, policy, processor, data)
