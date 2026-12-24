"""Training state (DCP) and policy export (`save_pretrained` format) for an FSDP2-sharded policy.

A training state `ckpt/step_<k>/` holds the trainable parameters and optimizer state (`dcp/`, sharded), one RNG file
per rank, `trainer_state.json` and, last, the `.complete` marker. Frozen parameters are not saved: they come from
the recipe. The data position is a function of the step (see `ResumableSampler`).
"""

from __future__ import annotations

import json
import random
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from safetensors.torch import save_file
from torch.distributed.checkpoint.filesystem import FileSystemReader
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_model_state_dict,
    get_optimizer_state_dict,
    set_model_state_dict,
    set_optimizer_state_dict,
)
from torch.distributed.checkpoint.state_dict_loader import load
from torch.distributed.checkpoint.state_dict_saver import save
from torch.distributed.tensor import DTensor

from openram.modeling_utils import WEIGHTS_NAME, PreTrainedPolicy
from openram.processing_utils import PolicyProcessor
from openram.trainer.lora import LoRALinear, merged_weight

COMPLETE = ".complete"
_OPTIONS = StateDictOptions(ignore_frozen_params=True)


class _gloo:
    """DCP's save / load coordination over a fresh gloo group: its plan gather was the only NCCL collective first
    issued hours into a run, and twice took down a healthy run at its first checkpoint (vla0smol_p, 2026-12-20: one
    hang, one `NCCL Error 6` in `gather_object`). The tensors still move through the mesh's NCCL; only the small
    pickled plans go over CPU. Created and destroyed per call (a collective point on every rank)."""

    def __enter__(self) -> dist.ProcessGroup:
        group = dist.new_group(backend="gloo")
        assert isinstance(group, dist.ProcessGroup)
        self.group = group
        return group

    def __exit__(self, *exc: object) -> None:
        dist.destroy_process_group(self.group)


def _state(policy: PreTrainedPolicy, optimizer: torch.optim.Optimizer, ema: dict | None = None) -> dict[str, Any]:
    state = {
        "model": get_model_state_dict(policy, options=_OPTIONS),
        "optim": get_optimizer_state_dict(policy, optimizer, options=_OPTIONS),
    }
    return state | {"ema": ema} if ema is not None else state


def latest_checkpoint(ckpt_root: Path) -> Path | None:
    done = sorted(p.parent for p in ckpt_root.glob(f"step_*/{COMPLETE}"))
    return done[-1] if done else None


def save_checkpoint(
    path: Path, policy: PreTrainedPolicy, optimizer: torch.optim.Optimizer, meta: dict, ema: dict | None = None
) -> None:
    """Save the training state (and the EMA weights, if any) to `path`."""
    rank = dist.get_rank()
    path.mkdir(parents=True, exist_ok=True)
    if torch.cuda.is_available():  # DCP's planning gathers make NCCL allocate point-to-point buffers outside the
        torch.cuda.empty_cache()  # caching allocator: with its blocks cached up to the GPU's size, that failed
    with _gloo() as group:
        save(_state(policy, optimizer, ema), checkpoint_id=path / "dcp", process_group=group)
    rng = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        rng["cuda"] = torch.cuda.get_rng_state()
    torch.save(rng, path / f"rng_rank{rank}.pt")
    dist.barrier()
    if rank == 0:
        (path / "trainer_state.json").write_text(json.dumps(meta, indent=2) + "\n")
        (path / COMPLETE).touch()
    dist.barrier()


def prune(root: Path, keep: int | None) -> None:
    """Delete all but the newest `keep` `step_*` directories under `root` (None: keep all). Rank 0."""
    saved = sorted(root.glob("step_*"))
    for old in saved[: max(len(saved) - keep, 0)] if keep is not None else []:
        shutil.rmtree(old)


def load_checkpoint(
    path: Path, policy: PreTrainedPolicy, optimizer: torch.optim.Optimizer, ema: dict | None = None
) -> dict:
    """Restore the training state saved by `save_checkpoint` (`ema` in place); return its `trainer_state.json`."""
    state = _state(policy, optimizer, ema)
    # A parameter that never got a gradient (outside the loss's graph) has no optimizer state: keep it without one, as
    # in the run that saved it (its fresh state stands in while loading: torch 2.7 wants every trainable parameter's).
    saved = FileSystemReader(path / "dcp").read_metadata().state_dict_metadata
    optim = state["optim"]["state"]
    absent = {n: optim.pop(n) for n, s in list(optim.items()) if any(f"optim.state.{n}.{k}" not in saved for k in s)}
    with _gloo() as group:
        load(state, checkpoint_id=path / "dcp", process_group=group)
    # Frozen parameters are absent; `load` already raised if a trainable one was missing.
    set_model_state_dict(policy, state["model"], options=StateDictOptions(ignore_frozen_params=True, strict=False))
    set_optimizer_state_dict(policy, optimizer, {**state["optim"], "state": optim | absent}, options=_OPTIONS)
    for name in absent:
        optimizer.state.pop(policy.get_parameter(name))
    rng = torch.load(path / f"rng_rank{dist.get_rank()}.pt", weights_only=False)
    random.setstate(rng["python"])
    np.random.set_state(rng["numpy"])
    torch.set_rng_state(rng["torch"])
    if "cuda" in rng:
        torch.cuda.set_rng_state(rng["cuda"])
    return json.loads((path / "trainer_state.json").read_text())


def export_policy(
    path: Path,
    policy: PreTrainedPolicy,
    processor: PolicyProcessor,
    dtype: torch.dtype | None,
    float32: frozenset[str] = frozenset(),
) -> None:
    """Write `policy` (every parameter, sharded or replicated, cast to the compute `dtype` if given — the float32
    masters and the frozen weights torch 2.6's fallback shards as float32 alike; those named in `float32`, the ones
    the policy computes in float32, stay float32) and `processor` for `from_pretrained`. A tied weight (one parameter under several names) is written once, under the name safetensors'
    `save_model` keeps (the first in sorted order), as `save_pretrained` writes it. LoRA adapters are written merged
    into their layers' weights, in float32 (see `merged_weight`)."""
    params = {n for n, _ in policy.named_parameters(remove_duplicate=False)}
    names: dict[int, list[str]] = {}
    for name, value in policy.state_dict(keep_vars=True).items():
        names.setdefault(id(value), []).append(name)
    kept = {min(group) for group in names.values()}
    loras = {n: m for n, m in policy.named_modules() if isinstance(m, LoRALinear)}  # adapters merged into the weights
    adapters = {f"{n}.lora_{x}.weight" for n in loras for x in "AB"}
    full = lambda t: t.full_tensor() if isinstance(t, DTensor) else t  # noqa: E731 (collective: every rank runs it)
    weights = {}
    for name, value in policy.state_dict().items():
        if name not in kept or name in adapters:
            continue
        value = full(value)
        if name.endswith(".weight") and (m := loras.get(name.removesuffix(".weight"))) is not None:
            value = merged_weight(value, full(m.lora_A.weight), full(m.lora_B.weight), m.scaling)  # (float32)
        elif name in params and dtype is not None and name not in float32:
            value = value.to(dtype)
        if dist.get_rank() == 0:
            weights[name] = value.detach().to("cpu", copy=True).contiguous()
    if dist.get_rank() == 0:
        processor.save_pretrained(path)
        policy.config.save_pretrained(path)
        save_file(weights, str(path / WEIGHTS_NAME))
    dist.barrier()
