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

from actionkit.modeling_utils import WEIGHTS_NAME, PreTrainedPolicy
from actionkit.processing_utils import PolicyProcessor

COMPLETE = ".complete"
_OPTIONS = StateDictOptions(ignore_frozen_params=True)


def _state(policy: PreTrainedPolicy, optimizer: torch.optim.Optimizer) -> dict[str, Any]:
    return {
        "model": get_model_state_dict(policy, options=_OPTIONS),
        "optim": get_optimizer_state_dict(policy, optimizer, options=_OPTIONS),
    }


def latest_checkpoint(ckpt_root: Path) -> Path | None:
    done = sorted(p.parent for p in ckpt_root.glob(f"step_*/{COMPLETE}"))
    return done[-1] if done else None


def save_checkpoint(path: Path, policy: PreTrainedPolicy, optimizer: torch.optim.Optimizer, meta: dict) -> None:
    """Save the training state to `path`, then delete the other training states next to it."""
    rank = dist.get_rank()
    path.mkdir(parents=True, exist_ok=True)
    save(_state(policy, optimizer), checkpoint_id=path / "dcp")
    rng = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        rng["cuda"] = torch.cuda.get_rng_state()
    torch.save(rng, path / f"rng_rank{rank}.pt")
    dist.barrier()
    if rank == 0:
        (path / "trainer_state.json").write_text(json.dumps(meta, indent=2) + "\n")
        (path / COMPLETE).touch()
        for old in path.parent.glob("step_*"):
            if old != path:
                shutil.rmtree(old)
    dist.barrier()


def load_checkpoint(path: Path, policy: PreTrainedPolicy, optimizer: torch.optim.Optimizer) -> dict:
    """Restore the training state saved by `save_checkpoint`; return its `trainer_state.json`."""
    state = _state(policy, optimizer)
    load(state, checkpoint_id=path / "dcp")
    # Frozen parameters are absent; `load` already raised if a trainable one was missing.
    set_model_state_dict(policy, state["model"], options=StateDictOptions(ignore_frozen_params=True, strict=False))
    set_optimizer_state_dict(policy, optimizer, state["optim"], options=_OPTIONS)
    rng = torch.load(path / f"rng_rank{dist.get_rank()}.pt", weights_only=False)
    random.setstate(rng["python"])
    np.random.set_state(rng["numpy"])
    torch.set_rng_state(rng["torch"])
    if "cuda" in rng:
        torch.cuda.set_rng_state(rng["cuda"])
    return json.loads((path / "trainer_state.json").read_text())


def export_policy(path: Path, policy: PreTrainedPolicy, processor: PolicyProcessor, dtype: torch.dtype) -> None:
    """Write `policy` (sharded weights cast to the compute `dtype`) and `processor` for `from_pretrained`."""
    weights = {}
    for name, value in policy.state_dict().items():
        if isinstance(value, DTensor):
            value = value.full_tensor().to(dtype)  # collective: every rank runs it
        if dist.get_rank() == 0:
            weights[name] = value.detach().to("cpu", copy=True).contiguous()
    if dist.get_rank() == 0:
        processor.save_pretrained(path)
        policy.config.save_pretrained(path)
        save_file(weights, str(path / WEIGHTS_NAME))
    dist.barrier()
