"""LoRA adapters on `nn.Linear` layers, as PEFT adds them (`TrainingArguments.lora`).

`apply_lora` turns the matched layers into `LoRALinear` in place: the same module objects, weights and names, with
`lora_A` / `lora_B` added (A Kaiming-uniform, B zero: the policy's outputs are unchanged at the start). The trainer
exports the adapters merged into the weights (`merged_weight`), so a LoRA-trained policy loads as the plain one.
"""

from __future__ import annotations

import collections
import functools
import math
from typing import cast

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils import skip_init


class LoRALinear(nn.Linear):
    lora_A: nn.Linear
    lora_B: nn.Linear
    scaling: float

    # Adapted from peft 0.5.0 (Apache-2.0) tuners/lora.py Linear.forward: one adapter, not merged, no dropout; the
    # output in F.linear's dtype, as nn.Linear's (peft casts it to the input's dtype: the same but under autocast).
    # The sum is out of place (peft's `+=`: the same values and dtype), as selective activation checkpointing may keep
    # the base matmul's output: added to in place, torch raises if the kept tensor is the output itself (2-D inputs),
    # and if it is a view (3-D inputs: the Cosmos DiT) the recomputation sees the delta twice, silently.
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        result = F.linear(x, self.weight, bias=self.bias)
        x = x.to(self.lora_A.weight.dtype)
        return (result + self.lora_B(self.lora_A(x)) * self.scaling).to(result.dtype)


def apply_lora(module: nn.Module, r: int, alpha: float, targets: str, generator: torch.Generator | None) -> list[str]:
    """Add rank-`r` adapters (scaling `alpha / r`) to the layers named by `targets` (comma-separated, PEFT's
    `target_modules`: a layer's full name or its last components); returns their names. Only plain `nn.Linear`
    layers: a subclass's own forward (another dtype, a fused path) would be replaced silently."""
    keys = targets.split(",")
    match = lambda n, k: n == k or n.endswith("." + k)  # noqa: E731
    names = [n for n, _ in module.named_modules() if n and any(match(n, k) for k in keys)]
    if unmatched := [k for k in keys if not any(match(n, k) for n in names)]:
        raise ValueError(f"LoRA targets {unmatched} match no module")
    uses = collections.Counter(id(p) for _, p in module.named_parameters(remove_duplicate=False))
    for name in names:
        layer = module.get_submodule(name)
        if type(layer) is not nn.Linear:
            raise TypeError(f"LoRA target {name} is a {type(layer).__name__}, not an nn.Linear")
        if uses[id(layer.weight)] > 1:  # merged into the export, the delta would reach the weight's other users too
            raise ValueError(f"LoRA target {name}'s weight is tied to another parameter name")
        layer.__class__ = LoRALinear  # in place: parents, hooks, mode and parameters stay as they are
        lora = cast(LoRALinear, layer)
        new = functools.partial(skip_init, nn.Linear, bias=False, device=lora.weight.device, dtype=lora.weight.dtype)
        lora.lora_A = cast(nn.Linear, new(lora.in_features, r))  # (skip_init: no draw from the global RNG)
        lora.lora_B = cast(nn.Linear, new(r, lora.out_features))
        lora.scaling = alpha / r
        a = torch.empty(r, lora.in_features)
        nn.init.kaiming_uniform_(a, a=math.sqrt(5), generator=generator)  # peft's reset_lora_parameters
        with torch.no_grad():
            lora.lora_A.weight.copy_(a)
            lora.lora_B.weight.zero_()
    return names


def merged_weight(weight: torch.Tensor, a: torch.Tensor, b: torch.Tensor, scaling: float) -> torch.Tensor:
    """`weight` + `scaling` * B @ A (peft's `get_delta_weight`), in float64 (no TF32, whatever the global setting),
    returned in float32 or `weight`'s dtype if wider: a bf16 base would round away a delta below its precision, which
    training kept (the adapters run beside the frozen weight)."""
    out = torch.promote_types(weight.dtype, torch.float32)
    return (weight.double() + (b.double() @ a.double()) * scaling).to(out)
