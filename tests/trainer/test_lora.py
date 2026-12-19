"""LoRA adapters (`openram.trainer.lora`): injection, PEFT's arithmetic, merging."""

from __future__ import annotations

from typing import cast

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from openram.trainer.lora import LoRALinear, apply_lora, merged_weight


class _Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.q, self.o = nn.Linear(8, 8), nn.Linear(8, 8)

    def forward(self, x):
        return self.o(torch.tanh(self.q(x)))


class _Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.Sequential(_Block(), _Block())
        self.head = nn.Linear(8, 3)

    def forward(self, x):
        return self.head(self.blocks(x))


def _lora(net: nn.Module, name: str) -> LoRALinear:
    layer = net.get_submodule(name)
    assert isinstance(layer, LoRALinear)
    return layer


def test_injection_keeps_modules_names_and_outputs():
    torch.manual_seed(0)
    net, x = _Net(), torch.randn(5, 8)
    before, q = net(x), net.get_submodule("blocks.0.q")
    weight = q.weight
    names = apply_lora(net, r=2, alpha=4, targets="q,o", generator=torch.Generator().manual_seed(0))
    assert names == ["blocks.0.q", "blocks.0.o", "blocks.1.q", "blocks.1.o"]
    assert _lora(net, "blocks.0.q") is q and q.weight is weight  # the same objects, in place
    assert not isinstance(net.head, LoRALinear)
    assert {n for n, _ in net.named_parameters()} >= {"blocks.0.q.weight", "blocks.0.q.lora_A.weight",
                                                      "blocks.0.q.lora_B.weight"}  # fmt: skip
    lora = _lora(net, "blocks.0.q")
    assert lora.scaling == 2.0 and lora.lora_A.weight.shape == (2, 8) and lora.lora_B.weight.shape == (8, 2)
    assert torch.equal(net(x), before)  # lora_B starts at zero


def test_forward_is_peft_arithmetic():
    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(8, 4)).bfloat16()
    apply_lora(net, r=2, alpha=6, targets="0", generator=torch.Generator().manual_seed(1))
    lin = _lora(net, "0")
    nn.init.normal_(lin.lora_B.weight)
    x = torch.randn(3, 8, dtype=torch.bfloat16)
    expected = F.linear(x, lin.weight, lin.bias)
    expected += lin.lora_B(lin.lora_A(x.to(lin.lora_A.weight.dtype))) * 3.0  # peft 0.5.0 Linear.forward
    assert lin.lora_A.weight.dtype == torch.bfloat16  # the adapters take the layer's dtype and device
    assert torch.equal(net(x), expected.to(x.dtype))


def test_output_dtype_is_nn_linears_under_autocast():
    net, x = nn.Sequential(nn.Linear(8, 4)), torch.randn(3, 8)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        plain = net(x)
        apply_lora(net, r=2, alpha=2, targets="0", generator=None)
        assert net(x).dtype == plain.dtype == torch.bfloat16 and torch.equal(net(x), plain)


def test_init_is_peft_and_seeded():
    nets = [_Net() for _ in range(2)]
    for net in nets:
        apply_lora(net, r=2, alpha=2, targets="q", generator=torch.Generator().manual_seed(3))
    a = [_lora(net, "blocks.1.q").lora_A.weight for net in nets]
    assert torch.equal(a[0], a[1])
    ref = torch.empty(2, 8)
    nn.init.kaiming_uniform_(ref, a=5**0.5, generator=torch.Generator().manual_seed(3))  # peft: A kaiming, B zeros
    assert torch.equal(_lora(nets[0], "blocks.0.q").lora_A.weight, ref)
    assert not _lora(nets[0], "blocks.0.q").lora_B.weight.any()


@pytest.mark.parametrize(("targets", "error"), [("nope", ValueError), ("q,nope", ValueError), ("blocks", TypeError)])
def test_targets_must_match_plain_linears(targets, error):
    with pytest.raises(error):
        apply_lora(_Net(), r=2, alpha=2, targets=targets, generator=None)


def test_linear_subclasses_are_rejected():
    class Float32Linear(nn.Linear):  # a different forward that LoRA's would silently replace
        pass

    net = _Net()
    net.head = Float32Linear(8, 3)
    with pytest.raises(TypeError, match="head"):
        apply_lora(net, r=2, alpha=2, targets="head", generator=None)


def test_tied_weights_are_rejected():
    net = _Net()
    tied = net.get_parameter("blocks.1.o.weight")  # merged into the export, the delta would reach both layers
    cast(nn.Linear, net.get_submodule("blocks.0.o")).weight = tied
    with pytest.raises(ValueError, match="tied"):
        apply_lora(net, r=2, alpha=2, targets="blocks.1.o", generator=None)


def test_merged_weight_matches_the_adapter():
    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(8, 4))
    apply_lora(net, r=2, alpha=4, targets="0", generator=torch.Generator().manual_seed(0))
    lin = _lora(net, "0")
    nn.init.normal_(lin.lora_B.weight)
    x = torch.randn(3, 8)
    merged = merged_weight(lin.weight, lin.lora_A.weight, lin.lora_B.weight, lin.scaling)
    torch.testing.assert_close(F.linear(x, merged, lin.bias), net(x))


def test_merged_weight_keeps_a_delta_below_bf16_precision():
    weight = torch.ones(1, 1, dtype=torch.bfloat16)  # bf16 spacing at 1: 2**-7
    a, b = torch.ones(1, 1), torch.full((1, 1), 2.0**-10)
    merged = merged_weight(weight, a, b, scaling=1.0)
    assert merged.dtype == torch.float32 and merged.item() == 1 + 2.0**-10


def test_gradients_under_selective_checkpointing_that_keeps_the_base_matmul():
    """The adapter's sum is out of place: a checkpointing policy may keep the base layer's output (Cosmos Policy's)."""
    from torch.utils.checkpoint import CheckpointPolicy, checkpoint, create_selective_checkpoint_contexts

    def keep_matmuls():
        save = {torch.ops.aten.mm.default, torch.ops.aten.addmm.default}
        return create_selective_checkpoint_contexts(
            lambda ctx, func, *a, **k: (
                CheckpointPolicy.MUST_SAVE if func in save else CheckpointPolicy.PREFER_RECOMPUTE
            )
        )

    torch.manual_seed(0)
    net = _Net()
    apply_lora(net, 2, 4.0, "q", torch.Generator().manual_seed(0))
    for name in ("blocks.0.q", "blocks.1.q"):
        torch.nn.init.normal_(_lora(net, name).lora_B.weight)
    x = torch.randn(4, 8)
    grads = []
    for ckpt in (False, True):
        net.zero_grad()
        h = checkpoint(net.blocks, x, use_reentrant=False, context_fn=keep_matmuls) if ckpt else net.blocks(x)
        net.head(h).square().sum().backward()
        grads.append([p.grad.clone() for p in net.parameters() if p.grad is not None])
    assert all(torch.equal(a, b) for a, b in zip(*grads, strict=True))


def test_mixed_dtypes_round_as_peft_in_place_sum():
    torch.manual_seed(0)
    net = _Net().to(torch.bfloat16)
    apply_lora(net, 2, 4.0, "q", torch.Generator().manual_seed(0))
    layer = _lora(net, "blocks.0.q")
    layer.lora_A.float()
    layer.lora_B.float()
    torch.nn.init.normal_(layer.lora_B.weight)
    x = torch.randn(4, 8, dtype=torch.bfloat16)
    expected = F.linear(x, layer.weight, layer.bias)
    expected += layer.lora_B(layer.lora_A(x.float())) * layer.scaling  # peft's in-place sum
    out = layer(x)
    assert out.dtype == torch.bfloat16 and torch.equal(out, expected)
