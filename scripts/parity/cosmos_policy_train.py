"""Cosmos Policy training-step parity (docs/models/cosmos_policy.md).

  ref    (envs/cosmos_ref, cwd = the reference repo): a batch of the reference's LIBERO dataset (a demo, a successful and
         a failed rollout sample), cast to bf16 as its `LowPrecisionCallback`; the reference model (training config,
         one GPU, no FSDP) from the released checkpoint; `training_step` + backward with seeded RNGs -> --out (batch,
         loss, x0 / xt / sigma / prediction, every parameter gradient).
  ours   (envs/cosmos_parity): the same batch through `CosmosPolicy.forward` + backward -> --out.
  compare ref.pt ours.pt: bitwise.

adam   (envs/cosmos_ref): Transformer Engine 2.2's FusedAdam with master weights (the reference's optimizer,
       `_src/imaginaire/utils/fused_adam.py`) vs float32 re-expressions, on random bf16 parameters and gradients.
"""

from __future__ import annotations

import argparse
import itertools
import os
import sys
from pathlib import Path

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel


def fma(a, b, c):
    return (a.double() * b.double() + c.double()).float()


def adam_variant(p, g, m, v, step, lr, beta1, beta2, eps, decay, choice):
    """One TE `AdamCapturableMasterFunctor` (adamw) update in float32 with the FMA contractions picked by `choice`."""
    f = torch.float32
    b1, b2 = torch.tensor(beta1, dtype=f), torch.tensor(beta2, dtype=f)
    om1, om2 = 1 - b1, 1 - b2
    m_fma, v_fma, upd_fma, p_fma, pow64 = choice
    m = fma(b1, m, om1 * g) if m_fma == 0 else fma(om1, g, b1 * m) if m_fma == 1 else b1 * m + om1 * g
    gg = om2 * g * g
    v = fma(b2, v, gg) if v_fma == 0 else fma(om2 * g, g, b2 * v) if v_fma == 1 else b2 * v + gg
    if pow64:
        bc1, bc2 = 1 - torch.tensor(beta1**step, dtype=f), 1 - torch.tensor(beta2**step, dtype=f)
    else:
        bc1, bc2 = 1 - b1**step, 1 - b2**step
    ratio = (m / bc1) / (torch.sqrt(v / bc2) + torch.tensor(eps, dtype=f))
    decay_t = torch.tensor(decay, dtype=f)
    update = fma(decay_t, p, ratio) if upd_fma else ratio + decay_t * p
    p = fma(-lr, update, p) if p_fma else p - lr * update
    return p, m, v


def adam(args) -> None:
    sys.path.insert(0, os.getcwd())
    from cosmos_policy._src.imaginaire.utils.fused_adam import FusedAdam

    torch.manual_seed(0)
    n = 1 << 20
    params = [torch.nn.Parameter((torch.randn(n, device="cuda") * 0.05).to(torch.bfloat16))]
    opt = FusedAdam(params, lr=1e-4, betas=(0.9, 0.99), eps=1e-8, weight_decay=0.1, capturable=True,
                    master_weights=True)  # fmt: skip
    lrs = [1e-4 * 1e-6, 1e-4 * 0.001, 1e-4 * 0.5]
    grads = [(torch.randn(n, device="cuda") * s).to(torch.bfloat16) for s in (1e-3, 3e-2, 1.0)]
    master = params[0].detach().float().clone()
    states = {c: (master.clone(), torch.zeros(n, device="cuda"), torch.zeros(n, device="cuda"))
              for c in itertools.product(range(3), range(3), range(2), range(2), range(2))}  # fmt: skip
    for step, (lr, g) in enumerate(zip(lrs, grads, strict=True), start=1):
        for group in opt.param_groups:
            group["lr"] = torch.tensor(lr, dtype=torch.float32, device="cuda")
        params[0].grad = g.clone()
        opt.step()
        ref_master = opt.param_groups_master[0]["params"][0]
        ref_m, ref_v = opt.state[params[0]]["exp_avg"], opt.state[params[0]]["exp_avg_sq"]
        lr_t = torch.tensor(lr, dtype=torch.float32, device="cuda")
        for c, (p, m, v) in states.items():
            states[c] = adam_variant(p, g.float(), m, v, step, lr_t, 0.9, 0.99, 1e-8, 0.1, c)
        good = [c for c, (p, m, v) in states.items()
                if torch.equal(p, ref_master) and torch.equal(m, ref_m) and torch.equal(v, ref_v)]  # fmt: skip
        print(f"step {step}: {len(good)} exact variants {good[:8]}")
        best = min(states, key=lambda c: int((states[c][0] != ref_master).sum()))
        print("  fewest master diffs:", best, int((states[best][0] != ref_master).sum()),
              "m", int((states[best][1] != ref_m).sum()), "v", int((states[best][2] != ref_v).sum()))  # fmt: skip
        assert torch.equal(params[0].detach(), ref_master.to(torch.bfloat16))


SEED = 1
# Both sides: memory-efficient attention, whose backward is deterministic under `use_deterministic_algorithms`; flash
# attention's (the reference's choice on A100) accumulates dQ with float atomics: its gradients differ run to run.
BACKEND = getattr(SDPBackend, os.environ.get("COSMOS_SDPA", "MATH"))


def ref(args) -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import cosmos_policy_infer as infer

    os.environ["BASE_DATASETS_DIR"] = str(infer.OPENRAM / "data")
    os.environ["DEBUGGING"] = "True"  # the dataset loads only its first demo file (all rollouts stay lazy)
    infer.patch_hf()
    sys.path.insert(0, os.getcwd())
    import random

    import numpy as np
    from cosmos_policy._src.imaginaire.lazy_config import instantiate
    from cosmos_policy._src.imaginaire.utils import misc
    from cosmos_policy._src.predict2.utils.model_loader import load_model_from_checkpoint
    from torch.utils.data import default_collate

    model, config = load_model_from_checkpoint("cosmos_predict2_2b_480p_libero", str(infer.CKPT),
                                               "cosmos_policy/config/config.py", load_ema_to_reg=False)  # fmt: skip
    model.train()
    # Its trainer runs cuDNN with `benchmark` (timed algorithm choice: not reproducible run to run): both sides use
    # deterministic cuDNN instead. TF32 stays on, as the model loader sets it.
    torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic = False, True
    torch.use_deterministic_algorithms(True, warn_only=True)  # flash attention's dQ: no atomics (see `deterministic`)
    dataset = instantiate(config.dataloader_train.dataset)
    n_demo, n_success = dataset.adjusted_demo_count, dataset.adjusted_success_rollout_count
    torch.manual_seed(0)
    random.seed(0)
    samples = [dataset[i] for i in (5, n_demo + 7, n_demo + n_success + 11)]
    batch = misc.to(default_collate(samples), device="cuda")
    batch = {k: v.to(torch.bfloat16) if torch.is_tensor(v) and v.is_floating_point() else v for k, v in batch.items()}
    saved = {k: v.clone().cpu() if torch.is_tensor(v) else v for k, v in batch.items()}
    saved["video_stride"] = batch["video"].stride()
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    import cosmos_policy._src.predict2.networks.attention as attention_module

    attention_module.sdpa_kernel = lambda backends, **kw: sdpa_kernel(BACKEND)  # its attention picks flash first
    out, loss = model.training_step(batch, 0)
    loss.backward()
    grads = {n.replace("_checkpoint_wrapped_module.", ""): p.grad.detach().cpu().clone()
             for n, p in model.net.named_parameters() if p.grad is not None}  # fmt: skip
    rec = {k: out[k].detach().cpu() for k in ("x0", "xt", "sigma")} | {"pred": out["model_pred"].x0.detach().cpu()}
    torch.save({"batch": saved, "loss": loss.detach().cpu(), "rec": rec, "grads": grads}, args.out)
    print("loss", loss.item(), "masks", [batch[k].tolist() for k in ("rollout_data_mask", "world_model_sample_mask",
                                                                      "value_function_sample_mask")])  # fmt: skip


def ours(args) -> None:
    import random

    import numpy as np

    from openram.models.cosmos_policy import CosmosPolicy

    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic = False, True
    torch.use_deterministic_algorithms(True, warn_only=True)
    data = torch.load(args.ref, weights_only=False)
    b = {k: v.cuda() if torch.is_tensor(v) else v for k, v in data["batch"].items()}
    assert b["video"].is_contiguous() and b["video"].stride() == tuple(data["batch"]["video_stride"])
    if "COSMOS_CTAS_PER_SM" in os.environ:  # probing TE's RMSNorm backward grid
        from openram.models.backbone.cosmos_predict2 import dit

        dit.TE_RMSNORM_BWD_CTAS_PER_SM = int(os.environ["COSMOS_CTAS_PER_SM"])
    policy = CosmosPolicy.from_pretrained(args.ckpt, dtype=torch.bfloat16, device="cuda").train()
    rec = {}
    denoise = policy.denoise

    def denoise_hook(xt, sigma, *a):
        rec["xt"], rec["sigma"] = xt.detach().cpu(), sigma.detach().cpu()
        out = denoise(xt, sigma, *a)
        rec["pred"] = out.detach().cpu()
        return out

    policy.denoise = denoise_hook
    inputs = {"video": b["video"], "text_embeddings": b["t5_text_embeddings"], "actions": b["actions"],
              "proprio": b["proprio"], "future_proprio": b["future_proprio"], "value": b["value_function_return"],
              "world_model": b["world_model_sample_mask"], "value_sample": b["value_function_sample_mask"]}  # fmt: skip
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)

    def with_sdpa(forward):  # the DiT's attention only, as the reference's patch (its VAE keeps its SDPA)
        def wrapped(*a, **kw):  # per block: the activation checkpointing's recomputation runs it again
            with sdpa_kernel(BACKEND):
                return forward(*a, **kw)

        return wrapped

    for block in policy.net.blocks:
        block.forward = with_sdpa(block.forward)
    out = policy(**inputs)
    out.loss.backward()
    grads = {n.removeprefix("net."): p.grad.detach().cpu().clone() for n, p in policy.named_parameters()
             if p.grad is not None}  # fmt: skip
    torch.save({"loss": out.loss.detach().cpu(), "rec": rec, "grads": grads}, args.out)
    print("loss", out.loss.item())


def compare(args) -> None:
    a, b = torch.load(args.ref, weights_only=False), torch.load(args.ours, weights_only=False)
    print("loss", a["loss"].item(), b["loss"].item(), "identical:", torch.equal(a["loss"], b["loss"]))
    for k in ("xt", "sigma", "pred"):
        x, y = a["rec"][k], b["rec"][k]
        print(k, x.dtype, y.dtype, "identical:", x.shape == y.shape and torch.equal(x.float(), y.float()))
    same = [n for n in a["grads"] if n in b["grads"] and torch.equal(a["grads"][n], b["grads"][n])]
    print(f"grads: {len(same)} / {len(a['grads'])} identical (ours {len(b['grads'])})")
    diff = [n for n in a["grads"] if n not in same]
    for n in diff[:12]:
        x, y = a["grads"][n].double(), b["grads"].get(n)
        print(" ", n, "max |diff|", (x - y.double()).abs().max().item() if y is not None else "missing",
              "max |g|", x.abs().max().item())  # fmt: skip


def deterministic() -> None:
    """Both sides: flash attention's backward accumulates dQ with float atomics (run-to-run different sums) unless torch
    runs deterministic algorithms; cuBLAS then needs a fixed workspace."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def dgamma_probe() -> None:
    """(envs/cosmos_ref) TE's RMSNorm weight gradient for 128 columns vs `rms_norm`'s with each candidate occupancy of
    TE's backward kernel (`TE_RMSNORM_BWD_CTAS_PER_SM`), over many random draws (bf16 rounding hides most orders)."""
    import transformer_engine as te_

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import cosmos_policy_infer as infer

    dit = infer._load_dit_module()
    torch.manual_seed(0)
    norm = te_.pytorch.RMSNorm(128, eps=1e-6).to("cuda", torch.bfloat16)
    counts = dict.fromkeys(range(1, 33), 0)
    for trial in range(20):
        rows = (3, 1764 * 16) if trial % 2 else (3, 512 * 16)
        x = (torch.randn(*rows, 128, device="cuda") * 3).to(torch.bfloat16).requires_grad_()
        dz = (torch.randn(*rows, 128, device="cuda") * 10 ** -(trial % 4)).to(torch.bfloat16)
        norm.weight.grad = None
        norm(x).backward(dz)
        for c in counts:
            dit.TE_RMSNORM_BWD_CTAS_PER_SM = c
            w = norm.weight.detach().clone().requires_grad_()
            dit.rms_norm(x.detach(), w).backward(dz)
            counts[c] += int((w.grad != norm.weight.grad).sum())
    print({c: n for c, n in counts.items() if n < 50})


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("adam")
    sub.add_parser("dgamma_probe")
    r = sub.add_parser("ref")
    r.add_argument("--out", required=True)
    o = sub.add_parser("ours")
    o.add_argument("--ref", required=True)
    o.add_argument("--ckpt", required=True)
    o.add_argument("--out", required=True)
    c = sub.add_parser("compare")
    c.add_argument("ref")
    c.add_argument("ours")
    args = p.parse_args()
    deterministic()
    {"adam": adam, "dgamma_probe": lambda a: dgamma_probe(), "ref": ref, "ours": ours, "compare": compare}[args.cmd](
        args
    )


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    main()
