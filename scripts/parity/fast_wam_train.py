"""FastWAM one-step training parity on the real from-scratch init: the reference `FastWAMOptionalIDM.training_loss`
(task libero_optional_idm_2cam224_1e-4, built by its own `create_fastwam_optional_idm` in bf16) vs our
`FastWAMPolicy` loss (its forward with the text context precomputed by our UMT5, as the reference trains on a
cache of the same encoder's outputs) with the same weights, batch and seed; then one optimizer step on each side's
gradients with the reference's semantics (see fast_wam_train_ds.py): bf16 weights and gradients, float32 master
weights stepped by torch AdamW(betas 0.9/0.95, wd 1e-2, lr of the warmup schedule at step 0), no clipping.

Runs on one shared GPU within 48 GiB in the `fastwam_ref` env (the reference first, then ours; trainable weights and
gradients ~12 GB each in bf16, plus the VAE and activations):
  python scripts/parity/fast_wam_train.py <fast_wam_data.pt> <ActionDiT backbone.pt> <report.json>
`<fast_wam_data.pt>`: canonical LIBERO samples from `fast_wam_data.py dump`; `<backbone.pt>`: the reference's
preprocess_action_dit_backbone.py output (see fast_wam_train_init.py). Also reports memory and time of each side's
(cold, first) training step and of UMT5 on 16 prompts.
"""

from __future__ import annotations

import functools
import json
import math
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch
from fastwam.trainer import Wan22Trainer
from fastwam.utils.config_resolvers import register_default_resolvers
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate

from openram.models.backbone.wan.vae import WanVAE
from openram.models.fast_wam import FastWAMConfig, FastWAMPolicy, FastWAMProcessor
from openram.models.fast_wam.convert_fast_wam_checkpoint import (
    convert_state_dict,
    released_norm_stats,
    vae_and_text_encoder_state_dict,
)

RECORDS = (1, 4, 7, 9)  # fast_wam_data.py SAMPLES: no padding, and padded actions / future frames
SEED = 42
STATS = "yuanty/fastwam/libero_optional_idm_2cam224_dataset_stats.json"
TOKENIZER = "Wan-AI/Wan2.1-T2V-1.3B/google/umt5-xxl/tokenizer.json"
GB = 2**30


def max_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    return (a.float() - b.float()).abs().max().item()


def first_lr(num_samples: int) -> float:
    """The reference trainer's lr at step 0: batch 16 x 8 GPUs, 10 epochs, 5% linear warmup then cosine."""
    total = math.ceil(num_samples / (16 * 8)) * 10
    opt = torch.optim.AdamW([torch.zeros(1)], lr=1e-4)
    Wan22Trainer._build_scheduler(
        SimpleNamespace(optimizer=opt, learning_rate=1e-4), "cosine", total, int(total * 0.05)
    )
    return opt.param_groups[0]["lr"]


def adamw_step(param: torch.Tensor, grad: torch.Tensor, lr: float) -> torch.Tensor:
    """One step of the reference's optimizer on one parameter: float32 master from the bf16 weight, torch AdamW."""
    master = param.float().clone()
    master.grad = grad.float()
    torch.optim.AdamW([master], lr=lr, weight_decay=1e-2, betas=(0.9, 0.95)).step()
    return master


def training_step(fn) -> tuple[tuple, dict]:
    """Run `fn() -> (loss, parts)` and its backward; time and memory (GiB) beyond what was allocated before."""
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    static, t0 = torch.cuda.memory_allocated(), time.perf_counter()
    torch.manual_seed(SEED)
    loss, parts = fn()
    retained = torch.cuda.memory_allocated() - static  # activations saved for backward
    loss.backward()
    torch.cuda.synchronize()
    stats = {
        "seconds": time.perf_counter() - t0,
        "forward_retained_gb": retained / GB,
        "step_peak_gb": (torch.cuda.max_memory_allocated() - static) / GB,
        "static_gb": static / GB,
    }
    return (loss, parts), stats


def main() -> None:
    samples_path, backbone, out = sys.argv[1:]
    # Both sides deterministic: by default the backward of the action expert's cross-attention (32 queries x 129
    # context keys, memory-efficient SDPA with a mask) accumulates dQ with atomics, so even one implementation
    # differs from itself run to run.
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"  # required by it; read when cuBLAS is first used
    torch.use_deterministic_algorithms(True)
    torch.cuda.set_per_process_memory_fraction(
        48 * GB / torch.cuda.get_device_properties(0).total_memory
    )  # shared GPU
    models = os.environ["DIFFSYNTH_MODEL_BASE_PATH"]
    report: dict = {"records": RECORDS, "seed": SEED}

    def log(stage: str, **kw):
        kw = {k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in kw.items()}
        print(f"[{stage}]", json.dumps(kw), flush=True)

    # ---- batch: our processor on canonical samples; text context from our UMT5 (the reference trains on a cache
    # of the same encoder's outputs, padded positions zeroed and the mask all ones) ----------------------------------
    config = FastWAMConfig()
    processor = FastWAMProcessor(
        config, released_norm_stats(f"{models}/{STATS}", "libero"), tokenizer_file=f"{models}/{TOKENIZER}"
    )
    records = torch.load(samples_path, weights_only=False)
    inputs = processor([records[i]["sample"] for i in RECORDS], mode="train")
    inputs = {k: v.cuda() for k, v in inputs.items()}
    with torch.device("meta"):
        policy = FastWAMPolicy(config)
    policy.vae = WanVAE(config.vae_dim, config.vae_dec_dim).requires_grad_(False)  # real: non-persistent buffers
    policy.load_state_dict(vae_and_text_encoder_state_dict(models), strict=False, assign=True)
    policy.text_encoder.to("cuda", torch.bfloat16)
    context = policy.encode_text(inputs["text_ids"], inputs["text_mask"])
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    policy.encode_text(inputs["text_ids"].repeat(4, 1), inputs["text_mask"].repeat(4, 1))
    torch.cuda.synchronize()
    report["t5"] = {
        "seconds_batch16": time.perf_counter() - t0,
        "weights_gb": 2 * sum(p.numel() for p in policy.text_encoder.parameters()) / GB,
    }
    policy.text_encoder.to("cpu")
    video = inputs["video"].to(torch.bfloat16)
    sample = {
        "video": video, "action": inputs["action"], "action_is_pad": inputs["action_is_pad"],
        "image_is_pad": inputs["frame_is_pad"], "proprio": inputs["proprio"][:, None],
        "context": context, "context_mask": torch.ones(context.shape[:2], dtype=torch.bool, device="cuda"),
    }  # fmt: skip

    # ---- reference ----------------------------------------------------------------------------------------------
    register_default_resolvers()
    with initialize_config_dir(
        config_dir=f"{os.environ['OPENRAM_ROOT']}/third_party/FastWAM/configs", version_base="1.3"
    ):
        cfg = compose(
            "train.yaml",
            overrides=["task=libero_optional_idm_2cam224_1e-4", f"model.action_dit_pretrained_path={backbone}"],
        )
    ref = instantiate(cfg.model, model_dtype=torch.bfloat16, device="cuda")
    Wan22Trainer._apply_dit_only_train_mode(ref)
    trainable = {n: p for n, p in ref.named_parameters() if p.requires_grad}
    report["reference_trainable"] = {"tensors": len(trainable), "params": sum(p.numel() for p in trainable.values())}
    report["reference_trainable_prefixes"] = sorted({n.split(".")[0] for n in trainable})
    report["reference_dtypes"] = sorted({str(p.dtype) for p in ref.parameters()})
    report["reference_text_encoder_loaded"] = ref.text_encoder is not None
    init = convert_state_dict(
        {"mot": ref.mot.state_dict(), "proprio_encoder": ref.proprio_encoder.state_dict()}
    )  # the reference's init, incl. its default-init layers
    init = {k: v.detach().cpu().clone() for k, v in init.items()}
    with torch.no_grad():
        ref_latents = ref._encode_video_latents(video)
    (ref_loss, ref_parts), report["reference_step"] = training_step(functools.partial(ref.training_loss, sample))
    ref_grads = convert_state_dict(
        {
            "mot": {n: p.grad for n, p in ref.mot.named_parameters()},
            "proprio_encoder": {n: p.grad for n, p in ref.proprio_encoder.named_parameters()},
        }
    )
    ref_grads = {k: v.cpu() for k, v in ref_grads.items()}
    report["reference_loss"] = {
        "total": ref_loss.item(),
        "video": ref_parts["loss_video"],
        "action": ref_parts["loss_action"],
    }
    log("reference", **report["reference_loss"])
    del ref, trainable, ref_loss
    torch._dynamo.reset()  # the reference's cudagraph-compiled VAE encoder holds GPU memory
    torch.cuda.empty_cache()

    # ---- ours ---------------------------------------------------------------------------------------------------
    policy.load_state_dict({f"core.{k}": v for k, v in init.items()}, strict=False, assign=True)
    policy.to_dtype(torch.bfloat16).train()
    policy.core.cuda(), policy.vae.cuda()  # the text encoder stays on the CPU: the context is precomputed, as above
    ours_trainable = {n.removeprefix("core."): p for n, p in policy.named_parameters() if p.requires_grad}
    report["ours_trainable_equals_reference"] = set(ours_trainable) == set(ref_grads)
    with torch.no_grad():
        latents = policy.vae.encode(video)
    report["latents_max_abs_diff"] = max_diff(latents, ref_latents)
    idm = []  # the per-sample IDM mask the loss draws
    joint_forward = policy.core.joint_forward
    policy.core.joint_forward = lambda *a: idm.append(a[-1].tolist()) or joint_forward(*a)

    def ours_loss():
        """`FastWAMPolicy.forward` with the precomputed text context (as the reference's `build_inputs`); on the
        reference's latents if the VAEs differ, to isolate the network."""
        with torch.no_grad():
            x = policy.vae.encode(video) if report["latents_max_abs_diff"] == 0 else ref_latents
        ctx = policy.core.context(context, inputs["proprio"])
        action = inputs["action"].to(torch.bfloat16)
        return policy.core.loss(x, ctx, action, inputs["action_is_pad"], inputs["frame_is_pad"])

    (loss, parts), report["ours_step"] = training_step(ours_loss)
    report["idm_mask_per_sample"] = idm[0]
    report["ours_loss"] = {"total": loss.item(), "video": parts["video"].item(), "action": parts["action"].item()}
    report["loss_abs_diff"] = {
        k: abs(report["ours_loss"][k] - report["reference_loss"][k]) for k in ("total", "video", "action")
    }
    log("ours", **report["ours_loss"])

    # ---- gradients and one optimizer step -------------------------------------------------------------------------
    lr = first_lr(json.loads(Path(f"{models}/{STATS}").read_text())["num_transition"])
    report["lr_step0"] = lr
    grads, step = {}, {"bf16_params_differing": 0, "bf16_params_changed": 0, "numel": 0, "master_max_abs_diff": 0.0}
    sq_diff = sq_ref = 0.0
    for name, p in ours_trainable.items():
        g, rg = p.grad, ref_grads[name].cuda()
        d = (g.float() - rg.float()).abs()
        grads[name] = {
            "max_abs": d.max().item(),
            "ref_max_abs": rg.float().abs().max().item(),
            "equal": torch.equal(g, rg),
        }
        sq_diff += d.double().square().sum().item()
        sq_ref += rg.double().square().sum().item()
        p0 = init[name].cuda()
        m_ours, m_ref = adamw_step(p0, g, lr), adamw_step(p0, rg, lr)
        step["master_max_abs_diff"] = max(step["master_max_abs_diff"], max_diff(m_ours, m_ref))
        step["bf16_params_differing"] += (m_ours.to(torch.bfloat16) != m_ref.to(torch.bfloat16)).sum().item()
        step["bf16_params_changed"] += (m_ref.to(torch.bfloat16) != p0).sum().item()
        step["numel"] += p0.numel()
    worst = max(grads, key=lambda n: grads[n]["max_abs"])
    report["grads"] = {
        "tensors": len(grads),
        "tensors_bit_equal": sum(v["equal"] for v in grads.values()),
        "max_abs_diff": grads[worst]["max_abs"],
        "worst_tensor": worst,
        "worst_tensor_ref_max_abs": grads[worst]["ref_max_abs"],
        "global_relative_l2": math.sqrt(sq_diff / sq_ref),
    }
    report["after_step"] = step
    report["per_tensor_grad_max_abs_diff"] = {n: v["max_abs"] for n, v in grads.items() if not v["equal"]}
    log("grads", **report["grads"])
    log("after_step", **step)
    Path(out).write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != "per_tensor_grad_max_abs_diff"}, indent=1))


if __name__ == "__main__":
    main()
