"""ImageWAM one-step training parity on the real from-scratch init: the reference `ImageWAM._training_loss_flux2`
(task libero_flux2_klein_4b_base_imagewam, built by its own `create_imagewam_flux2_klein` in bf16, action expert from
the preprocess_action_dit_flux2.py output) vs our `ImageWAMPolicy.forward` with the same weights, batch and seed; then
one optimizer step on each side's gradients with the reference's semantics (DeepSpeed ZeRO-1 bf16, see
fast_wam_train_ds.py; same configs and trainer code in ImageWAM): bf16 weights and gradients, float32 master weights
stepped by torch AdamW(betas 0.9/0.95, wd 1e-2, the warmup schedule's lr at step 0), no clipping.

The text context is precomputed by our Qwen3 for both sides: the reference trains on a cache of the same encoder's
outputs (`text_hidden_states`), we encode online (our `Qwen3TextEncoder.forward` is replaced by the precomputed
tensor here). Both sides run under `torch.use_deterministic_algorithms` (see docs/models/fast_wam.md for why).

Runs on one shared GPU within 30 GiB in the `imagewam_ref` env (the reference first, then ours):
  python scripts/parity/image_wam_train.py <image_wam_data.pt> <action_dit_flux2_4b_libero_init.pt> <report.json>
`<image_wam_data.pt>`: canonical LIBERO samples from `image_wam_data.py dump`. Also reports memory and time of each
side's (cold, first) step, our activation memory per sample, and online (batched) vs per-prompt Qwen3 embeddings.
"""

from __future__ import annotations

import dataclasses
import functools
import json
import math
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from imagewam.trainer import Wan22Trainer
from imagewam.utils.config_resolvers import register_default_resolvers

from actionkit.models.image_wam import ImageWAMConfig, ImageWAMPolicy, ImageWAMProcessor
from actionkit.models.image_wam.convert_image_wam_checkpoint import (
    KLEIN_FILE,
    ae_and_text_encoder_state_dict,
    convert_state_dict,
    released_norm_stats,
)
from actionkit.models.image_wam.modeling_image_wam import pack
from actionkit.trainer.trainer import lr_multiplier

RECORDS = (1, 7)  # image_wam_data.py SAMPLES: no padding; 7 padded actions and a padded target frame
SEED = 42
STATS = "yuyangalin/ImageWAM-FLUX.2-4B-LIBERO/dataset_stats.json"
GB = 2**30


def max_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    return (a.float() - b.float()).abs().max().item()


def first_lr(num_samples: int) -> tuple[float, float]:
    """The reference trainer's lr at step 0 (batch 10 x 8 GPUs, 10 epochs, 5% linear warmup then cosine) and ours."""
    total = math.ceil(num_samples / (10 * 8)) * 10
    opt = torch.optim.AdamW([torch.zeros(1)], lr=1e-4)
    Wan22Trainer._build_scheduler(
        SimpleNamespace(optimizer=opt, learning_rate=1e-4), "cosine", total, int(total * 0.05)
    )
    return opt.param_groups[0]["lr"], 1e-4 * lr_multiplier(0, warmup=int(total * 0.05), total=total, min_ratio=0.01)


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


def build_reference(models: str, init_file: str):
    root = f"{os.environ['AK_ROOT']}/third_party"
    register_default_resolvers()
    overrides = [
        "task=libero_flux2_klein_4b_base_imagewam",
        f"model.flux2_src_path={root}/flux2",
        f"model.flux2_model_path={models}/{KLEIN_FILE}",
        f"model.ae_model_path={models}/black-forest-labs/FLUX.2-dev/ae.safetensors",
        f"model.action_dit_pretrained_path={init_file}",
    ]
    with initialize_config_dir(config_dir=f"{root}/ImageWAM/configs", version_base="1.3"):
        cfg = compose("train.yaml", overrides=overrides)
    ref = instantiate(cfg.model, model_dtype=torch.bfloat16, device="cuda")  # as runtime.run_training
    Wan22Trainer._apply_dit_only_train_mode(ref)
    return ref


def main() -> None:
    samples_path, init_file, out = sys.argv[1:]
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"  # required by deterministic mode; read at first cuBLAS use
    torch.use_deterministic_algorithms(True)
    torch.cuda.set_per_process_memory_fraction(30 * GB / torch.cuda.get_device_properties(0).total_memory)
    models = os.environ["DIFFSYNTH_MODEL_BASE_PATH"]
    report: dict = {"records": RECORDS, "seed": SEED}

    def log(stage: str, **kw):
        kw = {k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in kw.items()}
        print(f"[{stage}]", json.dumps(kw), flush=True)

    # ---- batch: our processor (no augmentation) on canonical samples; text context from our Qwen3 --------------------
    config = dataclasses.replace(ImageWAMConfig(), augment_p=0.0)
    stats = released_norm_stats(f"{models}/{STATS}", "libero")
    processor = ImageWAMProcessor(config, stats, tokenizer_file=f"{models}/Qwen/Qwen3-4B/tokenizer.json")
    records = torch.load(samples_path, weights_only=False)["records"]
    inputs = {k: v.cuda() for k, v in processor([records[i]["sample"] for i in RECORDS], mode="train").items()}
    with torch.device("meta"):
        policy = ImageWAMPolicy(config)
    policy.load_state_dict(ae_and_text_encoder_state_dict(models, config), strict=False, assign=True)
    policy.text_encoder.to("cuda", torch.bfloat16)
    with torch.no_grad():
        text = policy.text_encoder(inputs["text_ids"], inputs["text_mask"]).to(torch.bfloat16)
        ids, mask = inputs["text_ids"], inputs["text_mask"]
        single = [policy.text_encoder(ids[i : i + 1], mask[i : i + 1]) for i in range(len(RECORDS))]
    valid = inputs["text_mask"].bool()
    batched, alone = text[valid].float(), torch.cat([s[0][valid[i]] for i, s in enumerate(single)]).float()
    report["text_batch_vs_single"] = {  # over valid tokens (bf16 ulps are large: hidden states reach ~1e4)
        "max_abs_diff": (batched - alone).abs().max().item(),
        "max_abs": alone.abs().max().item(),
        "fraction_differing": (batched != alone).float().mean().item(),
        "relative_l2": ((batched - alone).norm() / alone.norm()).item(),
    }
    policy.text_encoder.to("cpu")
    policy.text_encoder.forward = lambda ids, mask: text[: len(ids)]  # precomputed (see the docstring)
    text_mask = inputs["text_mask"].bool()
    video = torch.stack([inputs["image"], inputs["target_image"]], dim=2)  # [B, 3, 2, H, W], as RobotVideoDataset
    sample = {
        "video": video, "proprio": inputs["proprio"], "text_hidden_states": text, "text_attention_mask": text_mask,
        "action": inputs["action"], "action_is_pad": inputs["action_is_pad"],
        "action_dim_is_pad": inputs["action_dim_is_pad"],
    }  # fmt: skip

    # ---- reference ------------------------------------------------------------------------------------------------
    ref = build_reference(models, init_file)
    trainable = {n: p for n, p in ref.named_parameters() if p.requires_grad}
    report["reference_trainable"] = {"tensors": len(trainable), "params": sum(p.numel() for p in trainable.values())}
    report["reference_trainable_prefixes"] = sorted({".".join(n.split(".")[:3]) for n in trainable})
    report["reference_dtypes"] = sorted({str(p.dtype) for p in ref.parameters()})
    report["reference_text_encoder_loaded"] = ref.text_encoder is not None
    init = convert_state_dict({"mot": ref.mot.state_dict(), "proprio_encoder": ref.proprio_encoder.state_dict()})
    # the reference's init, incl. its default-init layers
    init = {k: v.detach().cpu().clone() for k, v in init.items()}
    with torch.no_grad():
        ref_tokens = [ref._encode_flux2_image_tokens(video[:, :, i], time_value=0.0)[0] for i in (0, 1)]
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
        "video_x_lambda": ref_parts["loss_video"],
        "action": ref_parts["loss_action"],
    }
    log("reference", **report["reference_loss"], **report["reference_step"])
    del ref, trainable, ref_loss
    torch.cuda.empty_cache()

    # ---- ours: `ImageWAMPolicy.forward`, as the trainer calls it ------------------------------------------------------
    policy.load_state_dict({f"core.{k}": v for k, v in init.items()}, strict=False, assign=True)
    policy.to_dtype(torch.bfloat16).train()
    policy.core.cuda()
    policy.ae.cuda()
    ours_trainable = {n.removeprefix("core."): p for n, p in policy.named_parameters() if p.requires_grad}
    report["ours_trainable_equals_reference"] = set(ours_trainable) == set(ref_grads)
    report["image_tokens_max_abs_diff"] = max(
        max_diff(pack(policy.encode_image(video[:, :, i])), ref_tokens[i]) for i in (0, 1)
    )

    def ours_loss(batch=inputs):
        output = policy(**batch)
        return output.loss, output.loss_dict

    (loss, parts), report["ours_step"] = training_step(ours_loss)
    report["ours_loss"] = {
        "total": loss.item(),
        "video_x_lambda": config.loss_lambda_video * parts["video"].item(),
        "action": parts["action"].item(),
    }
    report["loss_abs_diff"] = {
        k: abs(report["ours_loss"][k] - report["reference_loss"][k]) for k in report["ours_loss"]
    }
    log("ours", **report["ours_loss"], **report["ours_step"])

    # ---- gradients and one optimizer step -------------------------------------------------------------------------
    num_samples = json.loads(Path(f"{models}/{STATS}").read_text())["num_transition"]
    lr, our_lr = first_lr(num_samples)
    report["lr_step0"] = {"reference": lr, "ours": our_lr}
    grads, step = {}, {"bf16_params_differing": 0, "bf16_params_changed": 0, "numel": 0, "master_max_abs_diff": 0.0}
    sq_diff = sq_ref = 0.0
    for name, p in ours_trainable.items():
        g, rg = p.grad, ref_grads[name].cuda()
        d = (g.float() - rg.float()).abs()
        grads[name] = {"max_abs": d.max().item(), "equal": torch.equal(g, rg)}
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
        "global_relative_l2": math.sqrt(sq_diff / sq_ref),
    }
    report["after_step"] = step
    log("grads", **report["grads"])
    log("after_step", **step)

    # ---- our activation memory per sample (one sample vs the batch) -----------------------------------------------
    policy.zero_grad(set_to_none=True)
    _, report["ours_step_first_sample"] = training_step(lambda: ours_loss({k: v[:1] for k, v in inputs.items()}))
    n = len(RECORDS)
    report["ours_retained_gb_per_sample"] = (
        report["ours_step"]["forward_retained_gb"] - report["ours_step_first_sample"]["forward_retained_gb"]
    ) / (n - 1)
    report["per_tensor_grad_max_abs_diff"] = {k: v["max_abs"] for k, v in grads.items() if not v["equal"]}
    Path(out).write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != "per_tensor_grad_max_abs_diff"}, indent=1))
    passed = (
        report["grads"]["tensors_bit_equal"] == len(grads)
        and step["bf16_params_differing"] == 0
        and step["master_max_abs_diff"] == 0
        and all(v == 0 for v in report["loss_abs_diff"].values())
        and report["ours_trainable_equals_reference"]
    )
    print("PASS" if passed else "FAIL")
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
