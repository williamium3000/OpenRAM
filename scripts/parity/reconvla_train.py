"""ReconVLA training parity at step 1: the reference's model as train_vla.train() builds it (pretrain checkpoint, fresh
denoiser, everything cast to bf16 as DeepSpeed does, float inputs cast to bf16 as the HF Trainer does, gradient
checkpointing, TF32) vs our policy, on one micro-batch of the reference's own collated items, same CUDA seed (the VAE
posterior draw, the denoiser's t and noise): loss, lm / vm loss and every gradient.

  ref  (reconvla_parity env, PYTHONPATH=<ReconVLA>/reconvla:<repo>):  writes <dir>/ref_step.pt + ref_grads.safetensors
  ours (reconvla_parity env: bit-exact expected; openram env: torch 2.7's flash attention):  compares with them
  python scripts/parity/reconvla_train.py {ref,ours} --dir <dir> --items <ref_items.pt> [--n 8]
`init` (CPU, parity env) checks that our denoiser's seeded init equals theirs; `time` times our forward + backward. `--math-sdpa`: ours with the math
attention kernel, to measure how far a kernel change alone moves loss and gradients.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch

if not hasattr(torch.export, "register_dataclass"):  # torch 2.1 (reference stack): only needed by FSDP2
    torch.export.register_dataclass = lambda cls: None  # type: ignore[attr-defined]

from safetensors.torch import load_file, save_file

OPENRAM = Path(os.path.expanduser("~/openram"))
PRETRAIN = OPENRAM / "models/zzyzyzy/ReconVLA/pretrain-checkpoint-10388"
SIGLIP = OPENRAM / "models/google/siglip-so400m-patch14-384"
VAE = OPENRAM / "models/zzyzzzz699/recon_pretrained_vae"
SEED = 1234
torch.backends.cuda.matmul.allow_tf32 = True  # finetune.sh's --tf32 True (recipes/reconvla_calvin.py too)
torch.backends.cudnn.allow_tf32 = True


def batch_from(items_file: Path, n: int) -> dict[str, torch.Tensor]:
    """The reference collator (train_vla.DataCollatorForSupervisedDataset) on the first n items."""
    items = torch.load(items_file)[:n]
    ids = torch.nn.utils.rnn.pad_sequence([i["input_ids"] for i in items], batch_first=True, padding_value=151643)
    labels = torch.nn.utils.rnn.pad_sequence([i["labels"] for i in items], batch_first=True, padding_value=-100)
    return {"input_ids": ids, "labels": labels, "attention_mask": ids.ne(151643),
            "images": torch.stack([i["image"] for i in items]), "target_images": torch.stack([i["target_image"] for i in items])}  # fmt: skip


def ours_name(ref: str) -> str:
    if ref.startswith("model.mm_"):
        return ref.removeprefix("model.")
    return ref if ref == "lm_head.weight" else "llm." + ref.removeprefix("model.")


def ref(args) -> None:
    import train_vla
    from recon.model import ReconQwen2ForCausalLM

    args.dir.mkdir(parents=True, exist_ok=True)
    if not (args.dir / SIGLIP.name).exists():  # the checkpoint's config names ./siglip-so400m-patch14-384
        (args.dir / SIGLIP.name).symlink_to(SIGLIP)
    os.chdir(args.dir)
    model = ReconQwen2ForCausalLM.from_pretrained(PRETRAIN, attn_implementation="sdpa", torch_dtype=torch.bfloat16)
    model.config.use_cache = False
    model.enable_input_require_grads()
    margs = train_vla.ModelArguments(model_name_or_path=str(PRETRAIN), version="qwen_2", vision_tower=str(SIGLIP),
                                     mm_pixel_decoder=str(VAE), mm_projector_type="mlp2x_gelu",
                                     mm_inv_projector_type="denoiser_vit3x", mm_vision_select_layer=-2,
                                     mm_use_im_start_end=False, mm_use_im_patch_token=False)  # fmt: skip
    torch.manual_seed(SEED)  # the fresh denoiser's init (unseeded in the reference run)
    model.get_model().initialize_vision_modules(model_args=margs, fsdp=[])
    model.config.reconstruct_image_num, model.config.reconstruct_image = 1, False
    model.gradient_checkpointing_enable()  # Trainer, args.gradient_checkpointing: transformers' default kwargs
    model.to("cuda", torch.bfloat16).train()
    denoiser = {k: v.detach().cpu().clone() for k, v in model.get_model().mm_inv_projector.state_dict().items()}
    batch = {k: v.cuda() for k, v in batch_from(args.items, args.n).items()}
    batch = {k: v.to(torch.bfloat16) if v.is_floating_point() else v for k, v in batch.items()}  # Trainer + DeepSpeed
    torch.manual_seed(SEED)
    out = model(**batch)
    out.loss.backward()
    grads = {
        ours_name(n): p.grad.detach().cpu().contiguous() for n, p in model.named_parameters() if p.grad is not None
    }
    save_file(grads, str(args.dir / "ref_grads.safetensors"))
    torch.save({"loss": out.loss.detach().cpu(), "lm": out.lm_loss.detach().cpu(), "vm": out.vm_loss.detach().cpu(),
                "denoiser": denoiser}, args.dir / "ref_step.pt")  # fmt: skip
    print("ref", out.loss.item(), out.lm_loss.item(), out.vm_loss.item(), len(grads), "grads")


def ours(args) -> None:
    from openram.models.reconvla import ReconVLAConfig, ReconVLAPolicy
    from openram.models.reconvla.convert_reconvla_checkpoint import released_policy_state_dict

    saved = torch.load(args.dir / "ref_step.pt")
    config = ReconVLAConfig()
    with torch.device("meta"):
        policy = ReconVLAPolicy(config)
    sd = released_policy_state_dict(PRETRAIN, SIGLIP, VAE, config)
    sd |= {f"mm_inv_projector.{k}": v for k, v in saved["denoiser"].items()}
    policy.load_state_dict(sd, strict=True, assign=True)
    policy.to_dtype(torch.bfloat16).to("cuda").train()
    b = {k: v.cuda() for k, v in batch_from(args.items, args.n).items()}
    torch.manual_seed(SEED)
    out = policy(input_ids=b["input_ids"], attention_mask=b["attention_mask"], labels=b["labels"],
                 pixel_values=b["images"], target_pixel_values=b["target_images"])  # fmt: skip
    out.loss.backward()
    print("torch", torch.__version__)
    for k, a in (("loss", out.loss), ("lm", out.loss_dict["lm"]), ("vm", out.loss_dict["vm"])):
        r = saved[k]
        print(
            f"{k}: ours {a.item():.10f} ref {r.item():.10f} equal={torch.equal(a.detach().cpu().float(), r.float())}"
        )
    ref_grads = load_file(str(args.dir / "ref_grads.safetensors"))
    equal, rel, missing = 0, [], []
    for name, p in policy.named_parameters():
        if p.grad is None:
            continue
        if name not in ref_grads:
            missing.append(name)
            continue
        g, r = p.grad.detach().cpu(), ref_grads[name]
        equal += torch.equal(g, r)
        rel.append(((g.float() - r.float()).norm() / r.float().norm().clamp_min(1e-30)).item())
    print(f"gradients bit-equal: {equal}/{len(rel)}; relative L2 max {max(rel):.3g} median {sorted(rel)[len(rel) // 2]:.3g};"
          f" ours without ref: {missing[:3]}; ref without ours: {sorted(set(ref_grads) - {n for n, _ in policy.named_parameters()})[:3]}")  # fmt: skip


def time_steps(args) -> None:
    """Forward + backward of our policy (bf16, gradient checkpointing, no optimizer) on `--n` reference items, timed
    over 5 iterations after 2 warm-up ones; peak memory."""
    import time

    from openram.models.reconvla import ReconVLAConfig, ReconVLAPolicy
    from openram.models.reconvla.convert_reconvla_checkpoint import released_policy_state_dict

    config = ReconVLAConfig()
    with torch.device("meta"):
        policy = ReconVLAPolicy(config)
    sd = released_policy_state_dict(PRETRAIN, SIGLIP, VAE, config)
    sd |= {f"mm_inv_projector.{k}": v for k, v in type(policy.mm_inv_projector)(config).state_dict().items()}
    policy.load_state_dict(sd, strict=True, assign=True)
    policy.to_dtype(torch.bfloat16).to("cuda").train()
    b = {k: v.cuda() for k, v in batch_from(args.items, args.n).items()}
    times = []
    for _ in range(7):
        torch.cuda.synchronize()
        t = time.perf_counter()
        policy(input_ids=b["input_ids"], attention_mask=b["attention_mask"], labels=b["labels"],
               pixel_values=b["images"], target_pixel_values=b["target_images"]).loss.backward()  # fmt: skip
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t)
        policy.zero_grad(set_to_none=False)
    mean = sum(times[2:]) / 5
    print(f"n={args.n}: {mean:.3f} s per forward + backward ({args.n / mean:.2f} samples/s), "
          f"peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")  # fmt: skip


def init(args) -> None:
    from recon.model.multimodal_denoiser.denoiser_dit import ReconDenoiser as RefDenoiser

    from openram.models.reconvla import ReconVLAConfig
    from openram.models.reconvla.modeling_reconvla import ReconDenoiser

    torch.manual_seed(SEED)
    theirs = RefDenoiser(
        x_channel=64, z_channel=3584, embed_dim=1024, depth=3, timesteps="1000", learn_sigma=False, n_patches=729
    )
    torch.manual_seed(SEED)
    mine = ReconDenoiser(ReconVLAConfig())
    t, m = theirs.state_dict(), mine.state_dict()
    print("same keys:", set(t) == set(m), "| bit-equal tensors:", sum(torch.equal(t[k], m[k]) for k in t), "/", len(t))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["ref", "ours", "init", "time"])
    ap.add_argument("--dir", type=Path)
    ap.add_argument("--items", type=Path)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--math-sdpa", action="store_true", help="ours with the math attention kernel (a noise floor)")
    args = ap.parse_args()
    if args.math_sdpa:
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
    {"ref": ref, "ours": ours, "init": init, "time": time_steps}[args.mode](args)


if __name__ == "__main__":
    main()
