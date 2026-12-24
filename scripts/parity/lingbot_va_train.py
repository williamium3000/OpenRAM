"""LingBot-VA training-step parity (docs/models/lingbot_va.md): the reference `Trainer._train_step` (lingbot-va @7c6ffa9
wan_va/train.py, `libero_train` config: FSDP2 per attn1 / attn2 / ffn / block / model, bf16 compute, float32 masters
and reduction, per-block activation checkpointing, fused AdamW, warmup-constant LR, clip 2.0) vs `openram.trainer.train`
on the same samples, both under torchrun on the same GPUs, from the same init (the released LIBERO-Long transformer:
`lingbot-va-base`, the release's training init, is not downloaded).

Two changes on both sides, so that one step is a function of its inputs: `cfg_prob` = 0 (the reference draws the coin
in its dataloader workers) and gradient accumulation 1 (the trainer's micro-batches split one collated batch; the
reference's samples are whole episodes of different lengths). The CPU / CUDA RNGs are seeded with seed + rank before
the first step on both sides (the reference never seeds). Logged per step and rank: the loss parts, the gradient norm,
and sha1 of every local gradient shard (after clipping) and parameter shard (after the update).

  data --out D/samples.pt --steps K --world W     the reference dataset's samples (`MultiLatentLeRobotDataset`), in the
                                                 trainer's order (step s, rank r: sample s * W + r)
  torchrun --nproc-per-node W lingbot_va_train.py ref --samples D/samples.pt --out D/ref
  torchrun --nproc-per-node W lingbot_va_train.py ours --samples D/samples.pt --out D/ours
  compare D/ref D/ours
One GPU (`--nproc-per-node 1`, the same samples file): the 5B model does not fit, `--layers 10` on both sides keeps
the first 10 blocks.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.machinery
import importlib.util
import json
import os
import sys
from pathlib import Path

import torch

OPENRAM = Path(os.path.expanduser("~/openram"))
REF = OPENRAM / "third_party/lingbot-va"
RELEASE = OPENRAM / "models/robbyant/lingbot-va-posttrain-libero-long"
DATA = OPENRAM / "data/robbyant/libero-long-lerobot"
SEED = 42
EMPTY_EMB = OPENRAM / "runs/lingbot_train/empty_emb.pt"  # not in the release; `data` writes it


def ref_config():
    # flash_attn is only imported (the server runs attn_mode="torch"): a stub with a spec, so that diffusers' and
    # transformers' availability probes (find_spec, then the package version) see it as absent
    stub = importlib.util.module_from_spec(importlib.machinery.ModuleSpec("flash_attn", None))
    stub.flash_attn_func = None  # type: ignore[attr-defined]
    sys.modules.setdefault("flash_attn", stub)
    sys.modules.setdefault("wandb", importlib.util.module_from_spec(importlib.machinery.ModuleSpec("wandb", None)))
    sys.path[:0] = [str(REF), str(REF / "wan_va")]
    from configs import VA_CONFIGS  # pyright: ignore[reportMissingImports]

    config = VA_CONFIGS["libero_train"]
    config.dataset_path, config.empty_emb_path = str(DATA), str(EMPTY_EMB)
    config.wan22_pretrained_model_name_or_path = str(RELEASE)
    config.cfg_prob, config.gradient_accumulation_steps, config.enable_wandb = 0.0, 1, False
    return config


def sha(t: torch.Tensor) -> str:
    return hashlib.sha1(t.detach().float().cpu().contiguous().numpy().tobytes()).hexdigest()


def local(t: torch.Tensor) -> torch.Tensor:
    return t.to_local() if hasattr(t, "to_local") else t  # pyright: ignore[reportAttributeAccessIssue]


def empty_embedding() -> torch.Tensor:
    """The empty prompt's UMT5 embedding [512, 4096] as the server computes it (`_get_t5_prompt_embeds("")`; the
    dataset's CFG replacement, which the release does not ship)."""
    from transformers import T5TokenizerFast, UMT5EncoderModel

    tok = T5TokenizerFast.from_pretrained(RELEASE / "tokenizer")
    ids = tok([""], padding="max_length", max_length=512, truncation=True, add_special_tokens=True,
              return_attention_mask=True, return_tensors="pt")  # fmt: skip
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    encoder = UMT5EncoderModel.from_pretrained(RELEASE / "text_encoder", torch_dtype=torch.bfloat16).to(dev)
    with torch.no_grad():
        out = encoder(ids.input_ids.to(dev), ids.attention_mask.to(dev)).last_hidden_state[0].to(torch.bfloat16)
    n = int(ids.attention_mask.sum())
    return torch.cat([out[:n], out.new_zeros(512 - n, out.shape[1])]).cpu()


def data(args: argparse.Namespace) -> None:
    config = ref_config()
    if not EMPTY_EMB.is_file():
        EMPTY_EMB.parent.mkdir(parents=True, exist_ok=True)
        torch.save(empty_embedding(), EMPTY_EMB)
    from dataset import MultiLatentLeRobotDataset  # pyright: ignore[reportMissingImports]

    config.rank, config.world_size = 0, 1
    dataset = MultiLatentLeRobotDataset(config=config, num_init_worker=8)
    picks = torch.Generator().manual_seed(SEED)
    idx = torch.randperm(len(dataset), generator=picks)[: args.steps * args.world].tolist()
    samples = [dataset[i] for i in idx]
    torch.save({"indices": idx, "samples": samples}, args.out)
    print(f"{len(dataset)} samples; picked {idx}; latents {[tuple(s['latents'].shape) for s in samples]}")


class Log:
    """Per step: losses, gradient norm, shard hashes of the gradients (before the update) and parameters (after)."""

    def __init__(self, out: Path, rank: int):
        out.mkdir(parents=True, exist_ok=True)
        self.file, self.step = (out / f"rank{rank}.jsonl").open("w"), {}

    def grads(self, named) -> None:
        self.step["grad"] = {n: sha(local(p.grad)) for n, p in named if p.grad is not None}

    def params(self, named, **values) -> None:
        self.step |= values | {"param": {n: sha(local(p)) for n, p in named if p.requires_grad}}
        self.file.write(json.dumps(self.step) + "\n")
        self.file.flush()
        self.step = {}


def ref(args: argparse.Namespace) -> None:
    import torch.distributed as dist

    config = ref_config()
    import train as ref_train  # pyright: ignore[reportMissingImports]
    from distributed.util import init_distributed  # pyright: ignore[reportMissingImports]

    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    init_distributed(world, int(os.environ["LOCAL_RANK"]), rank)
    config.rank, config.local_rank, config.world_size = rank, int(os.environ["LOCAL_RANK"]), world
    config.save_root = args.out
    # Trainer.__init__ without wandb and the dataloader (the samples come from `data`)
    t = ref_train.Trainer.__new__(ref_train.Trainer)
    t.step, t.config, t.device, t.dtype, t.patch_size = 0, config, torch.device(f"cuda:{config.local_rank}"), \
        config.param_dtype, config.patch_size  # fmt: skip
    t.transformer = ref_train.load_transformer(str(RELEASE / "transformer"), torch_dtype=torch.float32,
                                               torch_device="cpu", attn_mode="flex")  # fmt: skip
    t.transformer.blocks = t.transformer.blocks[: args.layers]
    ref_train.apply_ac(t.transformer)
    t.transformer = ref_train._configure_model(model=t.transformer, shard_fn=ref_train.shard_model,
                                               param_dtype=t.dtype, device=t.device, eval_mode=False)  # fmt: skip
    t.transformer.train()
    t.transformer.requires_grad_(True)
    t.optimizer = torch.optim.AdamW([p for p in t.transformer.parameters() if p.requires_grad],
                                    lr=config.learning_rate, betas=(config.beta1, config.beta2), eps=1e-8,
                                    weight_decay=config.weight_decay, fused=True, foreach=False)  # fmt: skip
    t.lr_scheduler = torch.optim.lr_scheduler.LambdaLR(
        t.optimizer, lr_lambda=lambda s: ref_train.warmup_constant_lambda(s, warmup_steps=config.warmup_steps)
    )
    t.train_scheduler_latent = ref_train.FlowMatchScheduler(shift=config.snr_shift, sigma_min=0.0, extra_one_step=True)
    t.train_scheduler_latent.set_timesteps(1000, training=True)
    t.train_scheduler_action = ref_train.FlowMatchScheduler(shift=config.action_snr_shift, sigma_min=0.0,
                                                            extra_one_step=True)  # fmt: skip
    t.train_scheduler_action.set_timesteps(1000, training=True)
    t.gradient_accumulation_steps = 1

    named = [(n.replace("_checkpoint_wrapped_module.", ""), p) for n, p in t.transformer.named_parameters()]
    log, step_fn = Log(Path(args.out), rank), t.optimizer.step

    def logged_step(*a, **k):
        log.grads(named)
        log.step["lr"] = t.optimizer.param_groups[0]["lr"]
        return step_fn(*a, **k)

    t.optimizer.step = logged_step
    samples = torch.load(args.samples, weights_only=False)["samples"]
    torch.manual_seed(SEED + rank)
    for step in range(args.steps):
        batch = torch.utils.data.default_collate([samples[step * world + rank]])
        losses = t._train_step(batch, 0)
        log.params(named, step=step, latent_loss=losses["latent_loss"].item(), action_loss=losses["action_loss"].item(),
                   grad_norm=losses["total_norm"].item())  # fmt: skip
    dist.barrier()
    dist.destroy_process_group()


def ours(args: argparse.Namespace) -> None:
    import torch.distributed as dist

    from openram.models.lingbot_va.convert_lingbot_va_checkpoint import load_release
    from openram.models.lingbot_va.processing_lingbot_va import LingBotVAProcessor
    from openram.trainer import TrainingArguments, train
    from openram.trainer import trainer as trainer_module

    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    policy = load_release(RELEASE)
    policy.transformer.blocks = policy.transformer.blocks[: args.layers]
    processor = LingBotVAProcessor(policy.config, tokenizer_file=RELEASE / "tokenizer/tokenizer.json")
    samples = torch.load(args.samples, weights_only=False)["samples"][: args.steps * world]
    log = Log(Path(args.out), rank)
    named: list = []

    class LoggedAdamW(torch.optim.AdamW):
        def step(self, closure=None):  # pyright: ignore[reportIncompatibleMethodOverride]
            if not named:
                named.extend(
                    (n.removeprefix("transformer."), p) for n, p in policy.named_parameters() if p.requires_grad
                )
            log.grads(named)
            out = super().step(closure)
            log.params(named, lr=self.param_groups[0]["lr"])
            return out

    trainer_module.torch.optim.AdamW = LoggedAdamW  # pyright: ignore[reportAttributeAccessIssue]
    trainer_module.save_checkpoint = trainer_module.export_policy = lambda *a, **k: None  # (no 60 GB of saves)
    targs = TrainingArguments(
        output_dir=args.out + "/run", batch_size=1, num_epochs=1, total_steps=args.steps, lr=1e-5, betas=(0.9, 0.95),
        weight_decay=0.1, fused_adamw=True, warmup_ratio=(10 - 1e-6) / args.steps, hf_warmup=True, min_lr_ratio=1.0,
        max_grad_norm=2.0, param_dtype="bfloat16", reduce_dtype="float32", cast_forward_inputs=False, seed=SEED,
        shuffle=False, log_every=1,
    )  # fmt: skip
    train(targs, policy, processor, samples)
    dist.destroy_process_group()


def compare(args: argparse.Namespace) -> None:
    ok = True
    m_file = Path(args.b) / "run/metrics.jsonl"  # (ours; absent when b is a second reference run)
    metrics = [json.loads(x) for x in m_file.read_text().splitlines()] if m_file.is_file() else []
    for f in sorted(Path(args.a).glob("rank*.jsonl")):
        a = [json.loads(x) for x in f.read_text().splitlines()]
        b = [json.loads(x) for x in (Path(args.b) / f.name).read_text().splitlines()]
        for s, (x, y) in enumerate(zip(a, b, strict=False)):
            grads = sum(x["grad"][n] == y["grad"].get(n) for n in x["grad"])
            params = sum(x["param"][n] == y["param"].get(n) for n in x["param"])
            same = grads == len(x["grad"]) == len(y["grad"]) and params == len(x["param"]) == len(y["param"])
            ok &= same and x["lr"] == y["lr"]
            m = metrics[s] if s < len(metrics) else {}
            print(
                f"{f.stem} step {s}: lr {x['lr']} / {y['lr']}; ref video/action {x['latent_loss']}/{x['action_loss']}, "
                f"norm {x['grad_norm']}; ours (rank mean) {m.get('loss/video')}/{m.get('loss/action')}, norm "
                f"{m.get('grad_norm')}; grads {grads}/{len(x['grad'])} params {params}/{len(x['param'])} identical"
            )
    print("PARITY_PASS" if ok else "PARITY_FAIL")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["data", "ref", "ours", "compare"])
    ap.add_argument("--samples")
    ap.add_argument("--out")
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--world", type=int, default=2)
    ap.add_argument("--layers", type=int)  # keep the first n blocks (both sides): the 5B model does not fit one GPU
    ap.add_argument("a", nargs="?")
    ap.add_argument("b", nargs="?")
    args = ap.parse_args()
    {"data": data, "ref": ref, "ours": ours, "compare": compare}[args.mode](args)


if __name__ == "__main__":
    main()
