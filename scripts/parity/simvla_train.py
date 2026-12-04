"""SimVLA training-step parity on one GPU (docs/models/simvla.md): the reference's training step (SimVLA @32700d0
train_smolvlm.py: accelerate with bf16 mixed precision, `update_group_lrs`, `model(**inputs)`, backward,
`clip_grad_norm_` at 1.0, AdamW over its three groups) vs our `openram.trainer.train` with `SimVLAPolicy` /
`SimVLAProcessor`, for STEPS steps of BATCH samples from the training start of the released recipe
(train_smolvlm_large.sh: SmolVLM-500M-Instruct float32, the large action transformer freshly initialized (the
reference's, copied to ours), lr 2e-4, VLM x0.1, betas 0.9 / 0.95, no weight decay) with `freeze_steps` = FREEZE so
that both phases run (VLM and transformer core at lr 0, then everything).

  ref:     simvla_train.py ref <samples.pt> <ref.pt>     (envs/simvla_ref, one GPU)
  ours:    torchrun --nproc-per-node 1 simvla_train.py ours <samples.pt> <ref.pt> <run_dir>
  compare: simvla_train.py compare <ref.pt> <run_dir>

Batches: the LIBERO samples of scripts/parity/smolvla_train.py (`samples`: physical-intelligence/libero frames; the
chunk = actions t+1 .. t+10 as SimVLA slices it), through each side's training image transform without the color
jitter (augmentation off: the reference draws it in its dataloader workers), the reference's batch dict as its dataset
yields it (3 view slots, the third empty and masked). RNG: the global CPU / CUDA generators seeded with SEED right
before the first step (t on CUDA, the noise, the dropouts, per step); deterministic algorithms on both sides (the
reference's `cudnn.benchmark = True` would pick convolution kernels by timing).
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import torch

OPENRAM = Path(os.path.expanduser("~/openram"))
REF = OPENRAM / "third_party/SimVLA/32700d0"
SMOLVLM = OPENRAM / "models/HuggingFaceTB/SmolVLM-500M-Instruct"
NORM = REF / "norm_stats/libero_norm.json"
BATCH, STEPS, FREEZE, SEED, LR, COEF = 4, 4, 2, 0, 2e-4, 0.1


def sha(t: torch.Tensor) -> str:
    return hashlib.sha1(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def deterministic() -> None:
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False


def canonical(samples_file: str) -> list[dict]:
    """The SmolVLA samples with SimVLA's chunk: actions t+1 .. t+10 (edge-repeated past an episode end, as the data
    layer pads; the reference never samples those frames, but both sides get the same values here)."""
    out = []
    for s in torch.load(samples_file, weights_only=False)[: BATCH * STEPS]:
        s = dict(s)
        s["action"], s["action.is_pad"] = s["action"][1:11], torch.zeros(10, dtype=torch.bool)  # values as stored
        out.append(s)
    return out


def ref(samples_file: str, out: str) -> None:
    sys.path.insert(0, str(REF))
    from accelerate import Accelerator, DistributedDataParallelKwargs
    from datasets.dataset_smolvlm import SmolVLMDataReader  # pyright: ignore[reportMissingImports]
    from models.action_hub import build_action_space  # pyright: ignore[reportMissingImports]
    from models.configuration_smolvlm_vla import SmolVLMVLAConfig  # pyright: ignore[reportMissingImports]
    from models.modeling_smolvlm_vla import SmolVLMVLA  # pyright: ignore[reportMissingImports]
    from models.processing_smolvlm_vla import SmolVLMVLAProcessor  # pyright: ignore[reportMissingImports]
    from PIL import Image
    from train_smolvlm import build_optimizer, update_group_lrs  # pyright: ignore[reportMissingImports]

    deterministic()
    accelerator = Accelerator(mixed_precision="bf16",
                              kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=True)])  # fmt: skip
    torch.manual_seed(SEED)
    config = SmolVLMVLAConfig(smolvlm_model_path=str(SMOLVLM), hidden_size=1024, depth=24, num_heads=16,
                              action_mode="libero_joint", num_actions=10, use_adaln=False, image_size=384)  # fmt: skip
    model = SmolVLMVLA(config)
    model.action_space = build_action_space("libero_joint", norm_stats_path=str(NORM))
    init = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    processor = SmolVLMVLAProcessor.from_pretrained(str(SMOLVLM))
    optim = build_optimizer(model, lr=LR, weight_decay=0.0, betas=(0.9, 0.95), lr_coef_vlm=COEF)
    model, optim = accelerator.prepare(model, optim)
    reader = SmolVLMDataReader.__new__(SmolVLMDataReader)  # its training transform minus the color jitter
    reader.image_size = 384
    transform = reader._build_image_transforms(training=False)
    args = type("Args", (), {"learning_rate": LR, "learning_coef": COEF, "freeze_steps": FREEZE, "warmup_steps": 0,
                             "iters": 200000, "min_lr_ratio": 0.1, "use_cosine_decay": False})()  # fmt: skip
    data = canonical(samples_file)
    rec: dict = {"init": init, "steps": []}
    model.train()
    world, rank = accelerator.num_processes, accelerator.process_index
    n = BATCH // world  # per rank: the trainer's unshuffled sharding of each global batch
    torch.manual_seed(SEED + rank)
    for global_step in range(STEPS):
        b = data[global_step * BATCH + rank * n : global_step * BATCH + (rank + 1) * n]
        views = [[transform(Image.fromarray(s[f"observation.images.{c}"][-1].numpy())) for c in ("image", "wrist_image")]
                 for s in b]  # fmt: skip
        batch = {
            "image_input": torch.stack([torch.stack([*v, torch.zeros_like(v[0])]) for v in views]),
            "image_mask": torch.tensor([[True, True, False]] * len(b)),
            "proprio": torch.stack([s["observation.state"][-1] for s in b]),
            "action": torch.stack([s["action"] for s in b]),
        }
        lang = processor.encode_language([s["task"] for s in b])
        inputs = {k: v.cuda(non_blocking=True) for k, v in {**batch, **lang}.items()}
        # Copied from SimVLA train_smolvlm.py main, recording between backward and clipping
        update_group_lrs(optim, global_step, args)
        loss_dict = model(**inputs)
        loss = sum(loss_dict.values())
        accelerator.backward(loss)
        grads = {n: sha(p.grad) for n, p in model.named_parameters() if p.grad is not None}
        grad_norm = accelerator.clip_grad_norm_(model.parameters(), 1.0)
        lrs = {g["name"]: g["lr"] for g in optim.param_groups}
        optim.step()
        optim.zero_grad()
        mean = accelerator.reduce(loss.detach().float()[None], "sum") / world  # (the trainer's logged mean)
        rec["steps"].append({"loss": mean.item(), "grad_norm": grad_norm.item(), "lrs": lrs, "grads": grads,
                             "pixels": sha(batch["image_input"][:, :2]), "ids": inputs["input_ids"].cpu()})  # fmt: skip
        print(
            f"ref step {global_step}: loss {loss.item():.10f} grad_norm {grad_norm.item():.6f} lrs {lrs}", flush=True
        )
    rec["params"] = {n: sha(p) for n, p in model.named_parameters() if p.requires_grad}
    if rank == 0:
        torch.save(rec, out)


def ours(samples_file: str, ref_file: str, run_dir: str) -> None:
    import torch.distributed as dist
    from torchvision import transforms

    import openram.trainer.trainer as trainer_module
    from openram.models.simvla import SimVLAPolicy, SimVLAProcessor
    from openram.models.simvla.convert_simvla_checkpoint import rename
    from openram.models.simvla.processing_simvla import IMAGENET_MEAN, IMAGENET_STD
    from openram.trainer import TrainingArguments, train

    deterministic()
    r = torch.load(ref_file, weights_only=False)
    config = SimVLAPolicy.config_class()
    policy = SimVLAPolicy(config)
    policy.load_state_dict(
        {n: v for k, v in r["init"].items() if (n := rename(k.removeprefix("module."))) is not None}, strict=True
    )
    processor = SimVLAProcessor(config, tokenizer_file=SMOLVLM / "tokenizer.json")
    processor.train_transform = transforms.Compose([  # the training transform without its color jitter
        t for t in processor.train_transform.transforms if not isinstance(t, transforms.ColorJitter)
    ])  # fmt: skip
    assert len(processor.train_transform.transforms) == 3 and IMAGENET_MEAN and IMAGENET_STD
    core = ["backbone", "head.blocks", "head.vlm_proj", "head.pos_emb", "head.norm"]
    args = TrainingArguments(
        output_dir=run_dir, batch_size=BATCH // int(os.environ['WORLD_SIZE']), num_epochs=1, total_steps=STEPS, lr=LR, lr_groups={"backbone": LR * COEF},
        lr_delays=dict.fromkeys(core, FREEZE), betas=(0.9, 0.95), weight_decay=0.0, min_lr_ratio=1.0, max_grad_norm=1.0, torch_clipping=True,
        param_dtype="float32", cast_forward_inputs=False, shuffle=False, seed=SEED, log_every=1,
    )  # fmt: skip
    dist.init_process_group("nccl")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    grads: list[dict] = []
    clip = trainer_module.clip_grad_norm_torch  # (args.torch_clipping)
    local = lambda t: t.full_tensor() if hasattr(t, "full_tensor") else t  # noqa: E731

    def recording_clip(params, max_norm):  # the parameters are FSDP's by now
        grads.append({n: sha(local(p.grad)) for n, p in policy.named_parameters() if p.grad is not None})
        return clip(params, max_norm)

    trainer_module.clip_grad_norm_torch = recording_clip
    train(args, policy, processor, canonical(samples_file))
    params = {n: sha(local(p)) for n, p in policy.named_parameters() if p.requires_grad}
    if dist.get_rank() == 0:
        torch.save({"grads": grads, "params": params}, Path(run_dir) / "ours.pt")


def compare(ref_file: str, run_dir: str) -> None:
    from openram.models.simvla.convert_simvla_checkpoint import rename

    r, o = torch.load(ref_file, weights_only=False), torch.load(Path(run_dir) / "ours.pt", weights_only=False)
    metrics = [json.loads(x) for x in (Path(run_dir) / "metrics.jsonl").read_text().splitlines()]
    ok = True
    for i, (rs, m, og) in enumerate(zip(r["steps"], metrics, o["grads"], strict=True)):
        rg = {n: v for k, v in rs["grads"].items() if (n := rename(k.removeprefix("module."))) is not None}
        same = sum(og.get(k) == v for k, v in rg.items())
        step_ok = rs["loss"] == m["loss"] and rs["grad_norm"] == m["grad_norm"] and same == len(rg) == len(og)
        ok &= step_ok
        print(f"step {i}: loss {rs['loss']!r} vs {m['loss']!r}, grad norm {rs['grad_norm']!r} vs {m['grad_norm']!r}, "
              f"gradients {same} / {len(rg)} identical (ours {len(og)}), ref lrs {rs['lrs']}")  # fmt: skip
    rp = {n: v for k, v in r["params"].items() if (n := rename(k.removeprefix("module."))) is not None}
    same = sum(o["params"].get(k) == v for k, v in rp.items())
    ok &= same == len(rp) == len(o["params"])
    print(f"trainable parameters after {len(metrics)} steps: {same} / {len(rp)} identical")
    print("TRAIN_PARITY_PASS" if ok else "TRAIN_PARITY_FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    {"ref": ref, "ours": ours, "compare": compare}[sys.argv[1]](*sys.argv[2:])
