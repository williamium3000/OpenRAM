"""ReconVLA multi-step, multi-GPU training: our trainer (torchrun + FSDP2, `recipes/reconvla_calvin.py`) vs the
reference (its `train_vla.train()`: HF Trainer + DeepSpeed ZeRO-3, finetune.sh's arguments), from the released
pretrain checkpoint and one denoiser init, on the same samples in the same order, for `STEPS` steps of `BATCH`
samples per GPU (no accumulation; 2 GPUs). Per step and rank: loss, lm / vm loss, lr, grad norm; after the last step
the fp32 master of every trainable parameter. (Structure: image_wam_train_multi.py.)

  ref:   PYTHONPATH=<ReconVLA>/reconvla torchrun --nproc-per-node 2 reconvla_train_multi.py ref <data> <run>
         (reconvla_ref env; the first ref run per world size writes <data>/order_w<world>.json, the
         first ref run its fresh denoiser
         to <data>/denoiser_init.pt, which later ref runs and ours load)
  ours:  torchrun --nproc-per-node 2 reconvla_train_multi.py ours <data> <run>                     (openram env)
  compare: python reconvla_train_multi.py compare <data> <run_a> <run_b>
  gate: python reconvla_train_multi.py gate <data> <ours_new> <ref_new> <ours_old> <ref_old>   (reruns vs earlier runs)
  truncate: python reconvla_train_multi.py truncate <data> <layers>    (openram env) -> <data>/pretrain_<layers>l and
         <data>/models_<layers>l: the pretrain checkpoint cut to its first decoder layers, for runs that fit next to
         other jobs; `ref` / `ours` take <layers> as a last argument (default: all 28)
<data> = a scripts/parity/reconvla_ref_data.sh output dir (the reference's JSON / images, ref_items.pt). Both sides
seed every rank with 42 (HF's `set_seed` on all ranks: `seed_per_rank=False`; the recipe uses 42 + rank), so the ranks draw the same
VAE / denoiser noise as the reference's. Ours is fed the reference's own crops (their JPEGs) as gaze images.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

import torch
import torch.distributed as dist

STEPS, BATCH = 10, 2  # per GPU, as many GPUs as torchrun starts
OPENRAM = Path("~/openram").expanduser()
MODELS = OPENRAM / "models"


PRETRAIN = "zzyzyzy/ReconVLA/pretrain-checkpoint-10388"


def truncate(data: str, layers: str) -> None:
    from safetensors.torch import load_file, save_file

    root, n = Path(data), int(layers)
    src, dst = MODELS / PRETRAIN, Path(data) / f"pretrain_{n}l"
    dst.mkdir(exist_ok=True)
    config = json.loads((src / "config.json").read_text()) | {"num_hidden_layers": n}
    (dst / "config.json").write_text(json.dumps(config, indent=2))
    for f in src.iterdir():  # tokenizer files etc.
        if f.is_file() and f.suffix in (".json", ".txt") and f.name not in ("config.json", "model.safetensors.index.json") and not (dst / f.name).exists():  # fmt: skip
            (dst / f.name).symlink_to(f)
    files = sorted(set(json.loads((src / "model.safetensors.index.json").read_text())["weight_map"].values()))
    keep = lambda k: not k.startswith("model.layers.") or int(k.split(".")[2]) < n  # noqa: E731
    sd = {k: v for f in files for k, v in load_file(src / f).items() if keep(k)}
    save_file(sd, str(dst / "model.safetensors"), metadata={"format": "pt"})
    (dst / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(sd, "model.safetensors")})
    )
    models = root / f"models_{n}l"
    for name, target in ((PRETRAIN, dst), ("google/siglip-so400m-patch14-384", None), ("zzyzzzz699/recon_pretrained_vae", None)):  # fmt: skip
        link = models / name
        link.parent.mkdir(parents=True, exist_ok=True)
        if not link.exists():
            link.symlink_to(target or MODELS / name)
    print(f"{len(sd)} tensors, {sum(v.numel() for v in sd.values())} parameters")


def _ours_name(ref: str) -> str:  # Copied from scripts/parity/reconvla_train.py (`ours_name`)
    if ref.startswith("model.mm_"):
        return ref.removeprefix("model.")
    return ref if ref == "lm_head.weight" else "llm." + ref.removeprefix("model.")


def _record(run: Path, row: dict) -> None:
    with (run / f"steps_rank{dist.get_rank()}.jsonl").open("a") as f:
        f.write(json.dumps(row) + "\n")


def _save_masters(run: Path, masters: dict[str, torch.Tensor]) -> None:
    from safetensors.torch import save_file

    if dist.get_rank() == 0:
        save_file(masters, str(run / "final_fp32.safetensors"))
    dist.barrier()


def ref(data: str, run_name: str, layers: str = "28") -> None:
    import deepspeed
    import train_vla
    import transformers
    from recon.model.recon_arch import ReconMetaModel
    from recon.recon_trainer import ReconTrainer

    root, run = Path(data), Path(data) / run_name
    run.mkdir(parents=True, exist_ok=True)
    reference = Path(train_vla.__file__).parent
    siglip = MODELS / "google/siglip-so400m-patch14-384"
    if not (run / siglip.name).exists():  # the checkpoint's config names ./siglip-so400m-patch14-384
        (run / siglip.name).symlink_to(siglip)
    os.chdir(run)
    processed = root / "processed/task_ABC_D/vla_processed_r5"
    sys.argv = ["train_vla.py", "--per_device_train_batch_size", str(BATCH), "--gradient_accumulation_steps", "1",
                "--learning_rate", "2e-5", "--warmup_ratio", "0.03", "--deepspeed", str(reference / "scripts/zero3.json"),
                "--model_name_or_path", str(MODELS / PRETRAIN if layers == "28" else root / f"pretrain_{layers}l"),
                "--output_dir", str(run / "hf"), "--vision_tower", str(siglip),
                "--version", "qwen_2", "--mm_pixel_decoder", str(MODELS / "zzyzzzz699/recon_pretrained_vae"),
                "--reconstruct_image_num", "1", "--data_path", str(root / "json/training_r5.json"),
                "--image_folder", str(processed), "--target_image_folder", str(processed),
                "--action_stat", str(reference / "statistics.yaml"), "--mm_projector_type", "mlp2x_gelu",
                "--mm_inv_projector_type", "denoiser_vit3x", "--mm_vision_select_layer", "-2",
                "--mm_use_im_start_end", "False", "--mm_use_im_patch_token", "False", "--image_aspect_ratio", "pad",
                "--group_by_modality_length", "True", "--bf16", "True", "--max_steps", str(STEPS),
                "--evaluation_strategy", "no", "--save_strategy", "no", "--weight_decay", "0.",
                "--lr_scheduler_type", "cosine", "--logging_steps", "1", "--tf32", "True",
                "--model_max_length", "32768", "--gradient_checkpointing", "True", "--dataloader_num_workers", "0",
                "--reconstruct_image", "False", "--lazy_preprocess", "True", "--report_to", "none"]  # fmt: skip
    rank = int(os.environ["RANK"])
    order: list[int] = []  # this rank's samples, in order (no dataloader workers: read in this process)
    getitem = train_vla.LazySupervisedDataset.__getitem__

    def recording_getitem(self, i):
        order.append(int(i))
        return getitem(self, i)

    train_vla.LazySupervisedDataset.__getitem__ = recording_getitem
    init_vision = ReconMetaModel.initialize_vision_modules

    def recording_init(self, *a, **k):  # one fresh denoiser for every run: the first ref run's (its own init is
        init_vision(self, *a, **k)  # not reproducible from run to run)
        params, init = list(self.mm_inv_projector.parameters()), root / "denoiser_init.pt"
        if init.exists():
            with deepspeed.zero.GatheredParameters(params, modifier_rank=0):
                self.mm_inv_projector.load_state_dict(torch.load(init))
            return
        with deepspeed.zero.GatheredParameters(params):
            sd = {k: v.detach().cpu().clone() for k, v in self.mm_inv_projector.state_dict().items()}
        if rank == 0:
            torch.save(sd, init)

    ReconMetaModel.initialize_vision_modules = recording_init
    pending: list[list[float]] = []
    compute_loss = ReconTrainer.compute_loss

    def recording_loss(self, model, inputs, return_outputs=False, *a, **k):
        loss, outputs = compute_loss(self, model, inputs, True, *a, **k)
        pending.append([loss.item(), outputs["lm_loss"].item(), outputs["vm_loss"].item()])
        return (loss, outputs) if return_outputs else loss

    ReconTrainer.compute_loss = recording_loss

    class Recorder(transformers.TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kw):
            if logs and "grad_norm" in logs:
                (loss, lm, vm), lr = pending.pop(0), kw["lr_scheduler"].get_last_lr()[0]
                _record(run, {"step": state.global_step, "loss": loss, "lm": lm, "vm": vm, "grad_norm": logs["grad_norm"],
                              "lr_after": lr, "samples": order[(state.global_step - 1) * BATCH : state.global_step * BATCH]})  # fmt: skip

        def on_train_end(self, args, state, control, model=None, **kw):
            masters = {}
            for n, p in model.named_parameters():
                if p.requires_grad:
                    full = deepspeed.utils.safe_get_full_fp32_param(p)
                    if rank == 0:
                        masters[_ours_name(n)] = full.cpu().contiguous()
            _save_masters(run, masters)
            orders = [None] * dist.get_world_size()
            dist.all_gather_object(orders, order[: STEPS * BATCH])
            order_file = root / f"order_w{dist.get_world_size()}.json"
            if rank == 0 and not order_file.exists():
                order_file.write_text(json.dumps(orders))

    init_trainer = ReconTrainer.__init__

    def init_with_recorder(self, *a, **k):
        init_trainer(self, *a, **k)
        self.add_callback(Recorder())

    ReconTrainer.__init__ = init_with_recorder
    train_vla.safe_save_model_for_hf_trainer = lambda **k: None
    train_vla.train(attn_implementation="sdpa")


class ParityDataset(torch.utils.data.Dataset):
    """Our canonical samples of the reference's JSON items (their crops as the gaze images), arranged so that our
    sampler (`ResumableSampler`, one epoch) yields, at every global position, the item the reference took there."""

    def __init__(self, root: Path, perm: list[int], world: int):
        import numpy as np
        from PIL import Image

        from openram.data.calvin import CalvinDataset

        self.np, self.Image = np, Image
        windows = [int(w) for w in (root / "windows.txt").read_text().split()]
        self.items = torch.load(root / "ref_items.pt")
        orders = json.loads((root / f"order_w{world}.json").read_text())  # [rank][k], STEPS * BATCH per rank
        flat = [orders[r][s * BATCH + i] for s in range(STEPS) for r in range(world) for i in range(BATCH)]
        assert sorted(perm) == list(range(len(flat)))
        self.ref_index = {perm[pos]: flat[pos] for pos in range(len(flat))}
        keys = {(windows[it["window"]], it["frame"]) for it in self.items}
        boxes: dict[str, dict[str, list[int]]] = {}
        for w, f in keys:
            boxes.setdefault(str(w), {})[str(f)] = [0, 0, 200, 200]  # replaced by their crop
        self.calvin = CalvinDataset(OPENRAM / "data/calvin/task_ABC_D/training", boxes)
        self.position = {key: k for k, key in enumerate(self.calvin.items)}
        self.windows = windows

    def __len__(self) -> int:
        return len(self.ref_index)

    def __getitem__(self, j: int) -> dict:
        it = self.items[self.ref_index[j]]
        sample = self.calvin[self.position[(self.windows[it["window"]], it["frame"])]]
        crop = self.np.array(self.Image.open(it["crop_file"]).convert("RGB"))
        return sample | {"observation.images.gaze": torch.from_numpy(crop)[None], "meta.ref_index": self.ref_index[j]}


def ours(data: str, run_name: str, layers: str = "28") -> None:
    import openram.trainer.trainer as trainer_module
    from openram.trainer import train

    root, run = Path(data), Path(data) / run_name
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    world = dist.get_world_size()
    run.mkdir(parents=True, exist_ok=True)
    spec = importlib.util.spec_from_file_location("recipe", Path(__file__).parents[2] / "recipes/reconvla_calvin.py")
    assert spec is not None and spec.loader is not None
    recipe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(recipe)
    n = STEPS * BATCH * world
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(42)).tolist()  # ResumableSampler, epoch 0
    dataset = ParityDataset(root, perm, world)
    models = MODELS
    if layers != "28":
        import dataclasses

        from openram.models.reconvla import ReconVLAConfig
        from openram.models.reconvla.configuration_reconvla import LLMConfig

        recipe.ReconVLAConfig = lambda: ReconVLAConfig(llm=dataclasses.replace(LLMConfig(), num_layers=int(layers)))
        models = root / f"models_{layers}l"
    args, policy, processor, _ = recipe.recipe(
        str(run / "out"), data_dir=str(OPENRAM / "data/calvin/task_ABC_D/training"), boxes=str(root.parent / "ours_boxes_subset.json"), models_dir=str(models), batch_size=BATCH, micro_batches=1, num_epochs=1, num_workers=0,
        log_every=1, seed_per_rank=False,
    )  # fmt: skip
    init = torch.load(root / "denoiser_init.pt")
    policy.mm_inv_projector.load_state_dict(init)

    trainer_module.save_checkpoint = lambda *a, **k: None
    trainer_module.export_policy = lambda *a, **k: None
    pending: list[list[float]] = []
    forward = policy.forward

    def recording_forward(**inputs):
        out = forward(**inputs)
        pending.append([out.loss.item(), out.loss_dict["lm"].item(), out.loss_dict["vm"].item()])
        return out

    policy.forward = recording_forward
    clip, optimizers, steps = torch.nn.utils.clip_grad_norm_, [], [0]
    adamw = torch.optim.AdamW

    def recording_adamw(*a, **k):
        optimizers.append(adamw(*a, **k))
        return optimizers[-1]

    def clip_grad_norm_(params, max_norm):
        norm = clip(params, max_norm)
        full = norm.full_tensor() if hasattr(norm, "full_tensor") else norm
        steps[0] += 1
        loss, lm, vm = pending.pop(0)
        _record(run, {"step": steps[0], "loss": loss, "lm": lm, "vm": vm, "grad_norm": full.item(),
                      "lr": optimizers[0].param_groups[0]["lr"]})  # fmt: skip
        return norm

    trainer_module.torch.optim.AdamW = recording_adamw  # type: ignore[misc]
    trainer_module.torch.nn.utils.clip_grad_norm_ = clip_grad_norm_  # type: ignore[assignment]
    processor_call = processor.__call__

    def checked(samples, mode):  # the samples must be the reference's, in its order
        batch = processor_call([{k: v for k, v in s.items() if k != "meta.ref_index"} for s in samples], mode)
        with (run / f"samples_rank{dist.get_rank()}.jsonl").open("a") as f:
            f.write(json.dumps([s["meta.ref_index"] for s in samples]) + "\n")
        return batch

    train(args, policy, checked, dataset)  # type: ignore[arg-type]
    masters = {}
    for name, p in policy.named_parameters():
        if p.requires_grad:
            full = p.full_tensor() if hasattr(p, "full_tensor") else p
            if dist.get_rank() == 0:
                masters[name] = full.detach().float().cpu().contiguous()
    _save_masters(run, masters)
    dist.destroy_process_group()


def compare(data: str, a: str, b: str) -> dict:
    from safetensors import safe_open

    root, same_samples, same_step1 = Path(data), True, True
    for r in range(len(list((root / a).glob("steps_rank*.jsonl")))):
        rows = [
            [json.loads(x) for x in (root / run / f"steps_rank{r}.jsonl").read_text().splitlines()] for run in (a, b)
        ]
        samples = [[json.loads(x) for x in (root / run / f"samples_rank{r}.jsonl").read_text().splitlines()]
                   if (root / run / f"samples_rank{r}.jsonl").exists() else [x["samples"] for x in rs]
                   for run, rs in zip((a, b), rows, strict=True)]  # fmt: skip
        print(f"rank {r}: same samples at every step: {samples[0] == samples[1]}")
        same_samples &= samples[0] == samples[1]
        same_step1 &= all(rows[0][0][k] == rows[1][0][k] for k in ("loss", "lm", "vm"))
        for x, y in zip(*rows, strict=True):
            print(f"rank {r} step {x['step']}: " + " ".join(
                f"{k} {x[k]:.8g}/{y[k]:.8g}{'' if x[k] == y[k] else ' *'}" for k in ("loss", "lm", "vm", "grad_norm")))  # fmt: skip
    num = den = 0.0
    equal = total = 0
    with safe_open(str(root / a / "final_fp32.safetensors"), "pt") as fa, safe_open(str(root / b / "final_fp32.safetensors"), "pt") as fb:  # fmt: skip
        assert set(fa.keys()) == set(fb.keys()), set(fa.keys()) ^ set(fb.keys())
        for k in fa.keys():  # noqa: SIM118 (a safetensors handle)
            x, y = fa.get_tensor(k).double(), fb.get_tensor(k).double()
            num += (x - y).square().sum().item()
            den += y.square().sum().item()
            equal += (x == y).sum().item()
            total += x.numel()
    print(f"final masters: relative L2 {num**0.5 / den**0.5:.3g}, bit-equal {equal}/{total} ({equal / total:.1%})")
    return {"same_samples": same_samples, "same_step1": same_step1, "rel_l2": num**0.5 / den**0.5}


def _rows(root: Path, run: str) -> list[list[dict]]:
    return [
        [json.loads(x) for x in f.read_text().splitlines()] for f in sorted((root / run).glob("steps_rank*.jsonl"))
    ]


def gate(data: str, ours_new: str, ref_new: str, ours_old: str, ref_old: str) -> None:
    """New runs of both sides against the step records of earlier ones (only their steps_rank*.jsonl needed): step 1
    (loss / lm / vm, deterministic) bit-equal on every rank for ours and for the reference, and ours vs the reference
    as before: same samples, final masters < 5e-4 apart (was 3.1e-4; run-to-run noise 1.2e-4). Exits 1 otherwise."""
    root = Path(data)
    step1 = {
        side: all(
            all(a[0][k] == b[0][k] for k in ("loss", "lm", "vm"))
            for a, b in zip(_rows(root, new), _rows(root, old), strict=True)
        )
        for side, new, old in (("ours", ours_new, ours_old), ("ref", ref_new, ref_old))
    }
    pair = compare(data, ours_new, ref_new)
    ok = step1["ours"] and step1["ref"] and pair["same_samples"] and pair["rel_l2"] < 5e-4
    print("GATE_PASS" if ok else "GATE_FAIL", json.dumps({"step1_bit_equal": step1, "ours_vs_ref": pair}))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    {"ref": ref, "ours": ours, "compare": compare, "truncate": truncate, "gate": gate}[sys.argv[1]](*sys.argv[2:])
