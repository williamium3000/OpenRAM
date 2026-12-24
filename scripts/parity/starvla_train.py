"""StarVLA QwenOFT training-step parity on one GPU (docs/models/starvla.md): the reference's own training step
(starVLA @ f18fbc2 `train_starvla.py`: `build_framework`, `setup_optimizer_and_scheduler`, `VLATrainer.prepare_training`
(accelerate + DeepSpeed ZeRO-2 bf16, their `deepspeed_zero2.yaml` / `ds_config.yaml`), `VLATrainer._train_step`) vs our
`openram.trainer.train` with `StarVLAPolicy` / `StarVLAProcessor`, for STEPS steps from Qwen3-VL-4B-Instruct cut to
LAYERS decoder layers (the full model's ZeRO-2 state does not fit one GPU), the released recipe otherwise
(`Qwen3-VL-OFT-LIBERO-4in1/config.yaml`: AdamW 0.9 / 0.95, wd 1e-8, lr 1e-5 VLM / 1e-4 head, cosine_with_min_lr to
1e-6, clipping 1.0), with a short schedule (WARMUP of TOTAL steps) so that the steps move the weights.

  trunc:   python starvla_train.py trunc <dir>        the cut base VLM (an HF folder; both sides load it; the
           reference picks its VLM by a "Qwen3-VL" substring of the path)
  ref:     cd ~/openram/third_party/starVLA/f18fbc2 && accelerate launch --config_file \\
             starVLA/config/deepseeds/deepspeed_zero2.yaml --num_processes 1 starvla_train.py ref <dir> <ref.pt>
  ours:    torchrun --nproc-per-node 1 starvla_train.py ours <dir> <ref.pt> <run_dir>
  compare: python starvla_train.py compare <ref.pt> <run_dir>

Reference batches: their LIBERO mixture dataset (libero_all, epoch 0), indices 0.. in order (= their DataLoader on one
process), recording per sample the raw step data (the 256x256 frames, raw actions, task) besides their example. Ours
gets those raw samples, in the reference's order, through its sampler (dataset slots permuted accordingly), and the
reference's initial head (theirs is drawn before any seeding). Recorded per step: the model inputs, targets, loss, lr,
gradient norm, per-parameter gradient hashes; at the end the float32 masters. Both sides run deterministic kernels
(FLASH_ATTENTION_DETERMINISTIC=1, torch deterministic algorithms, CUBLAS_WORKSPACE_CONFIG=:4096:8).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from starvla_data import four_suites  # pyright: ignore[reportMissingImports]

OPENRAM = Path(os.path.expanduser("~/openram"))
# the released run, the starVLA commit before its upload, its base VLM (docs/models/starvla.md; as scripts/parity/starvla.py)
REF = OPENRAM / "third_party/starVLA" / os.environ.get("STARVLA_REF", "f18fbc2")
RUN = OPENRAM / "models/StarVLA" / os.environ.get("STARVLA_RUN", "Qwen3-VL-OFT-LIBERO-4in1")
BASE = OPENRAM / "models/Qwen" / os.environ.get("STARVLA_BASE", "Qwen3-VL-4B-Instruct")
DATA = OPENRAM / "data/lerobot/IPEC-COMMUNITY"
LAYERS, BATCH, STEPS, WARMUP, TOTAL, SEED = 4, 4, 4, 2, 8, 1234


def cut_qwenpi() -> None:
    """QwenPI hard-codes 36 VLM layers (one head block each): re-run its module with LAYERS (the cut model's), which
    re-registers the framework. Call after REF is on sys.path."""
    import inspect

    import starVLA.model.framework.QwenPI as m

    src = inspect.getsource(m)
    old = "num_vl_layers, llm_hidden_size = 36,"
    assert src.count(old) == 1, "QwenPI changed: update cut_qwenpi"
    exec(compile(src.replace(old, f"num_vl_layers, llm_hidden_size = {LAYERS},"), m.__file__, "exec"), m.__dict__)


def run_config(layers: int | None = None):
    """Our config of the released run (`config_from_run`: its backbone by the base VLM, chunk, prompt, statistics),
    optionally cut to `layers` decoder layers."""
    from openram.models.starvla.convert_starvla_checkpoint import config_from_run

    c = config_from_run(RUN, BASE)
    if layers is None:
        return c
    text = dataclasses.replace(c.backbone.text, num_layers=layers)
    return dataclasses.replace(c, backbone=dataclasses.replace(c.backbone, text=text))


def run_optim() -> dict:
    """The released run's optimizer / schedule (config.yaml `trainer`) as `TrainingArguments` fields: lr groups,
    AdamW, cosine_with_min_lr's floor (relative to the base lr, as transformers computes it), clipping."""
    import yaml

    t = yaml.safe_load((RUN / "config.yaml").read_text())["trainer"]
    lr = t["learning_rate"]
    return {
        "lr": lr["base"], "lr_groups": {"head": lr["action_model"], "backbone": lr["qwen_vl_interface"]},
        "betas": tuple(t["optimizer"]["betas"]), "weight_decay": t["optimizer"]["weight_decay"],
        "min_lr_ratio": t["scheduler_specific_kwargs"]["min_lr"] / lr["base"], "max_grad_norm": t["gradient_clipping"],
    }  # fmt: skip


def sha(t: torch.Tensor) -> str:
    return hashlib.sha1(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def trunc(out: str) -> None:
    """The base VLM with the decoder layers >= LAYERS dropped (config.json `num_hidden_layers` = LAYERS and
    `layer_types` cut, at the top and / or under `text_config`; the layers under `model.language_model.` or `model.`)."""
    from safetensors.torch import load_file, save_file

    dst = Path(out)
    dst.mkdir(parents=True, exist_ok=True)
    for f in BASE.iterdir():
        if f.is_file() and not f.name.startswith("model.safetensors") and not f.name.endswith(".safetensors"):
            (dst / f.name).write_bytes(f.read_bytes())
    cfg = json.loads((BASE / "config.json").read_text())
    for c in (cfg, cfg.get("text_config", {})):  # (Qwen2.5-VL saved by transformers >= 4.52 has both)
        if "num_hidden_layers" in c:
            c["num_hidden_layers"] = LAYERS
        if "layer_types" in c:  # (transformers >= 4.57 checks its length against num_hidden_layers)
            c["layer_types"] = c["layer_types"][:LAYERS]
    index = json.loads((BASE / "model.safetensors.index.json").read_text())["weight_map"]
    prefix = next(p for p in ("model.language_model.layers.", "model.layers.") if any(k.startswith(p) for k in index))
    (dst / "config.json").write_text(json.dumps(cfg, indent=2))
    sd = {}
    for shard in sorted(set(index.values())):
        for k, v in load_file(str(BASE / shard)).items():
            if k.startswith(prefix) and int(k.removeprefix(prefix).split(".")[0]) >= LAYERS:
                continue
            sd[k] = v
    save_file(sd, str(dst / "model.safetensors"), metadata={"format": "pt"})
    (dst / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(sd, "model.safetensors")})
    )


def ref(cut: str, out: str) -> None:
    os.chdir(REF)
    sys.path.insert(0, str(REF))
    four_suites()
    os.environ["WANDB_MODE"] = "disabled"
    from omegaconf import OmegaConf

    cfg = OmegaConf.load(RUN / "config.yaml")
    if cfg.framework.name == "QwenPI":
        cut_qwenpi()
    cfg.framework.qwenvl.base_vlm = cut
    cfg.datasets.vla_data.data_root_dir = str(DATA)
    cfg.datasets.vla_data.per_device_batch_size = BATCH
    cfg.trainer.num_warmup_steps, cfg.trainer.max_train_steps = WARMUP, TOTAL
    cfg.run_root_dir, cfg.run_id = str(Path(out).parent), "ref_run"
    import starVLA.training.train_starvla as T

    output_dir = T.setup_directories(cfg)
    vla = T.build_framework(cfg)
    init_head = {k: v.detach().clone() for k, v in vla.action_model.state_dict().items()}
    loader = T.prepare_data(cfg, T.accelerator, output_dir)
    mix = loader.dataset
    optimizer, scheduler = T.setup_optimizer_and_scheduler(vla, cfg)
    trainer = T.VLATrainer(cfg=cfg, model=vla, vla_train_dataloader=loader, optimizer=optimizer,
                           lr_scheduler=scheduler, accelerator=T.accelerator)  # fmt: skip
    groups = [(g["name"], g["lr"], len(g["params"])) for g in optimizer.param_groups]
    trainer.prepare_training()
    engine, zero = trainer.model, trainer.model.optimizer
    module = engine.module
    facts = {
        "groups": groups, "zero_stage": engine.zero_optimization_stage(), "bf16": engine.bfloat16_enabled(),
        "gradient_clipping": engine.gradient_clipping(), "wrapper": type(zero).__name__,
        "client_optimizer": type(zero.optimizer).__name__,
        "param_dtypes": sorted({str(p.dtype) for p in module.parameters()}),
        "inv_freq": {n: str(b.dtype) for n, b in module.named_buffers() if n.endswith("inv_freq")},
        "master_dtype": str(zero.single_partition_of_fp32_groups[0].dtype),
    }  # fmt: skip
    print(json.dumps(facts, indent=1), flush=True)
    names = {p: n for n, p in module.named_parameters()}
    rec: dict = {}

    build = module.qwen_vl_interface.build_qwenvl_inputs

    def recording_build(*a, **kw):
        inputs = build(*a, **kw)
        rec["inputs"] = {k: v.detach().cpu().clone() for k, v in inputs.items()}
        return inputs

    module.qwen_vl_interface.build_qwenvl_inputs = recording_build
    if cfg.framework.name == "QwenFast":  # the targets are the labels (in the recorded inputs); no head output
        rec.update(pred=None, target=None)
    elif hasattr(module, "l1_loss"):  # QwenOFT: the regression and its targets
        module.l1_loss.register_forward_hook(
            lambda m, a, o: rec.update(pred=a[0].detach().cpu().clone(), target=a[1].detach().cpu().clone())
        )
    else:  # flow heads: the (repeated) targets the head gets, the action decoder's output
        module.action_model.register_forward_pre_hook(lambda m, a: rec.update(target=a[1].detach().cpu().clone()))
        module.action_model.action_decoder.register_forward_hook(
            lambda m, a, o: rec.update(pred=o.detach().cpu().clone())
        )
    for p in module.parameters():
        if p.requires_grad:
            p.register_hook(lambda g, n=names[p]: rec["grads"].__setitem__(n, sha(g)))
    steps, raw = [], []
    for s in range(STEPS):
        examples = []
        for i in range(s * BATCH, (s + 1) * BATCH):
            d, traj, base = mix.sample_step(i)
            data = d.get_step_data(traj, base)  # before the transforms (normalization)
            video = {k: np.array(data[k]) for k in d.modality_keys["video"]}
            raw.append({"video": video, "action": np.concatenate([np.array(data[k]) for k in d.modality_keys["action"]], 1),
                        "lang": data[d.modality_keys["language"][0]][0], "trajectory": traj, "base_index": base})  # fmt: skip
            examples.append(mix[i])
        rec["grads"] = {}
        lr = [g["lr"] for g in optimizer.param_groups]
        torch.manual_seed(SEED + s)  # the flow heads' noise, times and dropout: the same draws on both sides
        loss = trainer._train_step(examples)["action_dit_loss"]
        steps.append({"lr": lr, "loss": loss, "grad_norm": float(engine.get_global_grad_norm()),
                      "inputs": rec["inputs"], "pred": rec["pred"], "target": rec["target"], "grads": rec["grads"],
                      "images": [[np.array(im) for im in ex["image"]] for ex in examples],
                      "actions": [ex["action"] for ex in examples], "langs": [ex["lang"] for ex in examples]})  # fmt: skip
        print(f"step {s}: lr {lr} loss {loss!r} grad norm {steps[-1]['grad_norm']!r}", flush=True)
    masters = {}  # DeepSpeed's flat float32 partitions (one rank: the whole group), split back into parameters
    for flat, group in zip(zero.single_partition_of_fp32_groups, zero.bit16_groups, strict=True):
        offset = 0
        for p in group:
            masters[names[p]] = sha(flat[offset : offset + p.numel()].view_as(p))
            offset += p.numel()
    torch.save({"facts": facts, "init_head": init_head, "raw": raw, "steps": steps, "masters": masters}, out)


def ours(cut: str, ref_file: str, run_dir: str) -> None:
    import torch.distributed as dist

    from openram.models.starvla import StarVLAProcessor
    from openram.models.starvla.convert_starvla_checkpoint import init_policy, rename
    from openram.trainer import TrainingArguments, train
    from openram.trainer.sampler import ResumableSampler

    r = torch.load(ref_file, weights_only=False)
    config = run_config(LAYERS)
    policy = init_policy(cut, config)
    if config.head != "fast":  # (QwenFast's head is the lm_head tied to the base VLM's embeddings: nothing fresh)
        policy.head.load_state_dict(
            {
                n.removeprefix("head."): v
                for k, v in r["init_head"].items()
                if (n := rename("action_model." + k, config.head))
            }
        )
    fast = OPENRAM / "models/physical-intelligence/fast/tokenizer.json" if config.head == "fast" else None
    processor = StarVLAProcessor(config, tokenizer_file=Path(cut) / "tokenizer.json", fast_tokenizer_file=fast)
    samples = []
    for x in r["raw"]:
        (prim,), (wrist,) = ([v for k, v in x["video"].items() if ("wrist" in k) == w] for w in (False, True))
        samples.append({"observation.images.image": torch.from_numpy(prim[-1:]),
                        "observation.images.wrist_image": torch.from_numpy(wrist[-1:]), "task": x["lang"],
                        "action": torch.from_numpy(x["action"]).float(),
                        "action.is_pad": torch.zeros(len(x["action"]), dtype=torch.bool)})  # fmt: skip
    args = TrainingArguments(
        output_dir=run_dir, batch_size=BATCH, num_epochs=1, total_steps=TOTAL, max_steps=STEPS, hf_warmup=True,
        warmup_ratio=WARMUP / TOTAL, deepspeed_clipping=True, cast_forward_inputs=False, seed=42, log_every=1,
        **run_optim(),
    )  # fmt: skip
    dist.init_process_group("nccl")
    torch.cuda.set_device(0)
    order = list(ResumableSampler(len(samples), seed=args.seed, batch_size=BATCH, rank=0, world_size=1))
    dataset = [None] * len(samples)
    for j, slot in enumerate(order):  # the trainer consumes slot order[j] j-th: the reference's j-th sample
        dataset[slot] = samples[j]
    import openram.trainer.trainer as trainer_module

    rec: dict = {"steps": []}
    clip = trainer_module.clip_grad_norm_deepspeed

    def recording_clip(groups, max_norm):  # the reduced gradients before clipping (float32 copies of the bf16 ones)
        names = {p: n for n, p in policy.named_parameters()}
        rec["steps"][-1]["grads"] = {
            names[p]: sha(p.grad.to_local().bfloat16()) for g in groups for p in g if p.grad is not None
        }
        return clip(groups, max_norm)

    trainer_module.clip_grad_norm_deepspeed = recording_clip

    def record_inputs(module, args_, kwargs):
        torch.manual_seed(SEED + len(rec["steps"]))  # as the reference before each step
        rec["steps"].append({"inputs": {k: v.detach().cpu().clone() for k, v in kwargs.items()}})

    policy.register_forward_pre_hook(record_inputs, with_kwargs=True)
    # the regression (QwenOFT) or the action decoder's output (flow heads)
    if config.head != "fast":  # (QwenFast: compared through its labels and loss)
        recorded = policy.head if config.head == "oft" else policy.head.action_decoder
        recorded.register_forward_hook(lambda m, a, o: rec["steps"][-1].__setitem__("pred", o.detach().cpu().clone()))
    train(args, policy, processor, dataset)
    rec["masters"] = {n: sha(p.to_local()) for n, p in policy.named_parameters() if p.requires_grad}  # one rank
    torch.save(rec, Path(run_dir) / "ours_steps.pt")
    dist.destroy_process_group()


def compare(ref_file: str, run_dir: str) -> None:
    from openram.models.starvla.convert_starvla_checkpoint import rename

    r = torch.load(ref_file, weights_only=False)
    o = torch.load(Path(run_dir) / "ours_steps.pt", weights_only=False)
    metrics = [json.loads(x) for x in (Path(run_dir) / "metrics.jsonl").read_text().splitlines()]
    config = run_config()
    to_ref = {n: k for k in r["masters"] if (n := rename(k, config.head))}  # our name -> theirs (all we load)
    print(json.dumps(r["facts"], indent=1))
    ok = len(r["steps"]) == len(o["steps"]) == len(metrics)
    for s, (a, b, m) in enumerate(zip(r["steps"], o["steps"], metrics, strict=False)):
        ri, oi = a["inputs"], b["inputs"]
        same = {
            k: torch.equal(ri[k], oi[k]) for k in ("input_ids", "attention_mask", "pixel_values", "image_grid_thw")
        }
        if config.head == "fast":
            same["targets"] = torch.equal(ri["labels"], oi["labels"])
        elif config.head == "oft":
            same["targets"] = torch.equal(a["target"], oi["actions"])
        else:  # the head's targets: in the VLM's dtype, the batch repeated
            r_ = (config.gr00t if config.head == "gr00t" else config.pi).repeated_diffusion_steps
            same["targets"] = torch.equal(a["target"], oi["actions"].to(a["target"].dtype).repeat(r_, 1, 1))
        if config.head != "fast":
            same["pred"] = torch.equal(a["pred"], b["pred"])
        same["loss"], same["grad_norm"] = a["loss"] == m["loss"], a["grad_norm"] == m["grad_norm"]
        g = sum(a["grads"].get(to_ref[k]) == v for k, v in b["grads"].items())
        ok &= all(same.values()) and g == len(a["grads"]) == len(b["grads"])
        print(f"step {s}: {same}; loss {a['loss']!r} vs {m['loss']!r}; grad norm {a['grad_norm']!r} vs "
              f"{m['grad_norm']!r}; lr {a['lr']} vs {m['lr']!r}; gradients identical {g} / {len(a['grads'])} "
              f"(ours {len(b['grads'])})")  # fmt: skip
    same = sum(r["masters"].get(to_ref[k]) == v for k, v in o["masters"].items())
    ok &= same == len(to_ref) == len(o["masters"])
    print(f"float32 masters after the last step identical {same} / {len(to_ref)} (ours {len(o['masters'])}; the "
          f"reference's unused ones not compared: {len(r['masters']) - len(to_ref)})")  # fmt: skip
    print("TRAIN_PARITY_PASS" if ok else "TRAIN_PARITY_FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    if os.environ.get("FLASH_ATTENTION_DETERMINISTIC") == "1":  # + CUBLAS_WORKSPACE_CONFIG=:4096:8
        torch.use_deterministic_algorithms(True)
    {"trunc": trunc, "ref": ref, "ours": ours, "compare": compare}[sys.argv[1]](*sys.argv[2:])
