"""StarVLA world-model training-step parity on one GPU, any WM x head the reference ships (WanOFT / WanGR00T / WanPI,
CosmoPredict2OFT / GR00T / PI; docs/models/starvla.md): scripts/parity/starvla_cosmos_train.py generalized — the run
directory (STARVLA_RUN, a config.yaml + dataset_statistics.json, synthesized for the no-checkpoint combinations), the
base folder (STARVLA_BASE) and the reference commit (STARVLA_REF, default 36f7c19) come from the environment, the WM
and head from the run's config. The reference's own training step (DeepSpeed ZeRO-2 bf16) vs our
`openram.trainer.train`, the DiT cut to LAYERS blocks, encoders / data / recipe real.

  all: STARVLA_RUN=<run_dir> STARVLA_BASE=<base_dir> [STARVLA_REF=36f7c19] starvla_wm_train.sh <out_dir>

Batches: their LIBERO mixture (libero_all, epoch 0), indices 0.. in order; ours gets the recorded raw samples in that
order (as scripts/parity/starvla_train.py) and the reference's initial `action_model` / `action_query_proj` (drawn
before any seeding). The default CUDA generator is seeded alike before each step (the VAE posterior sample). Recorded
per step: the latents and text context the DiT gets, the predictions and targets, loss, lr, gradient norm,
per-parameter gradient hashes; at the end the float32 masters. Deterministic kernels on both sides.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from starvla_data import four_suites  # pyright: ignore[reportMissingImports]
from starvla_train import sha  # pyright: ignore[reportMissingImports]
from torch.nn.attention import SDPBackend, sdpa_kernel

OPENRAM = Path(os.path.expanduser("~/openram"))
REF = OPENRAM / "third_party/starVLA" / os.environ.get("STARVLA_REF", "36f7c19")
RUN = Path(os.environ["STARVLA_RUN"])
BASE = Path(os.environ["STARVLA_BASE"])
DIFFUSERS = OPENRAM / "envs/diffusers_0.37.1"
DATA = OPENRAM / "data/lerobot/IPEC-COMMUNITY"
LAYERS, BATCH, STEPS, WARMUP, TOTAL, SEED = 4, 4, 4, 2, 8, 1234


def run_config():
    from openram.models.starvla.configuration_starvla import CosmosWMConfig
    from openram.models.starvla.convert_starvla_checkpoint import config_from_run

    c = config_from_run(RUN, BASE)
    field = "num_blocks" if isinstance(c.backbone, CosmosWMConfig) else "num_layers"
    dit = dataclasses.replace(c.backbone.dit, **{field: LAYERS})
    return dataclasses.replace(c, backbone=dataclasses.replace(c.backbone, dit=dit))


def wm() -> str:
    import yaml

    name = yaml.safe_load((RUN / "config.yaml").read_text())["framework"]["name"]
    return "cosmos" if name.startswith("CosmoPredict2") else "wan"


def head() -> str:
    import yaml

    name = yaml.safe_load((RUN / "config.yaml").read_text())["framework"]["name"]
    return "oft" if name.endswith("OFT") else "pi" if name.endswith("PI") else "gr00t"


def trunc(out: str) -> None:
    """The base folder with the DiT's blocks >= LAYERS dropped (config `num_layers`); the rest linked."""
    from safetensors.torch import load_file, save_file

    dst = Path(out)
    (dst / "transformer").mkdir(parents=True, exist_ok=True)
    for f in BASE.iterdir():
        if f.name != "transformer" and not (dst / f.name).exists():
            (dst / f.name).symlink_to(f)
    cfg = json.loads((BASE / "transformer/config.json").read_text())
    cfg["num_layers"] = LAYERS
    (dst / "transformer/config.json").write_text(json.dumps(cfg, indent=2))
    sd = {}
    for shard in sorted((BASE / "transformer").glob("*.safetensors")):
        for k, v in load_file(str(shard)).items():
            prefix = "transformer_blocks." if wm() == "cosmos" else "blocks."
            if not (k.startswith(prefix) and int(k.split(".")[1]) >= LAYERS):
                sd[k] = v
    save_file(sd, str(dst / "transformer/diffusion_pytorch_model.safetensors"), metadata={"format": "pt"})


def ref(cut: str, out: str) -> None:
    sys.path.insert(0, str(DIFFUSERS))
    os.chdir(REF)
    sys.path.insert(0, str(REF))
    four_suites()
    os.environ["WANDB_MODE"] = "disabled"
    import diffusers
    from omegaconf import OmegaConf

    assert diffusers.__version__ == "0.37.1", diffusers.__version__
    cfg = OmegaConf.load(RUN / "config.yaml")
    cfg.framework.world_model.base_wm = cut
    cfg.datasets.vla_data.data_root_dir = str(DATA)
    cfg.datasets.vla_data.per_device_batch_size = BATCH
    cfg.trainer.num_warmup_steps, cfg.trainer.max_train_steps = WARMUP, TOTAL
    cfg.run_root_dir, cfg.run_id = str(Path(out).parent), "ref_run"
    import starVLA.training.train_starvla as T

    output_dir = T.setup_directories(cfg)
    vla = T.build_framework(cfg)
    init = {k: v.detach().clone() for k, v in vla.state_dict().items() if k.startswith("action_")}  # head, queries
    loader = T.prepare_data(cfg, T.accelerator, output_dir)
    mix = loader.dataset
    optimizer, scheduler = T.setup_optimizer_and_scheduler(vla, cfg)
    trainer = T.VLATrainer(cfg=cfg, model=vla, vla_train_dataloader=loader, optimizer=optimizer,
                           lr_scheduler=scheduler, accelerator=T.accelerator)  # fmt: skip
    groups = [(g["name"], g["lr"], len(g["params"]), sum(p.requires_grad for p in g["params"]))
              for g in optimizer.param_groups]  # fmt: skip
    trainer.prepare_training()
    engine, zero = trainer.model, trainer.model.optimizer
    module = engine.module
    facts = {
        "groups": groups, "zero_stage": engine.zero_optimization_stage(), "bf16": engine.bfloat16_enabled(),
        "gradient_clipping": engine.gradient_clipping(), "wrapper": type(zero).__name__,
        "param_dtypes": sorted({str(p.dtype) for p in module.parameters()}),
        "trainable": sum(p.numel() for p in module.parameters() if p.requires_grad),
    }  # fmt: skip
    print(json.dumps(facts, indent=1), flush=True)
    names = {p: n for n, p in module.named_parameters()}
    rec: dict = {}
    build = module.backbone.build_inputs

    def recording_build(*a, **kw):
        inputs = build(*a, **kw)
        rec["inputs"] = {k: inputs[k].detach().cpu().clone() for k in ("hidden_states", "encoder_hidden_states")}
        return inputs

    module.backbone.build_inputs = recording_build
    if hasattr(module, "l1_loss"):  # the oft head: the regression and its targets
        module.l1_loss.register_forward_hook(
            lambda m, a, o: rec.update(pred=a[0].detach().cpu().clone(), target=a[1].detach().cpu().clone())
        )
    else:  # the flow heads: the (repeated) targets the head gets; pred = the called submodule's output (gr00t runs
        # its DiT as a module, the layerwise head only its action decoder)
        module.action_model.register_forward_pre_hook(lambda m, a: rec.update(target=a[1].detach().cpu().clone()))
        predicting = module.action_model.model if head() == "gr00t" else module.action_model.action_decoder
        predicting.register_forward_hook(lambda m, a, o: rec.update(pred=o.detach().cpu().clone()))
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
                        "lang": data[d.modality_keys["language"][0]][0]})  # fmt: skip
            examples.append(mix[i])
        rec["grads"] = {}
        lr = [g["lr"] for g in optimizer.param_groups]
        torch.manual_seed(SEED + s)  # the VAE posterior sample: the same draws on both sides
        # the Cosmos DiT's SDPA backward accumulates with atomics (flaky single-gradient diffs run to run):
        # the math backend on both sides, as scripts/parity/cosmos_policy_train.py
        with sdpa_kernel(SDPBackend.MATH) if wm() == "cosmos" else contextlib.nullcontext():
            loss = trainer._train_step(examples)["action_dit_loss"]
        steps.append({"lr": lr, "loss": loss, "grad_norm": float(engine.get_global_grad_norm()),
                      "inputs": rec["inputs"], "pred": rec["pred"], "target": rec["target"], "grads": rec["grads"]})  # fmt: skip
        print(f"step {s}: lr {lr} loss {loss!r} grad norm {steps[-1]['grad_norm']!r}", flush=True)
    masters = {}  # DeepSpeed's flat float32 partitions (one rank: the whole group), split back into parameters
    for flat, group in zip(zero.single_partition_of_fp32_groups, zero.bit16_groups, strict=True):
        offset = 0
        for p in group:
            masters[names[p]] = sha(flat[offset : offset + p.numel()].view_as(p))
            offset += p.numel()
    torch.save({"facts": facts, "init": init, "raw": raw, "steps": steps, "masters": masters}, out)


def ours(cut: str, ref_file: str, run_dir: str) -> None:
    import torch.distributed as dist

    from openram.models.starvla import StarVLAProcessor
    from openram.models.starvla.convert_starvla_checkpoint import init_policy, rename
    from openram.trainer import TrainingArguments, train

    r = torch.load(ref_file, weights_only=False)
    config = run_config()
    policy = init_policy(cut, config)
    # the flow heads' state encoder is unused on LIBERO (state None): rename drops it, nothing of ours matches it
    init = {n: v for k, v in r["init"].items() if (n := rename(k, config.head, wm()))}
    assert not policy.load_state_dict(init, strict=False).unexpected_keys
    processor = StarVLAProcessor(config, tokenizer_file=Path(cut) / "tokenizer/tokenizer.json")
    dataset = []
    for x in r["raw"]:
        (prim,), (wrist,) = ([v for k, v in x["video"].items() if ("wrist" in k) == w] for w in (False, True))
        dataset.append({"observation.images.image": torch.from_numpy(prim[-1:]),
                        "observation.images.wrist_image": torch.from_numpy(wrist[-1:]), "task": x["lang"],
                        "action": torch.from_numpy(x["action"]).float(),
                        "action.is_pad": torch.zeros(len(x["action"]), dtype=torch.bool)})  # fmt: skip
    import yaml

    t = yaml.safe_load((RUN / "config.yaml").read_text())["trainer"]
    lr = t["learning_rate"]
    args = TrainingArguments(
        output_dir=run_dir, batch_size=BATCH, num_epochs=1, total_steps=TOTAL, max_steps=STEPS, hf_warmup=True,
        warmup_ratio=WARMUP / TOTAL, deepspeed_clipping=True, cast_forward_inputs=False, shuffle=False, seed=42,
        log_every=1, lr=lr["base"], lr_groups={"head": lr["action_model"]}, betas=tuple(t["optimizer"]["betas"]),
        weight_decay=t["optimizer"]["weight_decay"], min_lr_ratio=t["scheduler_specific_kwargs"]["min_lr"] / lr["base"],
        max_grad_norm=t["gradient_clipping"],
    )  # fmt: skip
    dist.init_process_group("nccl")
    torch.cuda.set_device(0)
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
    # torch 2.6's fully_shard has no `ignored_params` (and wants one dtype per unit): the frozen UMT5 / VAE are detached
    # while the policy is sharded, so they stay plain bf16 modules on the device, as `ignored_params` leaves them
    shard = trainer_module.fully_shard

    def shard_frozen_apart(module, ignored_params=None, **kw):
        frozen = {n: module.get_submodule(n) for n in module.frozen_modules()} if ignored_params else {}
        for n in frozen:
            parent, attr = n.rsplit(".", 1)
            setattr(module.get_submodule(parent), attr, torch.nn.Identity())
        out = shard(module, **kw)
        for n, m in frozen.items():
            parent, attr = n.rsplit(".", 1)
            setattr(module.get_submodule(parent), attr, m)
        return out

    trainer_module.fully_shard = shard_frozen_apart

    def record_inputs(module, args_, kwargs):
        torch.manual_seed(SEED + len(rec["steps"]))  # as the reference before each step
        rec["steps"].append({"inputs": {}})

    def put(name, value):
        rec["steps"][-1]["inputs"][name] = value.detach().cpu().clone()

    policy.register_forward_pre_hook(record_inputs, with_kwargs=True)
    if wm() == "cosmos":
        forward_diffusers = policy.backbone.dit.forward_diffusers

        def recording_forward(x, *a, **kw):  # hooks do not fire on direct method calls
            put("hidden_states", x)
            return forward_diffusers(x, *a, **kw)

        policy.backbone.dit.forward_diffusers = recording_forward
    else:
        policy.backbone.dit.patch_embedding.register_forward_pre_hook(lambda m, a: put("hidden_states", a[0]))
    policy.backbone.text_encoder.register_forward_hook(lambda m, a, o: put("encoder_hidden_states", o))
    predicting = (policy.head if config.head == "oft"
                  else policy.head.model if config.head == "gr00t" else policy.head.action_decoder)  # fmt: skip
    predicting.register_forward_hook(lambda m, a, o: rec["steps"][-1].__setitem__("pred", o.detach().cpu().clone()))
    policy.register_forward_hook(
        lambda m, a, kw, o: rec["steps"][-1].__setitem__("target", kw["actions"].cpu().clone()), with_kwargs=True
    )
    with sdpa_kernel(SDPBackend.MATH) if wm() == "cosmos" else contextlib.nullcontext():  # as the reference side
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
    to_ref = {n: k for k in r["masters"] if (n := rename(k, config.head, wm()))}  # our name -> theirs (all we load)
    print(json.dumps(r["facts"], indent=1))
    ok = len(r["steps"]) == len(o["steps"]) == len(metrics)
    for s, (a, b, m) in enumerate(zip(r["steps"], o["steps"], metrics, strict=False)):
        ri, oi = a["inputs"], b["inputs"]
        if config.head == "oft":
            targets = torch.equal(a["target"], b["target"].to(a["target"].dtype))
        else:  # the flow heads' targets: in the features' dtype, the batch repeated (the reference's forward)
            repeats = (config.gr00t if config.head == "gr00t" else config.pi).repeated_diffusion_steps
            targets = torch.equal(a["target"], b["target"].to(a["target"].dtype).repeat(repeats, 1, 1))
        same = {
            "latents": torch.equal(ri["hidden_states"].bfloat16(), oi["hidden_states"].bfloat16()),
            "context": torch.equal(ri["encoder_hidden_states"], oi["encoder_hidden_states"]),
            "targets": targets,
            "pred": torch.equal(a["pred"], b["pred"]),
            "loss": a["loss"] == m["loss"],
            "grad_norm": a["grad_norm"] == m["grad_norm"],
        }
        g = sum(a["grads"].get(to_ref[k]) == v for k, v in b["grads"].items())
        ok &= all(same.values()) and g == len(a["grads"]) == len(b["grads"])
        print(f"step {s}: {same}; loss {a['loss']!r} vs {m['loss']!r}; grad norm {a['grad_norm']!r} vs "
              f"{m['grad_norm']!r}; lr {a['lr']} vs {m['lr']!r}; gradients identical {g} / {len(a['grads'])} "
              f"(ours {len(b['grads'])}); latents {ri['hidden_states'].dtype}")  # fmt: skip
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
