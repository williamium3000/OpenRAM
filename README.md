# OpenRAM

A fully open-sourced codebase for modular robot action model pretraining and fine-tuning: World Action Models, VLAs, diffusion policies and VLM-as-policy. Package: `openram`.
Design: `docs/DESIGN.md`. Implementation plan: `docs/IMPLEMENTATION_PLAN.md`.

This is the development branch: every model in progress, with its parity harnesses (`scripts/parity/`) and notes
(`docs/models/<model>.md`). `main` holds the finished reproductions only.

## Models

E = inference / closed-loop eval bit-identical to the reference; T = training steps bit-identical to the reference
trainer; R = trained from scratch with OpenRAM (success %, the reference's protocol).

| Model | Benchmark | E | T | R (ours vs reported) | Notes |
|---|---|---|---|---|---|
| FastWAM | LIBERO | ✓ | ✓ | 97.5 vs 97.75 | on `main` |
| ImageWAM | LIBERO | ✓ | ✓ | 97.8 vs 98.4 | on `main` |
| π0.5 | LIBERO | ✓ | ✓ | 96.75 vs 96.85 | on `main` |
| ReconVLA | CALVIN ABC→D | ✓ | ✓ | 3.87 vs 3.95 | on `main` |
| StarVLA QwenOFT (Qwen3-VL-4B) | LIBERO | ✓ | ✓ | 97.75 at the release's step 50k (80k: 97.70) vs 98.05 (released) | `docs/models/starvla.md` |
| LeWM | PushT, TwoRoom, Reacher, Cube | ✓ | ✓ | 96.0 vs 96.0 (PushT) | on `main` |
| VLA-0 | LIBERO | ✓ | ✓ | 94.1 vs 94.7 (shipped videos: 94.65) | `docs/models/vla0.md` |
| SimVLA | LIBERO | ✓ | ✓ | 98.05 vs 98.6 (released: 97.75, same harness) | `docs/models/simvla.md` |
| SmolVLA | LIBERO | ✓ | ✓ | 73.75 (released: 68.5, same harness) | on `main` |
| StarVLA WanOFT (Wan2.2-5B) | LIBERO | ✓ (93.25 both sides) | ✓ (1 GPU, cut DiT) | – | `docs/models/starvla.md` |
| GR00T N1.7 | LIBERO | ✓ | ✓ (1 + 2 GPUs) | 97.0 vs 97.0 (released: 97.25, same protocol) | `docs/models/gr00t.md` |
| Cosmos Policy | LIBERO | ✓ | ✓ (our trainer, 1 + 2 GPUs, optimizer included; deterministic) | deferred (recipe + data ready) | `docs/models/cosmos_policy.md` |
| LingBot-VA | LIBERO-Long | ✓ | ✓ (2 GPUs; 1 GPU on 10 blocks; data per-bit) | 94.0 vs 98.5 (released: 96.0, same harness) | `docs/models/lingbot_va.md` |
| DreamZero | DROID (open loop; sim needs Isaac Sim) | ✓ | ✓ (our trainer, 2 GPUs; deterministic, cut model) | – | `docs/models/dreamzero.md` |

## Fine-tuning modes

A recipe trains what its reference trains (frozen encoders stay frozen). Two `TrainingArguments`, set on the command
line like any recipe argument, change that for every model:

- `train_modules=('vlm',)`: also train these submodules in full (frozen ones inside them included), in train mode
  (e.g. SmolVLA's `vlm`, GR00T's `backbone`).
- `lora={'r':16,'alpha':32,'targets':'q_proj,v_proj'}`: PEFT's LoRA (its init and forward) on the plain `nn.Linear`s
  named by `targets` (full names or their last components); every other parameter is frozen, except `train_modules`
  (PEFT's `modules_to_save`, e.g. a freshly initialized action head). Exports are merged into the weights, written
  in float32 (a bf16 weight would round away a small delta), so `from_pretrained` loads them like a full fine-tune.
  Every key of `targets` must match a layer.

The first step raises if a `train_modules` module or every adapter gets no gradient (run under `no_grad`, detached, or
a weight used directly instead of calling its layer), and lists the adapters that get none, which stay untrained: on
layers outside the loss's graph (e.g. a VLM's last-layer query on prefix tokens nothing reads, as that weight would
in full fine-tuning) or under `no_grad` (e.g. a text encoder: narrow `targets`). Delays and per-module learning rates
(`lr_delays`, `lr_groups`) apply to adapters by prefix. Training with frozen parameters (any LoRA run, and an FSDP
unit (`_fsdp_modules`) only partly trained, whose frozen weights stay unsharded, a full copy per GPU) needs torch ≥ 2.7
(FSDP2's `ignored_params`; the torch 2.6 reference envs of StarVLA and SimVLA lack it). A LoRA target cannot share its
weight with another layer (tied embeddings).

```bash
uv sync --extra dev
uv run pytest
uv run ruff check . && uv run ruff format --check . && uv run pyright
```
