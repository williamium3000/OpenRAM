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
| StarVLA QwenOFT (Qwen3-VL-4B) | LIBERO | ✓ | ✓ | 97.70 vs 98.05 (released) | `docs/models/starvla.md` |
| LeWM | PushT (+ TwoRoom, Reacher, Cube: E) | ✓ | ✓ (PushT) | 96.0 vs 96.0 | `docs/models/lewm.md` |
| VLA-0 | LIBERO | ✓ | ✓ | training | `docs/models/vla0.md` |
| SimVLA | LIBERO | ✓ | ✓ | training | `docs/models/simvla.md` |
| SmolVLA | LIBERO | ✓ (2 of 4 suites; rerun) | ✓ | 73.75 (released: 68.25, same harness) | `docs/models/smolvla.md` |

```bash
uv sync --extra dev
uv run pytest
uv run ruff check . && uv run ruff format --check . && uv run pyright
```
