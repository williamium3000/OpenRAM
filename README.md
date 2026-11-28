# OpenRAM

A fully open-sourced codebase for modular robot action model pretraining and fine-tuning: World Action Models, VLAs, diffusion policies and VLM-as-policy. Package: `openram`.
Design: `docs/DESIGN.md`. Implementation plan: `docs/IMPLEMENTATION_PLAN.md`.

```bash
uv sync --extra dev
uv run pytest
uv run ruff check . && uv run ruff format --check . && uv run pyright
```
