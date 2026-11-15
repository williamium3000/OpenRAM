# actionkit

A general training framework for action models (World Action Models, VLAs, diffusion policies, VLM-as-policy).
Design: `docs/DESIGN.md`. Implementation plan: `docs/IMPLEMENTATION_PLAN.md`.

```bash
uv sync --extra dev
uv run pytest
uv run ruff check . && uv run ruff format --check . && uv run pyright
```
