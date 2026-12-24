# openram — agent notes

## Remote experiments (full rules: `docs/remote_workflow.md`)
- Code is authoritative **locally** (this repo); the user audits it here at any time. Never edit code only on a server.
- Artifacts (checkpoints, datasets, embeddings, fixtures > a few MB) live **only on the server**; never pull their bytes back.
- Every remote command is a stateless `ssh <host> "cd <dir> && ..."`; no interactive sessions. Servers may have no internet.
- Long jobs run in remote tmux and write `runs/<exp>/{config.yaml,metrics.jsonl,status.json,train.log}`; read those, never `capture-pane`.
- Always `scripts/sync.sh <host>` before running anything remotely.
- Scripts: `scripts/sync.sh <host>`, `scripts/run.sh <host> <exp> <cmd...>`, `scripts/watch.sh <host> <exp>`.

Server-specific notes (hosts, directory layout, network) are in `CLAUDE.local.md` (git-ignored).

## Code principles (the framework's guiding outline, docs/IMPLEMENTATION_PLAN.md §0)
1. Simple, elegant, concise, minimal. Audience: researchers and AI coding agents. No fool-proof wrapping, no
   options or helpers without a consumer; validation only where it catches silent, likely errors.
2. Decoupled and modular. Extract shared code only when it is heavily reused; otherwise copy (`# Copied from`).

## Workflow
- TDD: tests first, then code, then ruff + pyright + pytest, then an independent review (over-engineering counts as a defect).
- Checks: `uv run ruff check . && uv run ruff format --check . && uv run pyright && uv run pytest -q`.
- Never commit `/claude/` (Claude Code state, contains `.claude.json`). Commit only when the user asks.
