# AGENTS.md

This file gives guidance to coding agents working in this repository. It is repository guidance for contributors and automation.

For the local wiki data contract, read `wiki/SCHEMA.md` instead. `wiki/SCHEMA.md` describes user-authored markdown wiki pages and routing conventions; it is not an agent operating guide.

## Project overview

`autowiki` is a Python CLI package that uses LangChain and LangGraph to research topics, write cited markdown reports, and safely sync selected findings into a local markdown wiki.

Core commands:

- `autowiki init`
- `autowiki doctor`
- `autowiki research "topic"`
- `autowiki sync [REPORT]`

## Development commands

Use `uv` for dependency management and command execution:

```bash
uv sync
uv run autowiki --help
uv run pytest
uv run python -m compileall -q src
uv build
```

## Repository conventions

- Keep changes small and aligned with the current ticket.
- Prefer simple functions and dataclasses over new frameworks or abstractions.
- Match the existing Typer CLI, Pydantic model, and pytest patterns.
- Put source code under `src/autowiki/` and tests under `tests/`.
- Tests must not require real OpenAI, Anthropic, or Tavily API keys; use fake providers or fixtures.
- Do not commit local `.env` files, API keys, generated private reports, or user wiki contents.

## Safety conventions

The wiki sync flow is safety-critical because it mutates user files.

- Dry-run must remain the default behavior.
- Durable writes must require explicit `--apply`.
- New page creation must require explicit `--new-pages`.
- Rewrites must preserve required wiki sections.
- Validation should reject path traversal, missing required sections, and unexpected page renames.
- Apply-mode changes should be auditable in `wiki/Log.md`.

When changing sync behavior, add or update tests that prove dry-run does not mutate files and apply only mutates expected files.
