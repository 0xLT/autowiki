# Contributing to autowiki

Thanks for helping improve autowiki. This project is a Python CLI for researching topics and safely syncing selected findings into a local markdown wiki.

## Local setup from a clean checkout

1. Install Python 3.11 or newer.
2. Install uv: https://docs.astral.sh/uv/getting-started/installation/
3. Clone the repository and enter it:

   ```bash
   git clone https://github.com/0xLT/autowiki.git
   cd autowiki
   ```

4. Install dependencies:

   ```bash
   uv sync
   ```

5. Confirm the CLI starts:

   ```bash
   uv run autowiki --help
   ```

## Test and build commands

Run these before opening a pull request:

```bash
uv run pytest
uv run python -m compileall -q src
uv build
```

The GitHub Actions CI runs the same checks for pull requests and pushes to `main`.

## Configuration for local manual testing

Use the example files as templates:

```bash
cp .env.example .env
cp config.example.yaml config.yaml
```

Do not commit `.env`, `config.yaml`, generated reports, local wiki pages, or API keys. The repository keeps fixtures under `tests/fixtures/` for automated tests.

## Sync-safety invariants

The wiki sync flow mutates user-owned markdown files, so safety is part of the product contract:

- `autowiki sync` must remain a dry-run by default.
- Durable file writes must require explicit `--apply`.
- New wiki page creation must require explicit `--new-pages`.
- Dry-runs must not modify reports, wiki pages, indexes, logs, or other workspace files.
- Apply-mode changes must be auditable in `wiki/Log.md`.
- Existing page rewrites must preserve required `Summary`, `Claims`, and `Sources` sections.
- Validation must reject path traversal, missing required report sections, and unexpected page renames.
- Tests must not require real OpenAI, Anthropic, Tavily, Codex, or Claude credentials; use fake providers or fixtures.

When changing sync behavior, add or update tests that prove dry-run does not mutate files and apply mode only mutates the expected files.

## Pull request expectations

- Keep changes focused on the issue being addressed.
- Include tests for behavior changes when practical.
- Include the commands you ran in the PR description.
- Avoid committing generated artifacts from `dist/`, local reports, local wiki content, cache directories, or secrets.
