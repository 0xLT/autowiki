# deepwiki

Open-source LangChain/LangGraph CLI that researches topics, writes cited markdown reports, and safely syncs selected findings into a local wiki.

This repository is in MVP scaffolding. The CLI currently exposes command stubs for:

- `deepwiki init`
- `deepwiki doctor`
- `deepwiki research`
- `deepwiki sync`

## Development

```bash
uv sync
uv run deepwiki --help
uv run pytest
```
