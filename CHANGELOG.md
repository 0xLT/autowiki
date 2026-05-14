# Changelog

All notable changes to `autowiki` will be documented in this file.

## [0.1.0] - 2026-05-14

### Added

- Initial Typer CLI with `autowiki init`, `autowiki doctor`, `autowiki research`, and `autowiki sync` commands.
- LangGraph-based research flow that writes cited markdown reports with summaries, findings, entities, claims, contradictions, and sources.
- LangGraph-based wiki sync flow that previews or applies selected report findings to a local markdown wiki.
- Conservative wiki safety model: sync is dry-run by default, durable writes require `--apply`, and new page creation requires `--new-pages`.
- Provider configuration for fake/offline evaluation, OpenAI, Anthropic, Codex CLI, Claude Code CLI, and Tavily search.
- No-key demo under `examples/no-key-demo/` for deterministic local evaluation without model or search credentials.
- Package metadata, README, MIT license, tests, and fixture data for source distribution and wheel builds.

### Known limitations

- v0.1 is an alpha release intended for local developer workflows, not hosted multi-user deployments.
- Live research requires a configured model provider and, for web search, Tavily credentials; the fake provider is deterministic but intentionally limited.
- Wiki sync only mutates local markdown files and expects pages to preserve the documented `Summary`, `Claims`, and `Sources` sections.
- New wiki pages are opt-in and generated from report entities; users should review dry-run output before applying changes.
- The blessed v0.1 install path is GitHub-based via `uvx`; PyPI publication is intentionally deferred until after public feedback on the initial release.
