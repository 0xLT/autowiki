# deepwiki

`deepwiki` is an open-source LangChain/LangGraph CLI for researching a topic, writing a cited markdown report, and safely syncing selected findings into a local markdown wiki.

The MVP is intentionally conservative:

- Research produces a human-readable report artifact first.
- Sync is dry-run by default and prints the proposed wiki changes.
- Durable wiki writes require `--apply`.
- New wiki pages require explicit opt-in with `--new-pages`.

## What it does

1. Runs a small LangGraph research graph over a topic.
2. Uses LangChain chat model and search integrations to collect and synthesize findings.
3. Writes a structured markdown report with summary, findings, entities, claims, contradictions, and sources.
4. Routes report entities to existing local wiki pages by title, alias, normalized match, or bounded fuzzy match.
5. Previews or applies safe rewrites to existing wiki pages.

## Install for development

```bash
uv sync
uv run deepwiki --help
uv run pytest
```

## Initialize a workspace

Create a local workspace with config, env examples, wiki templates, and reports directory:

```bash
uv run deepwiki init
```

This creates, without overwriting existing files:

- `config.yaml`
- `.env.example`
- `wiki/SCHEMA.md`
- `wiki/Index.md`
- `wiki/Log.md`
- `reports/`

## Configuration and API keys

Default `config.yaml`:

```yaml
wiki:
  path: wiki
reports:
  path: reports
provider:
  name: openai
  model: gpt-4o-mini
search:
  provider: tavily
  max_results: 5
```

Supported model providers:

- `openai` requires `OPENAI_API_KEY`
- `anthropic` requires `ANTHROPIC_API_KEY`
- `codex` uses a local Codex CLI ChatGPT login and delegates model calls to `codex exec`
- `claude-code` uses a local Claude Code subscription login and delegates model calls to `claude -p`
- `fake` requires no key and is intended for tests/offline development

Supported search providers:

- `tavily` requires `TAVILY_API_KEY`
- `fake` requires no key and is intended for tests/offline development

Put keys in `.env` or export them in the shell:

```bash
cp .env.example .env
# edit .env and set OPENAI_API_KEY or ANTHROPIC_API_KEY, plus TAVILY_API_KEY
```

To use a Codex subscription-backed login instead of manually managing an OpenAI API key:

```yaml
provider:
  name: codex
  model: gpt-5.5
```

Run `codex login` first. If your Codex auth directory is not `~/.codex`, set `CODEX_HOME`
to the logged-in Codex home. DeepWiki validates the local OAuth cache, but Codex CLI owns
token refresh and request execution. If the binary is not named `codex` or is not on `PATH`,
set `CODEX_BIN`.

To use a Claude Code subscription-backed login instead of manually managing an Anthropic API key:

```yaml
provider:
  name: claude-code
  model: sonnet
```

Run `claude auth login` first, or run `claude setup-token` and set `CLAUDE_CODE_OAUTH_TOKEN`.
If your Claude Code config directory is not `~/.claude`, set `CLAUDE_CONFIG_DIR`. DeepWiki
validates `claude auth status --json`, but Claude Code owns token refresh and request execution.
If the binary is not named `claude` or is not on `PATH`, set `CLAUDE_BIN`.

## Check setup with doctor

```bash
uv run deepwiki doctor
```

`doctor` validates `config.yaml`, wiki and reports paths, selected provider configuration, and required environment variables. Missing or invalid items are printed as actionable messages.

## Research a topic

```bash
uv run deepwiki research "LangGraph"
```

The command writes a report under the configured reports directory and prints counts for sources, findings, and warnings.

## Sync reports into the wiki

Dry-run is the default and modifies no files:

```bash
uv run deepwiki sync
```

With no report argument, `sync` previews every markdown report in the configured reports directory.
You can still sync a single report explicitly:

```bash
uv run deepwiki sync reports/langgraph.md
```

Dry-run output includes:

- mode
- touched pages
- proposed claims
- sources
- new entity candidates
- `no files modified`

Apply changes explicitly:

```bash
uv run deepwiki sync reports/langgraph.md --apply
```

Allow new pages only when you want unmatched entities to become wiki pages:

```bash
uv run deepwiki sync reports/langgraph.md --apply --new-pages
```

For a blank or mostly blank wiki, this is the normal first integration command:

```bash
uv run deepwiki sync --apply --new-pages
```

Apply mode creates the new page, appends source-backed claims and sources, updates
`wiki/Index.md`, and appends an audit entry to `wiki/Log.md`.

## Research and sync fast path

Run research, then immediately preview the sync:

```bash
uv run deepwiki research "LangGraph" --sync
```

Run research and apply the sync:

```bash
uv run deepwiki research "LangGraph" --sync --apply
```

`--apply` implies `--sync` for the research command.
Add `--new-pages` when you want the research command to create wiki pages for unmatched entities:

```bash
uv run deepwiki research "LangGraph" --sync --apply --new-pages
```

## Safety model

`deepwiki` treats the local wiki as durable user data.

- `sync` is dry-run by default.
- File mutation requires `--apply`.
- Creating new wiki pages requires `--new-pages`.
- New page creation updates `wiki/Index.md`.
- Reports without the required structured sections are rejected.
- Existing page rewrites must preserve required `Summary`, `Claims`, and `Sources` sections.
- Unexpected page renames are rejected.
- Routed paths must stay inside the wiki directory.
- Apply mode appends an audit entry to `wiki/Log.md` with date, report path, touched pages, and unresolved contradictions.

See `wiki/SCHEMA.md` for the local wiki contract. It documents user wiki data, not agent instructions.

## LangChain/LangGraph architecture

The research path uses LangGraph to coordinate a sequence of research nodes:

- landscape
- pinpoint
- contradiction
- recency
- synthesis

LangChain integrations provide the configured chat model and Tavily search tool. Test and offline paths use fake providers so graph behavior can be exercised without real API keys.

The sync path is also a LangGraph graph:

- parse report
- route entities
- preview
- rewrite pages
- validate
- apply

That separation keeps research, report generation, routing, and durable wiki mutation inspectable and testable.

## Release checklist

Before cutting an open-source release:

- [ ] `uv run pytest`
- [ ] `uv run python -m compileall -q src`
- [ ] `uv build`
- [ ] Verify no secrets are committed (`.env`, API keys, tokens, local reports with private data).
- [ ] Confirm `config.example.yaml` and `.env.example` match supported providers.
- [ ] Confirm the repository has the intended license file.
- [ ] Run `uv run deepwiki init` in a temporary directory.
- [ ] Run `uv run deepwiki doctor` against that temporary workspace.
- [ ] Run a demo command such as `uv run deepwiki research "LangGraph" --sync` with valid API keys or fake providers.
