# autowiki

`autowiki` is an open-source LangChain/LangGraph CLI for researching a topic, writing a cited markdown report, and safely syncing selected findings into a local markdown wiki.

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

## Install

Recommended v0.1 install path: run the tagged GitHub release with `uvx`.

```bash
uvx --from git+https://github.com/0xLT/autowiki.git@v0.1.0 autowiki --help
```

Use this path for the v0.1 public launch because the package is not published to PyPI yet. After PyPI publication, this section should switch to the PyPI `uvx autowiki` command.

## Install for development

```bash
git clone https://github.com/0xLT/autowiki.git
cd autowiki
uv sync
uv run autowiki --help
uv run pytest
```

## Initialize a workspace

Create a local workspace with config, env examples, wiki templates, and reports directory:

```bash
uv run autowiki init
```

This creates, without overwriting existing files:

- `config.yaml`
- `.env.example`
- `wiki/SCHEMA.md`
- `wiki/Index.md`
- `wiki/Log.md`
- `reports/`

After init, run `uv run autowiki doctor` inside the workspace. Doctor prints the exact missing path, key, binary, or OAuth setup step and ends with the next command to try again.

## Try it without API keys

Autowiki has a first-class fake-provider demo mode for local evaluation, tests, and offline development. It does not call OpenAI, Anthropic, Claude Code, Codex, Tavily, or any network-backed provider. Fake mode is deterministic and intentionally limited; switch to the real-provider configuration below when you want live model and search results.

From a clean checkout:

```bash
git clone https://github.com/0xLT/autowiki.git
cd autowiki
uv sync
mkdir -p demo/reports
cp examples/no-key-demo/config.yaml demo/config.yaml
cp -R examples/no-key-demo/wiki demo/wiki
cd demo
uv --project .. run autowiki doctor
uv --project .. run autowiki research "LangGraph" --sync
```

The demo command writes a source-backed report artifact such as `demo/reports/langgraph.md` and prints sync dry-run output that touches `LangGraph.md` before ending with `no files modified`. Because sync dry-run is the default, the demo is safe to run repeatedly.

The `examples/no-key-demo/` directory also includes a hand-authored sample report and expected dry-run output:

```bash
cd autowiki/examples/no-key-demo
uv --project ../.. run autowiki sync reports/langgraph.md
cat expected-sync-dry-run.txt
```

Use the fake providers in any workspace with:

```yaml
provider:
  name: fake
  model: fake-model
search:
  provider: fake
  results:
    - title: LangGraph docs
      url: https://example.com/langgraph
      content: LangGraph supports stateful agents.
```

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

- `fake` requires no key and is intended for the no-key demo, tests, and offline development. Pair it with `search.provider: fake`.
- `openai` requires `OPENAI_API_KEY` in `.env` or the shell. Pair it with `search.provider: tavily` for live web search.
- `anthropic` requires `ANTHROPIC_API_KEY` in `.env` or the shell. Pair it with `search.provider: tavily` for live web search.
- `codex` uses a local Codex CLI ChatGPT login and delegates model calls to `codex exec`. Run `codex login` first; set `CODEX_HOME` or `CODEX_BIN` only for non-default paths.
- `claude-code` (or `claude`) uses a local Claude Code subscription login and delegates model calls to `claude -p`. Run `claude auth login`, or run `claude setup-token` and set `CLAUDE_CODE_OAUTH_TOKEN`; set `CLAUDE_BIN` only for non-default paths.

Supported search providers:

- `fake` requires no key and is intended for the no-key demo, tests, and offline development.
- `tavily` requires `TAVILY_API_KEY` in `.env` or the shell.

Put keys in `.env` or export them in the shell:

```bash
cp .env.example .env
# edit .env and set the key for your selected provider/search path
uv run autowiki doctor
```

To use a Codex subscription-backed login instead of manually managing an OpenAI API key:

```yaml
provider:
  name: codex
  model: gpt-5.5
```

Run `codex login` first. If your Codex auth directory is not `~/.codex`, set `CODEX_HOME`
to the logged-in Codex home. Autowiki validates the local OAuth cache, but Codex CLI owns
token refresh and request execution. If the binary is not named `codex` or is not on `PATH`,
set `CODEX_BIN`.

To use a Claude Code subscription-backed login instead of manually managing an Anthropic API key:

```yaml
provider:
  name: claude-code
  model: sonnet
```

Run `claude auth login` first, or run `claude setup-token` and set `CLAUDE_CODE_OAUTH_TOKEN`.
If your Claude Code config directory is not `~/.claude`, set `CLAUDE_CONFIG_DIR`. Autowiki
validates `claude auth status --json`, but Claude Code owns token refresh and request execution.
If the binary is not named `claude` or is not on `PATH`, set `CLAUDE_BIN`.

## Check setup with doctor

```bash
uv run autowiki doctor
```

`doctor` validates `config.yaml`, wiki and reports paths, selected provider configuration, and required environment variables. Missing or invalid items are printed as actionable messages.

## Research a topic

```bash
uv run autowiki research "LangGraph"
```

The command writes a report under the configured reports directory and prints counts for sources, findings, and warnings.

## Sync reports into the wiki

Dry-run is the default and modifies no files:

```bash
uv run autowiki sync
```

With no report argument, `sync` previews every markdown report in the configured reports directory.
You can still sync a single report explicitly:

```bash
uv run autowiki sync reports/langgraph.md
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
uv run autowiki sync reports/langgraph.md --apply
```

Allow new pages only when you want unmatched entities to become wiki pages:

```bash
uv run autowiki sync reports/langgraph.md --apply --new-pages
```

For a blank or mostly blank wiki, this is the normal first integration command:

```bash
uv run autowiki sync --apply --new-pages
```

Apply mode creates the new page, appends source-backed claims and sources, updates
`wiki/Index.md`, and appends an audit entry to `wiki/Log.md`.

## Research and sync fast path

Run research, then immediately preview the sync:

```bash
uv run autowiki research "LangGraph" --sync
```

Run research and apply the sync:

```bash
uv run autowiki research "LangGraph" --sync --apply
```

`--apply` implies `--sync` for the research command.
Add `--new-pages` when you want the research command to create wiki pages for unmatched entities:

```bash
uv run autowiki research "LangGraph" --sync --apply --new-pages
```

## Safety model

`autowiki` treats the local wiki as durable user data.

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

- [ ] Confirm `README.md` names exactly one recommended user install path. For v0.1, use the tagged GitHub `uvx --from git+https://github.com/0xLT/autowiki.git@v0.1.0 autowiki` path; do not advertise PyPI until the package is published there.
- [ ] Confirm `CHANGELOG.md` has a dated v0.1 section with capabilities and known limitations.
- [ ] `uv run pytest`
- [ ] `uv run python -m compileall -q src`
- [ ] `rm -rf dist && uv build`
- [ ] Inspect artifact contents:
  - [ ] `tar -tzf dist/autowiki-0.1.0.tar.gz | sort`
  - [ ] `python -m zipfile -l dist/autowiki-0.1.0-py3-none-any.whl`
  - [ ] Confirm `README.md`, `CHANGELOG.md`, and `LICENSE` are present where expected.
  - [ ] Confirm source files, package metadata, tests, and test fixtures are present.
  - [ ] Confirm local/private data are absent: `.env`, API keys, tokens, generated private reports, local wiki contents, `.git`, cache directories, and build logs.
- [ ] Confirm `config.example.yaml` and `.env.example` match supported providers.
- [ ] Confirm the repository has the intended MIT `LICENSE` file and package metadata.
- [ ] Run the documented [real-provider release smoke test](docs/release-smoke-test.md) from a temporary directory with at least one API-key model provider plus Tavily.
- [ ] Record the smoke-test doctor, report, sync dry-run, artifact inspection, and tag SHA in the release notes.
- [ ] Tag the release (`git tag v0.1.0`) only after the above checks pass, then push the tag and create the GitHub release from the changelog notes.
