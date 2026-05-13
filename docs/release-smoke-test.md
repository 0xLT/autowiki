# Release smoke test: real providers

Use this manual smoke path before tagging a public release. It exercises a real API-key model provider plus Tavily search from a temporary workspace, then previews a wiki sync dry-run. It is intentionally not part of CI because it makes paid external API calls.

The commands below read credentials only from the shell environment or the temporary workspace's local `.env` file. Do not put API keys in tracked files, command history, screenshots, or release notes.

## Prerequisites

- Python 3.11 or newer
- `uv`
- A clean autowiki checkout
- At least one model key and Tavily:
  - `OPENAI_API_KEY` for the default OpenAI path, or `ANTHROPIC_API_KEY` for the Anthropic alternate
  - `TAVILY_API_KEY`

Optional subscription-backed checks can also use a local Codex or Claude Code login; see the final section.

## OpenAI + Tavily smoke path

Run from any directory outside the repository:

```bash
export AUTOWIKI_REPO=/absolute/path/to/autowiki
export SMOKE_DIR=$(mktemp -d)

uv --project "$AUTOWIKI_REPO" sync
uv --project "$AUTOWIKI_REPO" run autowiki init "$SMOKE_DIR"
cd "$SMOKE_DIR"
cp .env.example .env
```

Edit only the local `$SMOKE_DIR/.env` file:

```bash
OPENAI_API_KEY=sk-...
TAVILY_API_KEY=tvly-...
```

Alternatively, export the same keys in your shell instead of writing `.env`.

Keep `config.yaml` on the real OpenAI/Tavily path:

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

Validate setup without making a provider request:

```bash
uv --project "$AUTOWIKI_REPO" run autowiki doctor .
```

Expected success signals:

- `OK config.yaml`
- `OK wiki path: wiki`
- `OK reports path: reports`
- `OK provider env: OPENAI_API_KEY`
- `OK search env: TAVILY_API_KEY`
- `OK model provider`
- `OK search provider`
- `Doctor passed: openai / gpt-4o-mini; search=tavily`

Expected failure signals and fixes:

- `MISSING OPENAI_API_KEY` or `MISSING TAVILY_API_KEY`: add the missing key to `$SMOKE_DIR/.env` or export it in the shell, then rerun doctor.
- `INVALID model provider`: confirm the selected provider name and model are supported and the key is valid for that provider.
- `INVALID search provider`: confirm `search.provider: tavily`, `TAVILY_API_KEY`, and `langchain-tavily` are available through `uv --project "$AUTOWIKI_REPO" sync`.

Run research and a sync preview:

```bash
uv --project "$AUTOWIKI_REPO" run autowiki research "LangGraph release smoke test" --sync
```

Expected success signals:

- Progress lines for the research graph, including search and synthesis stages.
- `report: reports/langgraph-release-smoke-test.md` or another slugged report under `reports/`.
- `sources: N` where `N` is greater than zero.
- `findings: N` where `N` is greater than zero.
- Sync dry-run output containing `mode: dry-run` and ending with `no files modified`.

Expected failure signals:

- `error: ...` from the research command means the smoke failed; keep the temporary workspace for diagnosis and include the error text in the release notes.
- Provider authentication, quota, rate-limit, or network failures should be treated as external-provider failures, not CI failures.
- A report with zero sources or zero findings is not a successful release smoke even if the command exits zero.

Confirm the dry-run sync path can also be run explicitly:

```bash
uv --project "$AUTOWIKI_REPO" run autowiki sync
```

Expected success signals:

- `reports: 1` or more.
- Each report preview includes `mode: dry-run`.
- The final output contains `no files modified` for each preview.

Cleanup after recording the smoke result:

```bash
cd /
rm -rf "$SMOKE_DIR"
```

## Anthropic + Tavily alternate

Use this when the OpenAI key is unavailable or when validating both paid API-key model paths.

In the same temporary workspace, set `ANTHROPIC_API_KEY` and `TAVILY_API_KEY` in `.env` or the shell, then change only the provider section:

```yaml
provider:
  name: anthropic
  model: claude-sonnet-4-5
search:
  provider: tavily
  max_results: 5
```

Run the same commands:

```bash
uv --project "$AUTOWIKI_REPO" run autowiki doctor .
uv --project "$AUTOWIKI_REPO" run autowiki research "LangGraph release smoke test" --sync
uv --project "$AUTOWIKI_REPO" run autowiki sync
```

Expected success signals are the same as OpenAI except doctor should print `OK provider env: ANTHROPIC_API_KEY` and `Doctor passed: anthropic / claude-sonnet-4-5; search=tavily`.

## Optional Codex CLI + Tavily check

Use this only when a maintainer has a subscription-backed Codex CLI login available. It still requires Tavily for real search.

Prerequisites:

```bash
codex login
# Optional only for non-default paths:
# export CODEX_HOME=/path/to/codex-home
# export CODEX_BIN=/path/to/codex
```

Set `TAVILY_API_KEY` in `.env` or the shell, then set:

```yaml
provider:
  name: codex
  model: gpt-5.5
search:
  provider: tavily
  max_results: 5
```

Run:

```bash
uv --project "$AUTOWIKI_REPO" run autowiki doctor .
uv --project "$AUTOWIKI_REPO" run autowiki research "LangGraph release smoke test" --sync
```

Success signals:

- Doctor prints `OK model provider`, `OK search provider`, and `Doctor passed: codex / gpt-5.5; search=tavily`.
- Research writes a report, prints nonzero sources and findings, and the sync preview remains a dry-run.

Common failure signals:

- `missing Codex auth file`: run `codex login`, or set `CODEX_HOME` to the logged-in Codex home.
- `Codex CLI command not found`: install Codex CLI or set `CODEX_BIN`.
- `Codex CLI timed out` or nonzero exit: capture the Codex stderr excerpt and treat the optional check as failed.

## Optional Claude Code + Tavily check

Use this only when a maintainer has a subscription-backed Claude Code login available. It still requires Tavily for real search.

Prerequisites:

```bash
claude auth login
# Alternative: claude setup-token, then set CLAUDE_CODE_OAUTH_TOKEN in .env or the shell.
# Optional only for non-default paths:
# export CLAUDE_CONFIG_DIR=/path/to/claude-config
# export CLAUDE_BIN=/path/to/claude
```

Set `TAVILY_API_KEY` in `.env` or the shell, then set:

```yaml
provider:
  name: claude-code
  model: sonnet
search:
  provider: tavily
  max_results: 5
```

Run:

```bash
uv --project "$AUTOWIKI_REPO" run autowiki doctor .
uv --project "$AUTOWIKI_REPO" run autowiki research "LangGraph release smoke test" --sync
```

Success signals:

- Doctor prints `OK model provider`, `OK search provider`, and `Doctor passed: claude-code / sonnet; search=tavily`.
- Research writes a report, prints nonzero sources and findings, and the sync preview remains a dry-run.

Common failure signals:

- `missing Claude Code credentials`: run `claude auth login`, or use `claude setup-token` and set `CLAUDE_CODE_OAUTH_TOKEN`.
- `Claude Code CLI command not found`: install Claude Code or set `CLAUDE_BIN`.
- `Claude Code timed out` or nonzero exit: capture the Claude stderr excerpt and treat the optional check as failed.

## Release report template

Paste this into the release notes or internal release issue:

```text
Real-provider release smoke:
- Date/time:
- Commit SHA:
- Temporary workspace: deleted after run? yes/no
- Provider path: openai+tavily / anthropic+tavily / codex+tavily / claude-code+tavily
- Doctor: pass/fail, notable output
- Research report path: reports/...
- Sources count:
- Findings count:
- Sync dry-run: pass/fail, confirmed "no files modified": yes/no
- Optional CLI provider check: not run/pass/fail
- Notes:
```
