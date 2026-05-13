from __future__ import annotations

import os
import shlex
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from autowiki.models import Source

DEFAULT_CONFIG = """wiki:
  path: wiki
reports:
  path: reports
provider:
  name: openai
  model: gpt-4o-mini
search:
  provider: tavily
  max_results: 5
"""

ENV_EXAMPLE = """# Model provider options for config.yaml: fake, openai, anthropic, codex, claude-code, claude.
# Search provider options for config.yaml: fake, tavily.

# Required when provider.name is openai.
OPENAI_API_KEY=

# Required when provider.name is anthropic.
ANTHROPIC_API_KEY=

# Optional when provider.name is codex and Codex auth is not in ~/.codex.
# Run `codex login` first.
CODEX_HOME=

# Optional when the Codex CLI binary is not named codex or is not on PATH.
CODEX_BIN=

# Optional when provider.name is claude-code and credentials are not in ~/.claude.
# Run `claude auth login` first, or `claude setup-token` and set CLAUDE_CODE_OAUTH_TOKEN.
CLAUDE_CONFIG_DIR=

# Optional when the Claude Code CLI binary is not named claude or is not on PATH.
CLAUDE_BIN=

# Optional Claude Code subscription token from `claude setup-token`.
CLAUDE_CODE_OAUTH_TOKEN=

# Required when search.provider is tavily.
TAVILY_API_KEY=
"""

SCHEMA_TEMPLATE = """# Autowiki local wiki schema

This contract describes the local markdown wiki that Autowiki reads when it builds a dry-run sync route plan. It is user data, not agent operating guidance.

## Index.md

List canonical wiki pages as markdown links with optional aliases:

- [Canonical Title](RelativePage.md) aliases: Alias One, Alias Two

Page paths must be relative and must not traverse outside the wiki directory.

## Page frontmatter

Pages may define YAML frontmatter:

---
title: LangGraph
aliases:
  - LangGraph Platform
  - langgraph
---

`title` must be a string when present. `aliases` is optional and must be a list of strings. If `title` is omitted, Autowiki uses the first level-one heading, then the filename stem.

## Routing model

Routing is conservative: it proposes touched pages and candidate unmatched entities; it does not create pages or rewrite pages by default. Entities match existing pages by exact title/alias, normalized title/alias, then bounded fuzzy title/alias.

Each routed page receives matched entities plus claims and sources for that page.
"""

INDEX_TEMPLATE = """# Index

List canonical wiki pages and aliases here.

## Pages

"""

LOG_TEMPLATE = """# Log

Sync activity will be appended here.
"""


@dataclass(frozen=True)
class AutowikiConfig:
    wiki_path: Path
    reports_path: Path
    provider_name: str
    provider_model: str
    required_env: list[str]
    search_provider: str
    search_max_results: int
    search_required_env: list[str]
    search_results: list[Source]


def _as_mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a mapping")
    return value


def load_config(path: Path) -> AutowikiConfig:
    if not path.exists():
        raise FileNotFoundError(f"missing config file: {path}")

    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    root = _as_mapping(data, "config")
    wiki = _as_mapping(root.get("wiki", {}), "wiki")
    reports = _as_mapping(root.get("reports", {}), "reports")
    provider = _as_mapping(root.get("provider", {}), "provider")
    search = _as_mapping(root.get("search", {}), "search")

    required_env = provider.get("required_env", [])
    if not isinstance(required_env, list) or not all(isinstance(item, str) for item in required_env):
        raise ValueError("provider.required_env must be a list of strings")

    search_required_env = search.get("required_env", [])
    if not isinstance(search_required_env, list) or not all(isinstance(item, str) for item in search_required_env):
        raise ValueError("search.required_env must be a list of strings")

    search_max_results = search.get("max_results", 5)
    if not isinstance(search_max_results, int) or search_max_results < 1:
        raise ValueError("search.max_results must be a positive integer")

    raw_results = search.get("results", [])
    if not isinstance(raw_results, list):
        raise ValueError("search.results must be a list")
    try:
        search_results = [Source.model_validate(item) for item in raw_results]
    except Exception as exc:
        raise ValueError(f"search.results contains invalid source data: {exc}") from exc

    return AutowikiConfig(
        wiki_path=Path(str(wiki.get("path", "wiki"))),
        reports_path=Path(str(reports.get("path", "reports"))),
        provider_name=str(provider.get("name", "openai")),
        provider_model=str(provider.get("model", "gpt-4o-mini")),
        required_env=required_env,
        search_provider=str(search.get("provider", "tavily")),
        search_max_results=search_max_results,
        search_required_env=search_required_env,
        search_results=search_results,
    )


def load_env_file(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}

    values: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            values[key] = value
    return values


def _write_if_missing(path: Path, content: str, created: list[str], existing: list[str], root: Path) -> None:
    label = path.relative_to(root).as_posix()
    if path.exists():
        existing.append(label)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    created.append(label)


def init_workspace(root: Path) -> tuple[list[str], list[str]]:
    root.mkdir(parents=True, exist_ok=True)
    created: list[str] = []
    existing: list[str] = []

    _write_if_missing(root / "config.yaml", DEFAULT_CONFIG, created, existing, root)
    _write_if_missing(root / ".env.example", ENV_EXAMPLE, created, existing, root)
    _write_if_missing(root / "wiki" / "SCHEMA.md", SCHEMA_TEMPLATE, created, existing, root)
    _write_if_missing(root / "wiki" / "Index.md", INDEX_TEMPLATE, created, existing, root)
    _write_if_missing(root / "wiki" / "Log.md", LOG_TEMPLATE, created, existing, root)

    reports_path = root / "reports"
    if reports_path.is_dir():
        existing.append("reports/")
    elif reports_path.exists():
        raise NotADirectoryError(f"reports path exists but is not a directory: {reports_path}")
    else:
        reports_path.mkdir(parents=True)
        created.append("reports/")

    return created, existing


def doctor_command(root: Path) -> str:
    if root == Path("."):
        return "autowiki doctor"
    return f"autowiki doctor {_quote_path(root)}"


def _init_command(root: Path) -> str:
    return f"autowiki init {_quote_path(root)}"


def _mkdir_command(path: Path) -> str:
    return f"mkdir -p {_quote_path(path)}"


def _quote_path(path: Path) -> str:
    return shlex.quote(path.as_posix())


@dataclass(frozen=True)
class DoctorResult:
    ok: bool
    messages: list[str]


def run_doctor(root: Path) -> DoctorResult:
    messages: list[str] = []
    config_path = root / "config.yaml"
    rerun_doctor = doctor_command(root)
    rerun_init = _init_command(root)

    try:
        config = load_config(config_path)
    except FileNotFoundError as exc:
        return DoctorResult(
            False,
            [
                f"MISSING config.yaml: {exc}",
                f"Next: run `{rerun_init}` to create config.yaml, wiki/, reports/, and .env.example.",
            ],
        )
    except Exception as exc:
        return DoctorResult(
            False,
            [
                f"INVALID config.yaml: {exc}",
                "Next: fix config.yaml; provider.name must be one of fake, openai, anthropic, codex, claude-code, claude and search.provider must be fake or tavily.",
            ],
        )

    messages.append("OK config.yaml")
    env_values = {**load_env_file(root / ".env"), **os.environ}

    wiki_path = root / config.wiki_path
    reports_path = root / config.reports_path
    ok = True

    if wiki_path.is_dir():
        messages.append(f"OK wiki path: {config.wiki_path.as_posix()}")
    else:
        messages.append(f"MISSING wiki path: {config.wiki_path.as_posix()}")
        messages.append(
            f"Next: create it with `{_mkdir_command(wiki_path)}` or rerun `{rerun_init}`; then rerun `{rerun_doctor}`."
        )
        ok = False

    if reports_path.is_dir():
        messages.append(f"OK reports path: {config.reports_path.as_posix()}")
    else:
        messages.append(f"MISSING reports path: {config.reports_path.as_posix()}")
        messages.append(
            f"Next: create it with `{_mkdir_command(reports_path)}` or rerun `{rerun_init}`; then rerun `{rerun_doctor}`."
        )
        ok = False

    from autowiki.providers import validate_provider_setup

    provider_messages = validate_provider_setup(config, env_values)
    messages.extend(provider_messages)
    if any(message.startswith(("INVALID ", "MISSING ")) for message in provider_messages):
        ok = False

    if ok:
        messages.append(
            f"Doctor passed: {config.provider_name} / {config.provider_model}; "
            f"search={config.search_provider}"
        )
    else:
        messages.append(f"Doctor failed: fix the missing items above, then rerun `{rerun_doctor}`.")

    return DoctorResult(ok, messages)
