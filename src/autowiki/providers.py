from __future__ import annotations

import os
from typing import Any, Mapping, Sequence

from autowiki.cli_models import ClaudeCodeCliChatModel, CodexCliChatModel
from autowiki.config import AutowikiConfig
from autowiki.models import Source
from autowiki.oauth import OAuthCredentialError, resolve_cli_oauth_credentials


MODEL_ENV_BY_PROVIDER = {
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
}
SEARCH_ENV_BY_PROVIDER = {
    "tavily": "TAVILY_API_KEY",
}
SUPPORTED_MODEL_PROVIDERS = "openai, anthropic, codex, claude-code, claude, or fake"
MODEL_PROVIDER_HINTS = {
    "fake": "No setup needed; use with search.provider=fake for the no-key demo.",
    "openai": "Set OPENAI_API_KEY in .env or the environment.",
    "anthropic": "Set ANTHROPIC_API_KEY in .env or the environment.",
    "codex": "Install Codex CLI, run `codex login`, and set CODEX_HOME or CODEX_BIN only if using non-default paths.",
    "claude": "Install Claude Code, run `claude auth login` or `claude setup-token`, and set CLAUDE_BIN only if needed.",
    "claude-code": "Install Claude Code, run `claude auth login` or `claude setup-token`, and set CLAUDE_BIN only if needed.",
}
SEARCH_PROVIDER_HINTS = {
    "fake": "No setup needed; use with provider.name=fake for the no-key demo.",
    "tavily": "Set TAVILY_API_KEY in .env or the environment, or use search.provider=fake for the no-key demo.",
}


class ProviderConfigError(RuntimeError):
    """Raised when a configured model or search provider cannot be created."""


class FakeSearchTool:
    """Small test search tool with the same invoke shape as LangChain tools."""

    def __init__(self, results: Sequence[Source] | None = None) -> None:
        self.results = list(results or [])

    def invoke(self, input: str | Mapping[str, Any]) -> list[dict[str, Any]]:
        if isinstance(input, Mapping):
            query = str(input.get("query") or input.get("input") or "")
        else:
            query = input
        if not query.strip():
            raise ValueError("query must not be empty")
        return [
            {"title": source.title, "url": source.url, "content": source.content}
            for source in self.results
        ]


def _env(env: Mapping[str, str] | None) -> Mapping[str, str]:
    return os.environ if env is None else env


def _missing_env(name: str, env: Mapping[str, str]) -> bool:
    return not env.get(name)


def create_chat_model(config: AutowikiConfig, env: Mapping[str, str] | None = None) -> Any:
    """Instantiate the configured LangChain chat model.

    Supports real OpenAI/Anthropic providers, CLI OAuth credentials, and a fake
    provider for tests and offline graph development.
    """

    values = _env(env)
    provider = config.provider_name.lower()

    if provider == "fake":
        from langchain_core.language_models.fake_chat_models import FakeListChatModel

        return FakeListChatModel(
            responses=[
                "Fake summary generated from configured fake search results.",
                '{"entities": [], "claims": []}',
            ]
        )

    if provider == "openai":
        env_name = MODEL_ENV_BY_PROVIDER[provider]
        if _missing_env(env_name, values):
            raise ProviderConfigError(f"missing {env_name} for provider.name=openai")
        return _create_openai_chat_model(config.provider_model, values[env_name])

    if provider == "codex":
        try:
            resolve_cli_oauth_credentials("codex", values)
        except OAuthCredentialError as exc:
            raise ProviderConfigError(str(exc)) from exc
        return CodexCliChatModel(config.provider_model, values)

    if provider in {"claude-code", "claude"}:
        try:
            resolve_cli_oauth_credentials("claude-code", values)
        except OAuthCredentialError as exc:
            raise ProviderConfigError(str(exc)) from exc
        return ClaudeCodeCliChatModel(config.provider_model, values)

    if provider == "anthropic":
        env_name = MODEL_ENV_BY_PROVIDER[provider]
        if _missing_env(env_name, values):
            raise ProviderConfigError(f"missing {env_name} for provider.name=anthropic")
        try:
            from langchain_anthropic import ChatAnthropic
        except ImportError as exc:  # pragma: no cover - dependency is installed in normal envs
            raise ProviderConfigError("install langchain-anthropic to use provider.name=anthropic") from exc
        return ChatAnthropic(model=config.provider_model, api_key=values[env_name])

    raise ProviderConfigError(
        f"unsupported provider.name={config.provider_name!r}; expected {SUPPORTED_MODEL_PROVIDERS}"
    )


def _create_openai_chat_model(model: str, api_key: str) -> Any:
    try:
        from langchain_openai import ChatOpenAI
    except ImportError as exc:  # pragma: no cover - dependency is installed in normal envs
        raise ProviderConfigError(
            "install langchain-openai to use OpenAI-compatible model providers"
        ) from exc
    return ChatOpenAI(model=model, api_key=api_key)


def create_search_tool(config: AutowikiConfig, env: Mapping[str, str] | None = None) -> Any:
    """Instantiate the configured search tool.

    Tavily is the real MVP search path. The fake provider lets tests exercise
    research code without network access or API keys.
    """

    values = _env(env)
    search_provider = config.search_provider.lower()

    if search_provider == "fake":
        return FakeSearchTool(config.search_results)

    if search_provider == "tavily":
        env_name = SEARCH_ENV_BY_PROVIDER[search_provider]
        if _missing_env(env_name, values):
            raise ProviderConfigError(f"missing {env_name} for search.provider=tavily")
        try:
            from langchain_tavily import TavilySearch
        except ImportError as exc:  # pragma: no cover - dependency is installed in normal envs
            raise ProviderConfigError("install langchain-tavily to use search.provider=tavily") from exc
        return TavilySearch(max_results=config.search_max_results, tavily_api_key=values[env_name])

    raise ProviderConfigError(
        f"unsupported search.provider={config.search_provider!r}; expected tavily or fake"
    )


def normalize_search_results(results: Any) -> list[Source]:
    """Normalize Tavily/LangChain search output into internal Source objects."""

    if isinstance(results, Mapping):
        raw_items = results.get("results", [])
    else:
        raw_items = results

    if not isinstance(raw_items, list):
        raise ProviderConfigError("search results must be a list or contain a results list")

    sources: list[Source] = []
    for item in raw_items:
        if not isinstance(item, Mapping):
            continue
        url = str(item.get("url") or "").strip()
        if not url:
            continue
        title = str(item.get("title") or url).strip()
        content = str(item.get("content") or item.get("snippet") or item.get("raw_content") or "").strip()
        sources.append(Source(title=title, url=url, content=content, raw=dict(item)))
    return sources


def validate_provider_setup(config: AutowikiConfig, env: Mapping[str, str]) -> list[str]:
    """Return actionable provider/search validation messages without network calls."""

    messages: list[str] = []
    for env_name in provider_required_env(config):
        if env.get(env_name):
            messages.append(f"OK provider env: {env_name}")
        else:
            messages.append(f"MISSING {env_name}: set it in .env or the environment")
            messages.append(f"Next: copy `.env.example` to `.env` and set {env_name}; {_model_provider_hint(config.provider_name)}")
    for env_name in search_required_env(config):
        if env.get(env_name):
            messages.append(f"OK search env: {env_name}")
        else:
            messages.append(f"MISSING {env_name}: set it in .env or the environment")
            messages.append(f"Next: copy `.env.example` to `.env` and set {env_name}; {_search_provider_hint(config.search_provider)}")

    for factory, label in ((create_chat_model, "model provider"), (create_search_tool, "search provider")):
        try:
            factory(config, env)
        except ProviderConfigError as exc:
            messages.append(f"INVALID {label}: {exc}")
            if label == "model provider":
                messages.append(f"Next: {_model_provider_hint(config.provider_name)}")
            else:
                messages.append(f"Next: {_search_provider_hint(config.search_provider)}")
        else:
            messages.append(f"OK {label}")
    return messages


def _model_provider_hint(provider_name: str) -> str:
    provider = provider_name.lower()
    return MODEL_PROVIDER_HINTS.get(
        provider,
        f"set provider.name to one of {SUPPORTED_MODEL_PROVIDERS}.",
    )


def _search_provider_hint(search_provider: str) -> str:
    provider = search_provider.lower()
    return SEARCH_PROVIDER_HINTS.get(provider, "set search.provider to tavily or fake.")


def provider_required_env(config: AutowikiConfig) -> list[str]:
    """Return selected built-in plus user-configured model provider env vars."""

    selected = MODEL_ENV_BY_PROVIDER.get(config.provider_name.lower())
    known = set(MODEL_ENV_BY_PROVIDER.values())
    extras = [name for name in config.required_env if name == selected or name not in known]
    return _dedupe([selected, *extras])


def search_required_env(config: AutowikiConfig) -> list[str]:
    """Return selected built-in plus user-configured search provider env vars."""

    selected = SEARCH_ENV_BY_PROVIDER.get(config.search_provider.lower())
    known = set(SEARCH_ENV_BY_PROVIDER.values())
    extras = [name for name in config.search_required_env if name == selected or name not in known]
    return _dedupe([selected, *extras])


def _dedupe(values: Sequence[str | None]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        if value and value not in seen:
            seen.add(value)
            result.append(value)
    return result
