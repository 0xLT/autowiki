from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from deepwiki.config import DeepwikiConfig


class ProviderConfigError(RuntimeError):
    """Raised when a configured model or search provider cannot be created."""


@dataclass(frozen=True)
class Source:
    """Normalized source returned by the search provider."""

    title: str
    url: str
    content: str
    raw: Mapping[str, Any] = field(default_factory=dict)


class FakeSearchTool:
    """Small test search tool with the same invoke shape as LangChain tools."""

    def __init__(self, results: Sequence[Source] | None = None) -> None:
        self.results = list(results or [])

    def invoke(self, query: str) -> list[dict[str, Any]]:
        if not query.strip():
            raise ValueError("query must not be empty")
        return [
            {"title": source.title, "url": source.url, "content": source.content}
            for source in self.results
        ]


def _env(env: Mapping[str, str] | None) -> Mapping[str, str]:
    return env or {}


def _missing_env(name: str, env: Mapping[str, str]) -> bool:
    return not env.get(name)


def create_chat_model(config: DeepwikiConfig, env: Mapping[str, str] | None = None) -> Any:
    """Instantiate the configured LangChain chat model.

    Supports real OpenAI/Anthropic providers plus a fake provider for tests and
    offline graph development.
    """

    values = _env(env)
    provider = config.provider_name.lower()

    if provider == "fake":
        from langchain_core.language_models.fake_chat_models import FakeListChatModel

        return FakeListChatModel(responses=["fake response"])

    if provider == "openai":
        if _missing_env("OPENAI_API_KEY", values):
            raise ProviderConfigError("missing OPENAI_API_KEY for provider.name=openai")
        try:
            from langchain_openai import ChatOpenAI
        except ImportError as exc:  # pragma: no cover - dependency is installed in normal envs
            raise ProviderConfigError("install langchain-openai to use provider.name=openai") from exc
        return ChatOpenAI(model=config.provider_model, api_key=values["OPENAI_API_KEY"])

    if provider == "anthropic":
        if _missing_env("ANTHROPIC_API_KEY", values):
            raise ProviderConfigError("missing ANTHROPIC_API_KEY for provider.name=anthropic")
        try:
            from langchain_anthropic import ChatAnthropic
        except ImportError as exc:  # pragma: no cover - dependency is installed in normal envs
            raise ProviderConfigError("install langchain-anthropic to use provider.name=anthropic") from exc
        return ChatAnthropic(model=config.provider_model, api_key=values["ANTHROPIC_API_KEY"])

    raise ProviderConfigError(
        f"unsupported provider.name={config.provider_name!r}; expected openai, anthropic, or fake"
    )


def create_search_tool(config: DeepwikiConfig, env: Mapping[str, str] | None = None) -> Any:
    """Instantiate the configured search tool.

    Tavily is the real MVP search path. The fake provider lets tests exercise
    research code without network access or API keys.
    """

    values = _env(env)
    search_provider = config.search_provider.lower()

    if search_provider == "fake":
        return FakeSearchTool()

    if search_provider == "tavily":
        if _missing_env("TAVILY_API_KEY", values):
            raise ProviderConfigError("missing TAVILY_API_KEY for search.provider=tavily")
        try:
            from langchain_tavily import TavilySearch
            from langchain_tavily._utilities import TavilySearchAPIWrapper
        except ImportError as exc:  # pragma: no cover - dependency is installed in normal envs
            raise ProviderConfigError("install langchain-tavily to use search.provider=tavily") from exc
        api_wrapper = TavilySearchAPIWrapper(tavily_api_key=values["TAVILY_API_KEY"])
        return TavilySearch(max_results=config.search_max_results, api_wrapper=api_wrapper)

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


def validate_provider_setup(config: DeepwikiConfig, env: Mapping[str, str]) -> list[str]:
    """Return actionable provider/search validation messages without network calls."""

    messages: list[str] = []
    for factory, label in ((create_chat_model, "model provider"), (create_search_tool, "search provider")):
        try:
            factory(config, env)
        except ProviderConfigError as exc:
            messages.append(f"INVALID {label}: {exc}")
        else:
            messages.append(f"OK {label}")
    return messages
