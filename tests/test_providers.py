from pathlib import Path

import pytest

from deepwiki.config import load_config
from deepwiki.providers import (
    FakeSearchTool,
    ProviderConfigError,
    Source,
    create_chat_model,
    create_search_tool,
    normalize_search_results,
)


def write_config(text: str) -> Path:
    path = Path("config.yaml")
    path.write_text(text, encoding="utf-8")
    return path


def test_fake_providers_instantiate_without_api_keys(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    config = load_config(
        write_config(
            "provider:\n"
            "  name: fake\n"
            "  model: fake-model\n"
            "search:\n"
            "  provider: fake\n"
            "  max_results: 2\n"
        )
    )

    model = create_chat_model(config, {})
    search = create_search_tool(config, {})

    assert model.invoke("hello").content == "fake response"
    assert isinstance(search, FakeSearchTool)
    assert search.invoke("LangGraph") == []
    assert search.invoke({"query": "LangGraph"}) == []
    assert search.invoke({"input": "LangGraph"}) == []


def test_real_provider_factories_validate_required_keys(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    openai_config = load_config(
        write_config(
            "provider:\n"
            "  name: openai\n"
            "  model: gpt-4o-mini\n"
            "search:\n"
            "  provider: tavily\n"
            "  max_results: 2\n"
        )
    )

    with pytest.raises(ProviderConfigError, match="OPENAI_API_KEY"):
        create_chat_model(openai_config, {})
    with pytest.raises(ProviderConfigError, match="TAVILY_API_KEY"):
        create_search_tool(openai_config, {})

    model = create_chat_model(openai_config, {"OPENAI_API_KEY": "test-key"})
    search = create_search_tool(openai_config, {"TAVILY_API_KEY": "test-key"})

    assert model.__class__.__name__ == "ChatOpenAI"
    assert search.__class__.__name__ == "TavilySearch"

    anthropic_config = load_config(
        write_config(
            "provider:\n"
            "  name: anthropic\n"
            "  model: claude-3-5-haiku-latest\n"
            "search:\n"
            "  provider: fake\n"
        )
    )
    with pytest.raises(ProviderConfigError, match="ANTHROPIC_API_KEY"):
        create_chat_model(anthropic_config, {})
    anthropic_model = create_chat_model(anthropic_config, {"ANTHROPIC_API_KEY": "test-key"})
    assert anthropic_model.__class__.__name__ == "ChatAnthropic"


def test_real_provider_factories_default_to_process_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("TAVILY_API_KEY", "test-key")
    config = load_config(
        write_config(
            "provider:\n"
            "  name: openai\n"
            "  model: gpt-4o-mini\n"
            "search:\n"
            "  provider: tavily\n"
            "  max_results: 2\n"
        )
    )

    model = create_chat_model(config)
    search = create_search_tool(config)

    assert model.__class__.__name__ == "ChatOpenAI"
    assert search.__class__.__name__ == "TavilySearch"


def test_normalize_search_results_handles_tavily_shape() -> None:
    sources = normalize_search_results(
        {
            "results": [
                {"title": "LangGraph", "url": "https://example.com/lg", "content": "Graph agents"},
                {"title": "Missing URL", "content": "ignored"},
            ]
        }
    )

    assert sources == [
        Source(
            title="LangGraph",
            url="https://example.com/lg",
            content="Graph agents",
            raw={"title": "LangGraph", "url": "https://example.com/lg", "content": "Graph agents"},
        )
    ]


def test_unsupported_provider_errors_are_actionable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    config = load_config(
        write_config(
            "provider:\n"
            "  name: local-llm\n"
            "search:\n"
            "  provider: fake\n"
        )
    )

    with pytest.raises(ProviderConfigError, match="expected openai, anthropic, or fake"):
        create_chat_model(config, {})
