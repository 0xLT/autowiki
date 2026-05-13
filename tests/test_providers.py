import subprocess
from pathlib import Path

import pytest

from autowiki.cli_models import ClaudeCodeCliChatModel, CliModelError, CodexCliChatModel
from autowiki.config import load_config
from autowiki.providers import (
    FakeSearchTool,
    ProviderConfigError,
    Source,
    create_chat_model,
    create_search_tool,
    normalize_search_results,
    provider_required_env,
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
            "  results:\n"
            "    - title: LangGraph docs\n"
            "      url: https://example.com/langgraph\n"
            "      content: Stateful graphs\n"
        )
    )

    model = create_chat_model(config, {})
    search = create_search_tool(config, {})

    assert model.invoke("hello").content == "Fake summary generated from configured fake search results."
    assert isinstance(search, FakeSearchTool)
    expected_results = [
        {"title": "LangGraph docs", "url": "https://example.com/langgraph", "content": "Stateful graphs"}
    ]
    assert search.invoke("LangGraph") == expected_results
    assert search.invoke({"query": "LangGraph"}) == expected_results
    assert search.invoke({"input": "LangGraph"}) == expected_results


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


def test_codex_provider_uses_codex_oauth_cli_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    codex_home = tmp_path / "codex-home"
    codex_home.mkdir()
    (codex_home / "auth.json").write_text(
        '{'
        '"auth_mode": "chatgpt",'
        '"OPENAI_API_KEY": "",'
        '"tokens": {"access_token": "redacted", "refresh_token": "redacted"}'
        '}',
        encoding="utf-8",
    )
    config = load_config(
        write_config(
            "provider:\n"
            "  name: codex\n"
            "  model: gpt-5.5\n"
            "search:\n"
            "  provider: fake\n"
        )
    )

    model = create_chat_model(config, {"CODEX_HOME": str(codex_home)})

    assert isinstance(model, CodexCliChatModel)
    assert model.model == "gpt-5.5"
    assert provider_required_env(config) == []


def test_codex_provider_reports_missing_oauth_credentials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    config = load_config(
        write_config(
            "provider:\n"
            "  name: codex\n"
            "  model: gpt-5.5\n"
            "search:\n"
            "  provider: fake\n"
        )
    )

    with pytest.raises(ProviderConfigError, match="missing Codex auth file"):
        create_chat_model(
            config,
            {"CODEX_HOME": str(tmp_path / "missing-codex-home")},
        )


def test_codex_provider_requires_chatgpt_oauth_auth_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    codex_home = tmp_path / "codex-home"
    codex_home.mkdir()
    (codex_home / "auth.json").write_text(
        '{"auth_mode": "api_key", "OPENAI_API_KEY": "manual-key"}',
        encoding="utf-8",
    )
    config = load_config(
        write_config(
            "provider:\n"
            "  name: codex\n"
            "  model: gpt-5.5\n"
            "search:\n"
            "  provider: fake\n"
        )
    )

    with pytest.raises(ProviderConfigError, match="not a Codex ChatGPT OAuth login"):
        create_chat_model(config, {"CODEX_HOME": str(codex_home)})


def test_codex_cli_model_invokes_codex_exec_with_last_message_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    commands: list[list[str]] = []
    run_kwargs: list[dict] = []

    def fake_run(command, **kwargs):
        commands.append(command)
        run_kwargs.append(kwargs)
        output_path = Path(command[command.index("--output-last-message") + 1])
        output_path.write_text("codex summary\n", encoding="utf-8")
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    model = CodexCliChatModel(
        "gpt-5.5",
        {"CODEX_HOME": str(tmp_path / "codex-home"), "CODEX_BIN": "codex-test"},
    )

    response = model.invoke("Summarize evidence")

    assert response.content == "codex summary"
    assert commands == [
        [
            "codex-test",
            "exec",
            "--skip-git-repo-check",
            "--ephemeral",
            "--ignore-rules",
            "--sandbox",
            "read-only",
            "--ask-for-approval",
            "never",
            "--color",
            "never",
            "--output-last-message",
            commands[0][commands[0].index("--output-last-message") + 1],
            "-m",
            "gpt-5.5",
            "-",
        ]
    ]
    assert "Summarize evidence" not in commands[0]
    assert run_kwargs[0]["input"] == "Summarize evidence"
    assert run_kwargs[0]["timeout"] == 120
    assert Path(run_kwargs[0]["cwd"]).name.startswith("autowiki-codex-")


def test_codex_cli_model_reports_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_run(command, **kwargs):
        raise subprocess.TimeoutExpired(command, kwargs["timeout"])

    monkeypatch.setattr(subprocess, "run", fake_run)
    model = CodexCliChatModel("gpt-5.5", {"CODEX_BIN": "codex-test", "AUTOWIKI_CLI_TIMEOUT": "3"})

    with pytest.raises(CliModelError, match="timed out after 3 seconds"):
        model.invoke("Summarize evidence")


def test_claude_code_provider_auth_status_uses_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)

    def fake_run(command, **kwargs):
        assert command == ["claude-test", "auth", "status", "--json"]
        assert kwargs["timeout"] == 120
        return subprocess.CompletedProcess(
            command,
            0,
            stdout=(
                '{"loggedIn": true, "authMethod": "claude.ai", '
                '"apiProvider": "firstParty", "subscriptionType": "max"}'
            ),
            stderr="",
        )

    monkeypatch.setattr(subprocess, "run", fake_run)
    config = load_config(
        write_config(
            "provider:\n"
            "  name: claude-code\n"
            "  model: sonnet\n"
            "search:\n"
            "  provider: fake\n"
        )
    )

    model = create_chat_model(config, {"CLAUDE_BIN": "claude-test"})

    assert isinstance(model, ClaudeCodeCliChatModel)
    assert model.model == "sonnet"
    assert provider_required_env(config) == []


def test_claude_code_provider_reports_missing_oauth_login(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)

    def fake_run(command, **kwargs):
        return subprocess.CompletedProcess(
            command,
            1,
            stdout='{"loggedIn": false, "authMethod": "none", "apiProvider": "firstParty"}',
            stderr="",
        )

    monkeypatch.setattr(subprocess, "run", fake_run)
    config = load_config(
        write_config(
            "provider:\n"
            "  name: claude-code\n"
            "  model: sonnet\n"
            "search:\n"
            "  provider: fake\n"
        )
    )

    with pytest.raises(ProviderConfigError, match="Claude Code is not logged in"):
        create_chat_model(config, {"CLAUDE_BIN": "claude-test"})


def test_claude_code_provider_rejects_api_key_auth(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)

    def fake_run(command, **kwargs):
        return subprocess.CompletedProcess(
            command,
            0,
            stdout=(
                '{"loggedIn": true, "authMethod": "api_key", '
                '"apiProvider": "firstParty", "apiKeySource": "ANTHROPIC_API_KEY"}'
            ),
            stderr="",
        )

    monkeypatch.setattr(subprocess, "run", fake_run)
    config = load_config(
        write_config(
            "provider:\n"
            "  name: claude-code\n"
            "  model: sonnet\n"
            "search:\n"
            "  provider: fake\n"
        )
    )

    with pytest.raises(ProviderConfigError, match="not a Claude subscription OAuth login"):
        create_chat_model(config, {"CLAUDE_BIN": "claude-test"})


def test_claude_code_cli_model_invokes_claude_print_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    commands: list[list[str]] = []
    run_kwargs: list[dict] = []

    def fake_run(command, **kwargs):
        commands.append(command)
        run_kwargs.append(kwargs)
        return subprocess.CompletedProcess(
            command,
            0,
            stdout='{"type": "result", "subtype": "success", "result": "claude summary"}',
            stderr="",
        )

    monkeypatch.setattr(subprocess, "run", fake_run)
    model = ClaudeCodeCliChatModel(
        "sonnet",
        {"CLAUDE_BIN": "claude-test"},
    )

    response = model.invoke("Summarize evidence")

    assert response.content == "claude summary"
    assert commands == [
        [
            "claude-test",
            "-p",
            "--output-format",
            "json",
            "--no-session-persistence",
            "--disable-slash-commands",
            "--no-chrome",
            "--tools",
            "",
            "--permission-mode",
            "dontAsk",
            "--model",
            "sonnet",
        ]
    ]
    assert "Summarize evidence" not in commands[0]
    assert run_kwargs[0]["input"] == "Summarize evidence"
    assert run_kwargs[0]["timeout"] == 120
    assert Path(run_kwargs[0]["cwd"]).name.startswith("autowiki-claude-")


def test_claude_code_cli_model_reports_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_run(command, **kwargs):
        raise subprocess.TimeoutExpired(command, kwargs["timeout"])

    monkeypatch.setattr(subprocess, "run", fake_run)
    model = ClaudeCodeCliChatModel("sonnet", {"CLAUDE_BIN": "claude-test", "AUTOWIKI_CLI_TIMEOUT": "4"})

    with pytest.raises(CliModelError, match="timed out after 4 seconds"):
        model.invoke("Summarize evidence")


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

    expected = "expected openai, anthropic, codex, claude-code, claude, or fake"
    with pytest.raises(ProviderConfigError, match=expected):
        create_chat_model(config, {})
