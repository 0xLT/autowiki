import subprocess
from pathlib import Path

from typer.testing import CliRunner

from autowiki.cli import app
from autowiki.config import load_config, load_env_file

runner = CliRunner()


def test_init_creates_workspace_files_without_overwriting() -> None:
    with runner.isolated_filesystem():
        existing_config = Path("workspace/config.yaml")
        existing_config.parent.mkdir()
        existing_config.write_text("custom: true\n", encoding="utf-8")

        result = runner.invoke(app, ["init", "workspace"])

        assert result.exit_code == 0
        assert existing_config.read_text(encoding="utf-8") == "custom: true\n"
        assert Path("workspace/.env.example").is_file()
        assert Path("workspace/wiki/SCHEMA.md").is_file()
        assert Path("workspace/wiki/Index.md").is_file()
        assert Path("workspace/wiki/Log.md").is_file()
        assert Path("workspace/reports").is_dir()
        assert "exists: config.yaml" in result.stdout
        assert "created: wiki/SCHEMA.md" in result.stdout


def test_init_fails_when_reports_path_is_file() -> None:
    with runner.isolated_filesystem():
        reports_path = Path("workspace/reports")
        reports_path.parent.mkdir()
        reports_path.write_text("not a directory\n", encoding="utf-8")

        result = runner.invoke(app, ["init", "workspace"])

        assert result.exit_code == 1
        assert "reports path exists but is not a directory" in result.stderr
        assert reports_path.is_file()


def test_load_config_and_env_file() -> None:
    with runner.isolated_filesystem():
        Path("config.yaml").write_text(
            "wiki:\n"
            "  path: knowledge\n"
            "reports:\n"
            "  path: output/reports\n"
            "provider:\n"
            "  name: anthropic\n"
            "  model: claude-sonnet-4-5\n"
            "  required_env:\n"
            "    - ANTHROPIC_API_KEY\n"
            "search:\n"
            "  provider: tavily\n"
            "  max_results: 3\n"
            "  required_env:\n"
            "    - TAVILY_API_KEY\n",
            encoding="utf-8",
        )
        Path(".env").write_text(
            "ANTHROPIC_API_KEY=test-key\n# ignored\nEMPTY=\nQUOTED=\"hello world\"\n",
            encoding="utf-8",
        )

        config = load_config(Path("config.yaml"))
        env = load_env_file(Path(".env"))

        assert config.wiki_path == Path("knowledge")
        assert config.reports_path == Path("output/reports")
        assert config.provider_name == "anthropic"
        assert config.provider_model == "claude-sonnet-4-5"
        assert config.required_env == ["ANTHROPIC_API_KEY"]
        assert config.search_provider == "tavily"
        assert config.search_max_results == 3
        assert config.search_required_env == ["TAVILY_API_KEY"]
        assert env == {
            "ANTHROPIC_API_KEY": "test-key",
            "EMPTY": "",
            "QUOTED": "hello world",
        }


def test_doctor_reports_missing_and_ready_provider_setup() -> None:
    with runner.isolated_filesystem():
        init_result = runner.invoke(app, ["init"])
        assert init_result.exit_code == 0

        missing_result = runner.invoke(app, ["doctor"])
        assert missing_result.exit_code == 1
        assert "OK config.yaml" in missing_result.stdout
        assert "OK wiki path: wiki" in missing_result.stdout
        assert "OK reports path: reports" in missing_result.stdout
        assert "MISSING OPENAI_API_KEY" in missing_result.stdout
        assert "MISSING TAVILY_API_KEY" in missing_result.stdout

        Path(".env").write_text("OPENAI_API_KEY=test-key\nTAVILY_API_KEY=test-key\n", encoding="utf-8")
        ready_result = runner.invoke(app, ["doctor"])
        assert ready_result.exit_code == 0
        assert "OK provider env: OPENAI_API_KEY" in ready_result.stdout
        assert "OK search env: TAVILY_API_KEY" in ready_result.stdout
        assert "OK model provider" in ready_result.stdout
        assert "OK search provider" in ready_result.stdout
        assert "Doctor passed" in ready_result.stdout


def test_doctor_accepts_initialized_workspace_switched_to_fake_providers() -> None:
    with runner.isolated_filesystem():
        init_result = runner.invoke(app, ["init"])
        assert init_result.exit_code == 0

        config_path = Path("config.yaml")
        config_path.write_text(
            "wiki:\n"
            "  path: wiki\n"
            "reports:\n"
            "  path: reports\n"
            "provider:\n"
            "  name: fake\n"
            "  model: gpt-4o-mini\n"
            "  required_env:\n"
            "    - OPENAI_API_KEY\n"
            "search:\n"
            "  provider: fake\n"
            "  max_results: 5\n"
            "  required_env:\n"
            "    - TAVILY_API_KEY\n",
            encoding="utf-8",
        )

        result = runner.invoke(app, ["doctor"])

        assert result.exit_code == 0
        assert "MISSING OPENAI_API_KEY" not in result.stdout
        assert "MISSING TAVILY_API_KEY" not in result.stdout
        assert "OK model provider" in result.stdout
        assert "OK search provider" in result.stdout
        assert "Doctor passed: fake / gpt-4o-mini; search=fake" in result.stdout


def test_doctor_accepts_codex_oauth_provider_without_manual_openai_key() -> None:
    with runner.isolated_filesystem():
        init_result = runner.invoke(app, ["init"])
        assert init_result.exit_code == 0
        codex_home = Path("codex-home")
        codex_home.mkdir()
        (codex_home / "auth.json").write_text(
            '{'
            '"auth_mode": "chatgpt",'
            '"OPENAI_API_KEY": "",'
            '"tokens": {"access_token": "redacted", "refresh_token": "redacted"}'
            '}',
            encoding="utf-8",
        )
        Path("config.yaml").write_text(
            "wiki:\n"
            "  path: wiki\n"
            "reports:\n"
            "  path: reports\n"
            "provider:\n"
            "  name: codex\n"
            "  model: gpt-5.5\n"
            "search:\n"
            "  provider: fake\n"
            "  max_results: 5\n",
            encoding="utf-8",
        )

        result = runner.invoke(app, ["doctor"], env={"CODEX_HOME": str(codex_home)})

        assert result.exit_code == 0
        assert "MISSING OPENAI_API_KEY" not in result.stdout
        assert "OK model provider" in result.stdout
        assert "OK search provider" in result.stdout
        assert "Doctor passed: codex / gpt-5.5; search=fake" in result.stdout


def test_doctor_accepts_claude_code_oauth_provider_without_anthropic_key(
    monkeypatch,
) -> None:
    with runner.isolated_filesystem():
        init_result = runner.invoke(app, ["init"])
        assert init_result.exit_code == 0
        Path("config.yaml").write_text(
            "wiki:\n"
            "  path: wiki\n"
            "reports:\n"
            "  path: reports\n"
            "provider:\n"
            "  name: claude-code\n"
            "  model: sonnet\n"
            "search:\n"
            "  provider: fake\n"
            "  max_results: 5\n",
            encoding="utf-8",
        )

        def fake_run(command, **kwargs):
            assert command == ["claude-test", "auth", "status", "--json"]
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

        result = runner.invoke(app, ["doctor"], env={"CLAUDE_BIN": "claude-test"})

        assert result.exit_code == 0
        assert "MISSING ANTHROPIC_API_KEY" not in result.stdout
        assert "OK model provider" in result.stdout
        assert "OK search provider" in result.stdout
        assert "Doctor passed: claude-code / sonnet; search=fake" in result.stdout


def test_init_prints_first_run_next_steps() -> None:
    with runner.isolated_filesystem():
        result = runner.invoke(app, ["init"])

    assert result.exit_code == 0
    assert "Next: run `autowiki doctor`" in result.stdout
    assert "Demo path: set provider.name=fake and search.provider=fake" in result.stdout
    assert "Real-provider path: copy `.env.example` to `.env`" in result.stdout
    assert "then rerun `autowiki doctor`" in result.stdout


def test_init_prints_targeted_doctor_command_for_non_current_workspace() -> None:
    with runner.isolated_filesystem():
        result = runner.invoke(app, ["init", "child workspace"])

    assert result.exit_code == 0
    assert "Next: run `autowiki doctor 'child workspace'`" in result.stdout
    assert "then rerun `autowiki doctor 'child workspace'`" in result.stdout


def test_doctor_missing_config_message_quotes_spaced_init_target() -> None:
    with runner.isolated_filesystem():
        result = runner.invoke(app, ["doctor", "child workspace"])

    assert result.exit_code == 1
    assert "MISSING config.yaml" in result.stdout
    assert "Next: run `autowiki init 'child workspace'`" in result.stdout


def test_doctor_spaced_target_hints_are_copyable() -> None:
    with runner.isolated_filesystem():
        workspace = Path("child workspace")
        workspace.mkdir()
        (workspace / "config.yaml").write_text(
            "wiki:\n"
            "  path: wiki folder\n"
            "reports:\n"
            "  path: report folder\n"
            "provider:\n"
            "  name: fake\n"
            "search:\n"
            "  provider: fake\n",
            encoding="utf-8",
        )

        result = runner.invoke(app, ["doctor", "child workspace"])

    assert result.exit_code == 1
    assert "Next: create it with `mkdir -p 'child workspace/wiki folder'`" in result.stdout
    assert "Next: create it with `mkdir -p 'child workspace/report folder'`" in result.stdout
    assert "rerun `autowiki init 'child workspace'`" in result.stdout
    assert "then rerun `autowiki doctor 'child workspace'`" in result.stdout
    assert "Doctor failed: fix the missing items above, then rerun `autowiki doctor 'child workspace'`." in result.stdout


def test_doctor_provider_failure_final_hint_preserves_spaced_target() -> None:
    with runner.isolated_filesystem():
        init_result = runner.invoke(app, ["init", "child workspace"])
        assert init_result.exit_code == 0

        result = runner.invoke(app, ["doctor", "child workspace"])

    assert result.exit_code == 1
    assert "MISSING OPENAI_API_KEY" in result.stdout
    assert "Doctor failed: fix the missing items above, then rerun `autowiki doctor 'child workspace'`." in result.stdout


def test_doctor_missing_config_message_points_to_init() -> None:
    with runner.isolated_filesystem():
        result = runner.invoke(app, ["doctor"])

    assert result.exit_code == 1
    assert "MISSING config.yaml" in result.stdout
    assert "Next: run `autowiki init .`" in result.stdout


def test_doctor_missing_paths_message_points_to_mkdir_or_init() -> None:
    with runner.isolated_filesystem():
        Path("config.yaml").write_text(
            "wiki:\n"
            "  path: wiki\n"
            "reports:\n"
            "  path: reports\n"
            "provider:\n"
            "  name: fake\n"
            "search:\n"
            "  provider: fake\n",
            encoding="utf-8",
        )

        result = runner.invoke(app, ["doctor"])

    assert result.exit_code == 1
    assert "MISSING wiki path: wiki" in result.stdout
    assert "Next: create it with `mkdir -p wiki`" in result.stdout
    assert "MISSING reports path: reports" in result.stdout
    assert "Next: create it with `mkdir -p reports`" in result.stdout


def test_doctor_missing_keys_message_has_demo_and_real_provider_next_steps() -> None:
    with runner.isolated_filesystem():
        init_result = runner.invoke(app, ["init"])
        assert init_result.exit_code == 0

        result = runner.invoke(app, ["doctor"])

    assert result.exit_code == 1
    assert "MISSING OPENAI_API_KEY" in result.stdout
    assert "Next: copy `.env.example` to `.env` and set OPENAI_API_KEY" in result.stdout
    assert "Set OPENAI_API_KEY" in result.stdout
    assert "MISSING TAVILY_API_KEY" in result.stdout
    assert "Next: copy `.env.example` to `.env` and set TAVILY_API_KEY" in result.stdout
    assert "use search.provider=fake for the no-key demo" in result.stdout


def test_doctor_provider_cli_oauth_message_has_next_step() -> None:
    with runner.isolated_filesystem():
        init_result = runner.invoke(app, ["init"])
        assert init_result.exit_code == 0
        Path("config.yaml").write_text(
            "wiki:\n"
            "  path: wiki\n"
            "reports:\n"
            "  path: reports\n"
            "provider:\n"
            "  name: codex\n"
            "  model: gpt-5.5\n"
            "search:\n"
            "  provider: fake\n",
            encoding="utf-8",
        )

        result = runner.invoke(app, ["doctor"], env={"CODEX_HOME": "missing-codex"})

    assert result.exit_code == 1
    assert "INVALID model provider: missing Codex auth file" in result.stdout
    assert "Next: Install Codex CLI, run `codex login`" in result.stdout
