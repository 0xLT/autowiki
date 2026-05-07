from pathlib import Path

from typer.testing import CliRunner

from deepwiki.cli import app, require_langchain_imports

runner = CliRunner()


def test_help_lists_mvp_commands() -> None:
    result = runner.invoke(app, ["--help"])

    assert result.exit_code == 0
    assert "init" in result.stdout
    assert "doctor" in result.stdout
    assert "research" in result.stdout
    assert "sync" in result.stdout


def test_no_args_shows_help_successfully() -> None:
    result = runner.invoke(app)

    assert result.exit_code == 0
    assert "init" in result.stdout
    assert "doctor" in result.stdout
    assert "research" in result.stdout
    assert "sync" in result.stdout


def test_command_stubs_run() -> None:
    with runner.isolated_filesystem():
        init_result = runner.invoke(app, ["init"])
        Path(".env").write_text("OPENAI_API_KEY=test-key\nTAVILY_API_KEY=test-key\n", encoding="utf-8")
        Path("config.yaml").write_text(
            "provider:\n"
            "  name: fake\n"
            "  model: fake-model\n"
            "search:\n"
            "  provider: fake\n",
            encoding="utf-8",
        )
        doctor_result = runner.invoke(app, ["doctor"])
        research_result = runner.invoke(app, ["research", "LangGraph"])
        sync_result = runner.invoke(app, ["sync", "reports/langgraph.md"])
        research_sync_result = runner.invoke(app, ["research", "LangGraph", "--sync"])
        research_apply_result = runner.invoke(app, ["research", "LangGraph", "--sync", "--apply"])

    assert init_result.exit_code == 0
    assert "created: config.yaml" in init_result.stdout
    assert doctor_result.exit_code == 0
    assert "Doctor passed" in doctor_result.stdout
    assert research_result.exit_code == 0
    assert "report: reports/langgraph.md" in research_result.stdout
    assert "sources: 0" in research_result.stdout
    assert "findings: 0" in research_result.stdout
    assert sync_result.exit_code == 0
    assert "mode: dry-run" in sync_result.stdout
    assert "no files modified" in sync_result.stdout
    assert research_sync_result.exit_code == 0
    assert "mode: dry-run" in research_sync_result.stdout
    assert "no files modified" in research_sync_result.stdout
    assert research_apply_result.exit_code == 0
    assert "mode: apply" in research_apply_result.stdout
    assert "applied files: 1" in research_apply_result.stdout


def test_langchain_and_langgraph_imports_work() -> None:
    assert require_langchain_imports() == ("langchain", "langgraph")


def test_research_rejects_empty_topic() -> None:
    result = runner.invoke(app, ["research", "   "])

    assert result.exit_code != 0
    assert "topic must not be empty" in result.stderr
