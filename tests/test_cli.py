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
    init_result = runner.invoke(app, ["init"])
    doctor_result = runner.invoke(app, ["doctor"])
    research_result = runner.invoke(app, ["research", "LangGraph"])
    sync_result = runner.invoke(app, ["sync", "reports/example.md"])

    assert init_result.exit_code == 0
    assert init_result.stdout == "init stub: .\n"
    assert doctor_result.exit_code == 0
    assert doctor_result.stdout == "doctor stub\n"
    assert research_result.exit_code == 0
    assert research_result.stdout == "research stub: LangGraph (research-only)\n"
    assert sync_result.exit_code == 0
    assert sync_result.stdout == "sync stub: reports/example.md (dry-run)\n"


def test_langchain_and_langgraph_imports_work() -> None:
    assert require_langchain_imports() == ("langchain", "langgraph")
