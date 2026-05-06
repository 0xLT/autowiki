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


def test_command_stubs_run() -> None:
    assert runner.invoke(app, ["init"]).exit_code == 0
    assert runner.invoke(app, ["doctor"]).exit_code == 0
    assert runner.invoke(app, ["research", "LangGraph"]).exit_code == 0
    assert runner.invoke(app, ["sync", "reports/example.md"]).exit_code == 0


def test_langchain_and_langgraph_imports_work() -> None:
    assert require_langchain_imports() == ("langchain", "langgraph")
