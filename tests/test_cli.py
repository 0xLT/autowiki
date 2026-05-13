import subprocess
import sys
from pathlib import Path
from shutil import copytree

from typer.testing import CliRunner

from autowiki.cli import app, require_langchain_imports
from autowiki.models import ReportMetadata, ResearchOutput
from autowiki.research import ResearchRunResult
from autowiki.sync import SyncPreview, SyncResult
from autowiki.wiki import WikiRoutePlan

runner = CliRunner()
FIXTURES = Path(__file__).parent / "fixtures"
EXAMPLES = Path(__file__).parents[1] / "examples"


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
    assert "research: landscape agent started" in research_result.stderr
    assert "research: synthesis agent finished" in research_result.stderr
    assert sync_result.exit_code == 0
    assert "mode: dry-run" in sync_result.stdout
    assert "no files modified" in sync_result.stdout
    assert research_sync_result.exit_code == 0
    assert "mode: dry-run" in research_sync_result.stdout
    assert "no files modified" in research_sync_result.stdout
    assert research_apply_result.exit_code == 0
    assert "mode: apply" in research_apply_result.stdout
    assert "applied files: 1" in research_apply_result.stdout


def test_documented_no_key_demo_research_sync_touches_langgraph_without_writes() -> None:
    demo = EXAMPLES / "no-key-demo"
    with runner.isolated_filesystem():
        Path("reports").mkdir()
        Path("config.yaml").write_text((demo / "config.yaml").read_text(encoding="utf-8"), encoding="utf-8")
        copytree(demo / "wiki", "wiki")
        before = Path("wiki/LangGraph.md").read_text(encoding="utf-8")
        log_before = Path("wiki/Log.md").read_text(encoding="utf-8")

        result = runner.invoke(app, ["research", "LangGraph", "--sync"])

        report = Path("reports/langgraph.md")
        report_text = report.read_text(encoding="utf-8")
        after = Path("wiki/LangGraph.md").read_text(encoding="utf-8")
        log_after = Path("wiki/Log.md").read_text(encoding="utf-8")

    assert result.exit_code == 0
    assert "report: reports/langgraph.md" in result.stdout
    assert "sources: 1" in result.stdout
    assert "findings: 1" in result.stdout
    assert "mode: dry-run" in result.stdout
    assert "touched pages: 1" in result.stdout
    assert "- LangGraph.md" in result.stdout
    assert "no files modified" in result.stdout
    assert "LangGraph docs" in report_text
    assert "## Claims" in report_text
    assert before == after
    assert log_before == log_after


def test_sync_without_report_syncs_all_configured_reports() -> None:
    with runner.isolated_filesystem():
        Path("config.yaml").write_text(
            "wiki:\n"
            "  path: wiki\n"
            "reports:\n"
            "  path: reports\n",
            encoding="utf-8",
        )
        copytree(FIXTURES / "wiki", "wiki")
        copytree(FIXTURES / "reports", "reports")
        first = Path("reports/langgraph.md")
        second = Path("reports/langgraph-copy.md")
        second.write_text(first.read_text(encoding="utf-8"), encoding="utf-8")

        result = runner.invoke(app, ["sync"])

    assert result.exit_code == 0
    assert "reports: 2" in result.stdout
    assert "report: reports/langgraph-copy.md" in result.stdout
    assert "report: reports/langgraph.md" in result.stdout
    assert result.stdout.count("mode: dry-run") == 2
    assert result.stdout.count("no files modified") == 2


def test_sync_explicit_report_uses_configured_wiki_path_by_default() -> None:
    with runner.isolated_filesystem():
        Path("config.yaml").write_text(
            "wiki:\n"
            "  path: custom-wiki\n"
            "reports:\n"
            "  path: reports\n",
            encoding="utf-8",
        )
        copytree(FIXTURES / "wiki", "custom-wiki")
        copytree(FIXTURES / "reports", "reports")

        result = runner.invoke(app, ["sync", "reports/langgraph.md"])

    assert result.exit_code == 0
    assert "mode: dry-run" in result.stdout
    assert "LangGraph.md" in result.stdout
    assert "no files modified" in result.stdout


def test_research_sync_forwards_new_pages_option(monkeypatch) -> None:
    captured: dict[str, bool] = {}

    def fake_run_research(*args, **kwargs) -> ResearchRunResult:
        return ResearchRunResult(
            report_path=Path("reports/langgraph.md"),
            output=ResearchOutput(metadata=ReportMetadata(topic="LangGraph")),
        )

    def fake_run_sync(report_path: Path, wiki_path: Path, *, apply: bool = False, allow_new_pages: bool = False) -> SyncResult:
        captured["apply"] = apply
        captured["allow_new_pages"] = allow_new_pages
        return SyncResult(
            report_path=report_path,
            wiki_path=wiki_path,
            apply=apply,
            preview=SyncPreview(route_plan=WikiRoutePlan()),
        )

    monkeypatch.setattr("autowiki.cli.run_research", fake_run_research)
    monkeypatch.setattr("autowiki.cli.run_sync", fake_run_sync)

    with runner.isolated_filesystem():
        Path("config.yaml").write_text("provider:\n  name: fake\nsearch:\n  provider: fake\n", encoding="utf-8")
        result = runner.invoke(app, ["research", "LangGraph", "--sync", "--apply", "--new-pages"])

    assert result.exit_code == 0
    assert captured == {"apply": True, "allow_new_pages": True}


def test_langchain_and_langgraph_imports_work() -> None:
    assert require_langchain_imports() == ("langchain", "langgraph")


def test_langgraph_allowed_objects_warning_is_suppressed() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-W",
            "default",
            "-c",
            "from autowiki.cli import require_langchain_imports; print(require_langchain_imports())",
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0
    assert "('langchain', 'langgraph')" in result.stdout
    assert "allowed_objects" not in result.stderr


def test_research_rejects_empty_topic() -> None:
    result = runner.invoke(app, ["research", "   "])

    assert result.exit_code != 0
    assert "topic must not be empty" in result.stderr
