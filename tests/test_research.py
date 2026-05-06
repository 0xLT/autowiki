from pathlib import Path

from langchain_core.language_models.fake_chat_models import FakeListChatModel

from deepwiki.config import load_config
from deepwiki.models import Source
from deepwiki.providers import FakeSearchTool
from deepwiki.research import compile_research_graph, render_report, run_research


def write_fake_config() -> Path:
    path = Path("config.yaml")
    path.write_text(
        "wiki:\n"
        "  path: wiki\n"
        "reports:\n"
        "  path: reports\n"
        "provider:\n"
        "  name: fake\n"
        "  model: fake-model\n"
        "search:\n"
        "  provider: fake\n",
        encoding="utf-8",
    )
    return path


def test_research_graph_compiles_and_runs_with_fake_providers() -> None:
    model = FakeListChatModel(responses=["Synthesized summary."])
    search = FakeSearchTool(
        [Source(title="LangGraph docs", url="https://example.com/langgraph", content="Stateful graphs")]
    )

    result = compile_research_graph(model, search).invoke({"topic": "LangGraph"})

    assert result["summary"] == "Synthesized summary."
    assert len(result["sources"]) == 3
    assert result["sources"][0].title == "LangGraph docs"
    assert result["findings"][0].summary == "LangGraph docs: Stateful graphs"
    assert result["entities"][0].name == "LangGraph"
    assert result["claims"][0].subject == "LangGraph"
    assert result.get("errors", []) == []


def test_research_run_writes_structured_report_with_fake_providers(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    config = load_config(write_fake_config())

    result = run_research("LangGraph", config, tmp_path, {})

    assert result.report_path == tmp_path / "reports" / "langgraph.md"
    report = result.report_path.read_text(encoding="utf-8")
    assert "# Research: LangGraph" in report
    assert "## Summary" in report
    assert "fake response" in report
    assert "## Findings" in report
    assert "## Entities" in report
    assert "## Claims" in report
    assert "## Contradictions" in report
    assert "## Sources" in report


def test_report_file_names_do_not_collide(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    config = load_config(write_fake_config())

    first = run_research("LangGraph", config, tmp_path, {})
    second = run_research("LangGraph", config, tmp_path, {})

    assert first.report_path.name == "langgraph.md"
    assert second.report_path.name == "langgraph-2.md"


def test_graph_node_failures_are_recorded_cleanly() -> None:
    class BrokenSearch:
        def invoke(self, input):
            raise RuntimeError("boom")

    model = FakeListChatModel(responses=["summary still works"])

    result = compile_research_graph(model, BrokenSearch()).invoke({"topic": "LangGraph"})

    assert result["summary"] == "summary still works"
    assert any("landscape failed: boom" in error for error in result["errors"])
    assert any("pinpoint failed: boom" in error for error in result["errors"])
    assert any("recency failed: boom" in error for error in result["errors"])


def test_render_report_includes_errors() -> None:
    config = load_config(write_fake_config())
    output = run_research("LangGraph", config, Path("."), {}).output
    output.errors.append("example warning")

    report = render_report(output)

    assert "## Errors" in report
    assert "- example warning" in report
