from pathlib import Path
from shutil import copytree

import pytest

from deepwiki.research import parse_report_file, render_report
from deepwiki.sync import SyncError, compile_sync_graph, render_sync_result, run_sync
from deepwiki.wiki import parse_page


FIXTURES = Path(__file__).parent / "fixtures"


def copy_fixture_workspace(tmp_path: Path) -> tuple[Path, Path]:
    wiki = tmp_path / "wiki"
    reports = tmp_path / "reports"
    copytree(FIXTURES / "wiki", wiki)
    copytree(FIXTURES / "reports", reports)
    return wiki, reports / "langgraph.md"


def test_sync_graph_compiles() -> None:
    graph = compile_sync_graph()

    assert graph is not None


def test_dry_run_reports_changes_without_modifying_files(tmp_path: Path) -> None:
    wiki, report = copy_fixture_workspace(tmp_path)
    page = wiki / "LangGraph.md"
    log = wiki / "Log.md"
    before = page.read_text(encoding="utf-8")
    log_before = log.read_text(encoding="utf-8")

    result = run_sync(report, wiki)
    rendered = render_sync_result(result)

    assert page.read_text(encoding="utf-8") == before
    assert log.read_text(encoding="utf-8") == log_before
    assert result.applied_paths == ()
    assert result.preview.route_plan.touched_pages[0].page.title == "LangGraph"
    assert "mode: dry-run" in rendered
    assert "LangGraph supports stateful agents" in rendered
    assert "LangGraph docs: https://example.com/langgraph" in rendered
    assert "no files modified" in rendered


def test_apply_modifies_only_expected_files_and_appends_log(tmp_path: Path) -> None:
    wiki, report = copy_fixture_workspace(tmp_path)
    routed = wiki / "LangGraph.md"
    index = wiki / "Index.md"
    log = wiki / "Log.md"
    index_before = index.read_text(encoding="utf-8")

    result = run_sync(report, wiki, apply=True)

    assert {path.name for path in result.applied_paths} == {"LangGraph.md", "Log.md"}
    text = routed.read_text(encoding="utf-8")
    assert "- LangGraph supports stateful agents [1](https://example.com/langgraph)" in text
    assert "- [LangGraph docs](https://example.com/langgraph)" in text
    assert index.read_text(encoding="utf-8") == index_before
    log_text = log.read_text(encoding="utf-8")
    assert "## Sync " in log_text
    assert f"- report: {report.as_posix()}" in log_text
    assert "  - LangGraph.md" in log_text
    assert "- unresolved contradictions:\n  - None" in log_text


def test_apply_is_idempotent_for_existing_claims_and_sources(tmp_path: Path) -> None:
    wiki, report = copy_fixture_workspace(tmp_path)
    page = wiki / "LangGraph.md"

    run_sync(report, wiki, apply=True)
    run_sync(report, wiki, apply=True)

    text = page.read_text(encoding="utf-8")
    assert text.count("LangGraph supports stateful agents") == 1
    assert text.count("https://example.com/langgraph") == 2


def test_missing_sources_section_is_rejected(tmp_path: Path) -> None:
    wiki, report = copy_fixture_workspace(tmp_path)
    page = wiki / "LangGraph.md"
    page.write_text(page.read_text(encoding="utf-8").replace("\n## Sources\n", "\n"), encoding="utf-8")

    with pytest.raises(SyncError, match=r"missing required section\(s\): Sources"):
        run_sync(report, wiki, apply=True)


def test_unmatched_entities_are_not_created_without_explicit_flag(tmp_path: Path) -> None:
    wiki, report = copy_fixture_workspace(tmp_path)
    report.write_text(report.read_text(encoding="utf-8").replace("LangGraph", "Other Framework"), encoding="utf-8")

    result = run_sync(report, wiki, apply=True)

    assert {path.name for path in result.applied_paths} == {"Log.md"}
    assert result.preview.route_plan.unmatched_entities[0].entity.name == "Other Framework"
    assert not (wiki / "Other-Framework.md").exists()


def test_new_pages_require_explicit_flag(tmp_path: Path) -> None:
    wiki, report = copy_fixture_workspace(tmp_path)
    report.write_text(report.read_text(encoding="utf-8").replace("LangGraph", "Other Framework"), encoding="utf-8")

    result = run_sync(report, wiki, apply=True, allow_new_pages=True)

    new_page = wiki / "Other-Framework.md"
    assert {path.name for path in result.applied_paths} == {"Other-Framework.md", "Index.md", "Log.md"}
    assert new_page.exists()
    text = new_page.read_text(encoding="utf-8")
    assert "# Other Framework" in text
    assert "- Other Framework supports stateful agents [1](https://example.com/langgraph)" in text
    assert "- [Other Framework docs](https://example.com/langgraph)" in text
    assert "- [Other Framework](Other-Framework.md)" in (wiki / "Index.md").read_text(encoding="utf-8")


def test_new_page_creation_dedupes_repeated_unmatched_entities(tmp_path: Path) -> None:
    wiki, report = copy_fixture_workspace(tmp_path)
    output = parse_report_file(report)
    output.metadata.topic = "Other Framework"
    output.entities = [output.entities[0], output.entities[0], output.entities[0]]
    for entity in output.entities:
        entity.name = "Other Framework"
    output.claims[0].subject = "Other Framework"
    output.claims[0].text = "Other Framework supports stateful agents"
    report.write_text(render_report(output), encoding="utf-8")

    result = run_sync(report, wiki, apply=True, allow_new_pages=True)

    assert len(result.preview.route_plan.unmatched_entities) == 1
    assert {path.name for path in result.applied_paths} == {"Other-Framework.md", "Index.md", "Log.md"}
    assert sorted(path.name for path in wiki.glob("Other-Framework*.md")) == ["Other-Framework.md"]


def test_new_page_frontmatter_quotes_yaml_special_characters(tmp_path: Path) -> None:
    wiki, report = copy_fixture_workspace(tmp_path)
    output = parse_report_file(report)
    output.metadata.topic = "ACME: Framework"
    output.entities[0].name = "ACME: Framework"
    output.claims[0].text = "ACME: Framework supports stateful agents"
    report.write_text(render_report(output), encoding="utf-8")

    result = run_sync(report, wiki, apply=True, allow_new_pages=True)

    new_page = wiki / "ACME-Framework.md"
    assert {path.name for path in result.applied_paths} == {"ACME-Framework.md", "Index.md", "Log.md"}
    assert parse_page(new_page, wiki_root=wiki).title == "ACME: Framework"


def test_apply_log_includes_unresolved_contradictions(tmp_path: Path) -> None:
    wiki, report = copy_fixture_workspace(tmp_path)
    report.write_text(
        report.read_text(encoding="utf-8").replace(
            "## Contradictions\n- None\n",
            "## Contradictions\n- LangGraph release dates conflict [1](https://example.com/langgraph)\n",
        ),
        encoding="utf-8",
    )

    run_sync(report, wiki, apply=True)

    log_text = (wiki / "Log.md").read_text(encoding="utf-8")
    assert "- unresolved contradictions:" in log_text
    assert "  - LangGraph release dates conflict" in log_text
