import builtins
import importlib
import sys
from pathlib import Path
from shutil import copytree

import pytest

from autowiki.research import parse_report_file, render_report
from autowiki.sync import (
    SyncError,
    _atomic_write,
    _atomic_write_if_unchanged,
    compile_sync_graph,
    render_sync_result,
    run_sync,
)
from autowiki.wiki import parse_page


FIXTURES = Path(__file__).parent / "fixtures"
EXAMPLES = Path(__file__).parents[1] / "examples"


def copy_fixture_workspace(tmp_path: Path) -> tuple[Path, Path]:
    wiki = tmp_path / "wiki"
    reports = tmp_path / "reports"
    copytree(FIXTURES / "wiki", wiki)
    copytree(FIXTURES / "reports", reports)
    return wiki, reports / "langgraph.md"


def test_sync_graph_compiles() -> None:
    graph = compile_sync_graph()

    assert graph is not None


def test_cli_import_does_not_require_fcntl(monkeypatch: pytest.MonkeyPatch) -> None:
    original_import = builtins.__import__
    original_cli = sys.modules.get("autowiki.cli")
    original_sync = sys.modules.get("autowiki.sync")

    def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "fcntl":
            raise ModuleNotFoundError("No module named 'fcntl'")
        return original_import(name, globals, locals, fromlist, level)

    try:
        monkeypatch.setattr(builtins, "__import__", guarded_import)
        sys.modules.pop("autowiki.cli", None)
        sys.modules.pop("autowiki.sync", None)

        importlib.import_module("autowiki.cli")
    finally:
        import autowiki

        sys.modules.pop("autowiki.cli", None)
        sys.modules.pop("autowiki.sync", None)
        if original_cli is not None:
            sys.modules["autowiki.cli"] = original_cli
            setattr(autowiki, "cli", original_cli)
        elif hasattr(autowiki, "cli"):
            delattr(autowiki, "cli")
        if original_sync is not None:
            sys.modules["autowiki.sync"] = original_sync
            setattr(autowiki, "sync", original_sync)
        elif hasattr(autowiki, "sync"):
            delattr(autowiki, "sync")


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


def test_no_key_demo_expected_dry_run_output_matches_example() -> None:
    demo = EXAMPLES / "no-key-demo"
    result = run_sync(demo / "reports" / "langgraph.md", demo / "wiki")

    rendered = render_sync_result(result) + "\n"

    assert rendered == (demo / "expected-sync-dry-run.txt").read_text(encoding="utf-8")
    assert result.applied_paths == ()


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
    assert sorted(path.name for path in wiki.iterdir()) == ["Index.md", "LangGraph.md", "Log.md"]


def test_apply_is_idempotent_for_existing_claims_and_sources(tmp_path: Path) -> None:
    wiki, report = copy_fixture_workspace(tmp_path)
    page = wiki / "LangGraph.md"

    run_sync(report, wiki, apply=True)
    run_sync(report, wiki, apply=True)

    text = page.read_text(encoding="utf-8")
    assert text.count("LangGraph supports stateful agents") == 1
    assert text.count("https://example.com/langgraph") == 2


def test_apply_rejects_files_changed_after_preview(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    wiki, report = copy_fixture_workspace(tmp_path)
    page = wiki / "LangGraph.md"
    original = page.read_text(encoding="utf-8")

    import autowiki.sync as sync_module

    original_validate_node = sync_module._validate_node

    def mutate_after_validation(state):
        result = original_validate_node(state)
        page.write_text(original + "\nuser edit\n", encoding="utf-8")
        return result

    monkeypatch.setattr("autowiki.sync._validate_node", mutate_after_validation)
    monkeypatch.setattr("autowiki.sync._SYNC_GRAPH", None)

    with pytest.raises(SyncError, match="changed since preview"):
        run_sync(report, wiki, apply=True)

    assert page.read_text(encoding="utf-8") == original + "\nuser edit\n"


def test_atomic_write_preserves_existing_file_mode(tmp_path: Path) -> None:
    path = tmp_path / "Page.md"
    path.write_text("before\n", encoding="utf-8")
    path.chmod(0o640)

    _atomic_write(path, "after\n")

    assert path.read_text(encoding="utf-8") == "after\n"
    assert path.stat().st_mode & 0o777 == 0o640


def test_atomic_write_uses_readable_mode_for_new_files(tmp_path: Path) -> None:
    path = tmp_path / "Page.md"

    _atomic_write(path, "new\n")

    assert path.read_text(encoding="utf-8") == "new\n"
    assert path.stat().st_mode & 0o777 == 0o644


def test_atomic_write_if_unchanged_rejects_concurrent_edits(tmp_path: Path) -> None:
    path = tmp_path / "Log.md"
    path.write_text("before\n", encoding="utf-8")

    with pytest.raises(SyncError, match="changed since preview"):
        _atomic_write_if_unchanged(path, "after\n", expected_text="stale\n")

    assert path.read_text(encoding="utf-8") == "before\n"


def test_apply_rejects_page_edit_between_validation_and_write(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    wiki, report = copy_fixture_workspace(tmp_path)
    page = wiki / "LangGraph.md"
    original = page.read_text(encoding="utf-8")

    import autowiki.sync as sync_module

    original_atomic_write_if_unchanged = sync_module._atomic_write_if_unchanged
    injected = False

    def edit_before_compare(path: Path, text: str, *, expected_text: str | None):
        nonlocal injected
        if path == page and not injected:
            injected = True
            page.write_text(original + "\nlate user edit\n", encoding="utf-8")
        return original_atomic_write_if_unchanged(path, text, expected_text=expected_text)

    monkeypatch.setattr("autowiki.sync._atomic_write_if_unchanged", edit_before_compare)

    with pytest.raises(SyncError, match="changed since preview"):
        run_sync(report, wiki, apply=True)

    assert page.read_text(encoding="utf-8") == original + "\nlate user edit\n"


def test_duplicate_detection_only_checks_target_section(tmp_path: Path) -> None:
    wiki, report = copy_fixture_workspace(tmp_path)
    page = wiki / "LangGraph.md"
    text = page.read_text(encoding="utf-8")
    text = text.replace("## Summary\n", "## Summary\n- LangGraph supports stateful agents [1](https://example.com/langgraph)\n")
    page.write_text(text, encoding="utf-8")

    run_sync(report, wiki, apply=True)

    updated = page.read_text(encoding="utf-8")
    assert updated.count("- LangGraph supports stateful agents [1](https://example.com/langgraph)") == 2
    claims_section = updated.split("## Claims", 1)[1].split("## Sources", 1)[0]
    assert "- LangGraph supports stateful agents [1](https://example.com/langgraph)" in claims_section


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


def test_sync_dedupes_duplicate_source_urls_in_dry_run_and_apply(tmp_path: Path) -> None:
    wiki, report = copy_fixture_workspace(tmp_path)
    output = parse_report_file(report)
    output.sources.append(output.sources[0].model_copy(update={"title": "Duplicate LangGraph docs", "url": "https://EXAMPLE.com/langgraph/"}))
    output.entities[0].source_urls.append("https://EXAMPLE.com/langgraph/")
    output.claims[0].source_urls.append("https://EXAMPLE.com/langgraph/")
    report.write_text(render_report(output), encoding="utf-8")

    dry_run = run_sync(report, wiki)
    rendered = render_sync_result(dry_run)

    assert rendered.count("https://example.com/langgraph") == 2
    assert "Duplicate LangGraph docs" not in rendered

    result = run_sync(report, wiki, apply=True)
    text = (wiki / "LangGraph.md").read_text(encoding="utf-8")

    assert {path.name for path in result.applied_paths} == {"LangGraph.md", "Log.md"}
    assert text.count("https://example.com/langgraph") == 2
    assert "Duplicate LangGraph docs" not in text


def test_sync_dedupes_source_urls_already_present_in_target_page(tmp_path: Path) -> None:
    wiki, report = copy_fixture_workspace(tmp_path)
    page = wiki / "LangGraph.md"
    page.write_text(
        page.read_text(encoding="utf-8").replace(
            "## Sources\n",
            "## Sources\n- [Existing LangGraph docs](https://example.com/langgraph)\n",
        ),
        encoding="utf-8",
    )
    output = parse_report_file(report)
    output.sources[0].url = "https://EXAMPLE.com/langgraph/"
    output.claims[0].source_urls = ["https://EXAMPLE.com/langgraph/"]
    report.write_text(render_report(output), encoding="utf-8")

    result = run_sync(report, wiki, apply=True)
    text = page.read_text(encoding="utf-8")
    sources_section = text.split("## Sources", 1)[1]

    assert {path.name for path in result.applied_paths} == {"LangGraph.md", "Log.md"}
    assert "- [Existing LangGraph docs](https://example.com/langgraph)" in sources_section
    assert "- [LangGraph docs](https://EXAMPLE.com/langgraph/)" not in sources_section
    assert sources_section.count("https://example.com/langgraph") == 1


def test_sync_rejects_unsourced_claims_without_mutating_files(tmp_path: Path) -> None:
    wiki, report = copy_fixture_workspace(tmp_path)
    page = wiki / "LangGraph.md"
    log = wiki / "Log.md"
    before = page.read_text(encoding="utf-8")
    log_before = log.read_text(encoding="utf-8")
    output = parse_report_file(report)
    output.claims[0].source_urls = []
    report.write_text(render_report(output), encoding="utf-8")

    with pytest.raises(SyncError, match="claim must include at least one valid source URL"):
        run_sync(report, wiki, apply=True)

    assert page.read_text(encoding="utf-8") == before
    assert log.read_text(encoding="utf-8") == log_before
