from pathlib import Path

import pytest
import yaml
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from autowiki.config import load_config
from autowiki.models import Claim, Contradiction, EntityMention, Finding, ReportMetadata, ResearchOutput, Source
from autowiki.providers import FakeSearchTool
from autowiki.research import (
    ReportParseError,
    compile_research_graph,
    parse_report,
    parse_report_file,
    render_report,
    run_research,
)


class CapturingModel:
    def __init__(self, response: str = "captured summary") -> None:
        self.response = response
        self.prompts: list[str] = []

    def invoke(self, prompt: str):
        self.prompts.append(prompt)
        return self.response


def write_fake_config(path: Path | None = None) -> Path:
    path = path or Path("config.yaml")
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
    model = FakeListChatModel(responses=["Synthesized summary.", '{"entities": [], "claims": []}'])
    search = FakeSearchTool(
        [Source(title="LangGraph docs", url="https://example.com/langgraph", content="Stateful graphs")]
    )

    result = compile_research_graph(model, search).invoke({"topic": "LangGraph"})

    assert result["summary"] == "Synthesized summary."
    assert len(result["sources"]) == 1
    assert result["sources"][0].title == "LangGraph docs"
    assert result["findings"][0].summary == "LangGraph docs: Stateful graphs"
    assert result["entities"][0].name == "LangGraph"
    assert result["claims"][0].subject == "LangGraph"
    assert result.get("errors", []) == []


def test_research_graph_reports_agent_progress() -> None:
    model = FakeListChatModel(responses=["Synthesized summary."])
    search = FakeSearchTool(
        [Source(title="LangGraph docs", url="https://example.com/langgraph", content="Stateful graphs")]
    )
    progress: list[str] = []

    compile_research_graph(model, search, progress=progress.append).invoke({"topic": "LangGraph"})

    assert progress == [
        "research: landscape agent started",
        "research: landscape agent finished",
        "research: pinpoint agent started",
        "research: pinpoint agent finished",
        "research: contradiction agent started",
        "research: contradiction agent finished",
        "research: recency agent started",
        "research: recency agent finished",
        "research: synthesis agent started",
        "research: synthesis agent finished",
        "research: curation agent started",
        "research: curation agent finished",
    ]


def test_synthesis_prompt_includes_accumulated_evidence() -> None:
    model = CapturingModel("evidence summary")
    search = FakeSearchTool(
        [Source(title="LangGraph docs", url="https://example.com/langgraph", content="Stateful graphs")]
    )

    result = compile_research_graph(model, search).invoke({"topic": "LangGraph"})

    assert result["summary"] == "evidence summary"
    assert len(model.prompts) == 2
    prompt = model.prompts[0]
    assert "Use only the evidence below" in prompt
    assert "LangGraph docs: Stateful graphs" in prompt
    assert "https://example.com/langgraph" in prompt
    assert "Claims:" in prompt
    assert "Sources:" in prompt
    assert "canonical wiki entities" in model.prompts[1]


def test_research_graph_uses_structured_model_curation_for_wiki_entities() -> None:
    model = FakeListChatModel(
        responses=[
            "Hermes Agent is useful for persistent workflows.",
            (
                '{"entities":[{"name":"Hermes Agent","kind":"project",'
                '"aliases":["hermes agent os proven workflows/usecases"],'
                '"source_urls":["https://example.com/hermes"]}],'
                '"claims":[{"text":"Hermes Agent supports persistent workflows.",'
                '"subject":"Hermes Agent","source_urls":["https://example.com/hermes"]}]}'
            ),
        ]
    )
    search = FakeSearchTool(
        [Source(title="Hermes docs", url="https://example.com/hermes", content="Persistent workflows")]
    )

    result = compile_research_graph(model, search).invoke({"topic": "hermes agent os proven workflows/usecases"})

    assert result["curated_entities"][0].name == "Hermes Agent"
    assert result["curated_entities"][0].aliases == ["hermes agent os proven workflows/usecases"]
    assert result["curated_claims"][0].subject == "Hermes Agent"


def test_research_graph_records_curation_parse_failures() -> None:
    model = FakeListChatModel(responses=["summary", "not valid json"])
    search = FakeSearchTool(
        [Source(title="LangGraph docs", url="https://example.com/langgraph", content="Stateful graphs")]
    )

    result = compile_research_graph(model, search).invoke({"topic": "LangGraph"})

    assert any("curation model failed" in error for error in result["errors"])


def test_research_run_writes_structured_report_with_fake_providers(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    config = load_config(write_fake_config())

    result = run_research("LangGraph", config, tmp_path, {})

    assert result.report_path == tmp_path / "reports" / "langgraph.md"
    report = result.report_path.read_text(encoding="utf-8")
    assert "# Research: LangGraph" in report
    assert "## Summary" in report
    assert "No sources were found for LangGraph." in report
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

    assert result["summary"] == "No sources were found for LangGraph."
    assert any("landscape failed: boom" in error for error in result["errors"])
    assert any("pinpoint failed: boom" in error for error in result["errors"])
    assert any("recency failed: boom" in error for error in result["errors"])


def test_render_report_quotes_frontmatter_scalars(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    config = load_config(write_fake_config())
    output = run_research("LangGraph: state\na: b", config, tmp_path, {}).output
    output.metadata.model = "fake: model"

    report = render_report(output)
    frontmatter = report.split("---", 2)[1]
    parsed = yaml.safe_load(frontmatter)

    assert parsed["topic"] == "LangGraph: state\na: b"
    assert parsed["model"] == "fake: model"


def test_render_report_includes_errors(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    config = load_config(write_fake_config())
    output = run_research("LangGraph", config, tmp_path, {}).output
    output.errors.append("example warning")

    report = render_report(output)

    assert "## Errors" in report
    assert "- example warning" in report


def test_parse_report_extracts_sync_sections(tmp_path: Path) -> None:
    output = ResearchOutput(
        metadata=ReportMetadata(topic="LangGraph", model="fake-model", search_provider="fake"),
        summary="LangGraph uses stateful graph execution.",
        findings=[Finding(summary="LangGraph docs: Stateful graphs", source_urls=["https://example.com/langgraph"])],
        entities=[EntityMention(name="LangGraph", source_urls=["https://example.com/langgraph"])],
        claims=[Claim(text="LangGraph supports stateful agents", source_urls=["https://example.com/langgraph"])],
        contradictions=[Contradiction(summary="No contradictions found", source_urls=[])],
        sources=[Source(title="LangGraph docs", url="https://example.com/langgraph")],
        errors=["non-fatal warning"],
    )
    report = render_report(output)
    report_path = tmp_path / "langgraph.md"
    report_path.write_text(report, encoding="utf-8")

    parsed = parse_report_file(report_path)

    assert parsed.metadata.topic == "LangGraph"
    assert parsed.metadata.model == "fake-model"
    assert parsed.metadata.search_provider == "fake"
    assert parsed.summary == "LangGraph uses stateful graph execution."
    assert parsed.findings[0].summary == "LangGraph docs: Stateful graphs"
    assert parsed.findings[0].source_urls == ["https://example.com/langgraph"]
    assert parsed.entities[0].name == "LangGraph"
    assert parsed.claims[0].text == "LangGraph supports stateful agents"
    assert parsed.contradictions[0].summary == "No contradictions found"
    assert parsed.sources[0].title == "LangGraph docs"
    assert str(parsed.sources[0].url) == "https://example.com/langgraph"
    assert parsed.errors == ["non-fatal warning"]


def test_rendered_report_preserves_structured_sync_metadata() -> None:
    output = ResearchOutput(
        metadata=ReportMetadata(topic="LangGraph", model="fake-model", search_provider="fake"),
        summary="LangGraph uses stateful graph execution.",
        entities=[
            EntityMention(
                name="LangGraph",
                kind="framework",
                aliases=["LangGraph Platform"],
                source_urls=["https://example.com/langgraph"],
            )
        ],
        claims=[
            Claim(
                text="LangGraph supports stateful agents",
                subject="LangGraph",
                source_urls=["https://example.com/langgraph"],
            )
        ],
        sources=[Source(title="LangGraph docs", url="https://example.com/langgraph")],
    )

    parsed = parse_report(render_report(output))

    assert parsed.entities[0].kind == "framework"
    assert parsed.entities[0].aliases == ["LangGraph Platform"]
    assert parsed.claims[0].subject == "LangGraph"


def test_parse_report_accepts_legacy_deepwiki_sync_metadata_heading() -> None:
    output = ResearchOutput(
        metadata=ReportMetadata(topic="LangGraph", model="fake-model", search_provider="fake"),
        summary="LangGraph uses stateful graph execution.",
        entities=[
            EntityMention(
                name="LangGraph",
                kind="framework",
                aliases=["LangGraph Platform"],
                source_urls=["https://example.com/langgraph"],
            )
        ],
        claims=[
            Claim(
                text="LangGraph supports stateful agents",
                subject="LangGraph",
                source_urls=["https://example.com/langgraph"],
            )
        ],
        sources=[Source(title="LangGraph docs", url="https://example.com/langgraph")],
    )
    legacy_report = render_report(output).replace("## Autowiki Sync Metadata", "## DeepWiki Sync Metadata")

    parsed = parse_report(legacy_report)

    assert parsed.entities[0].kind == "framework"
    assert parsed.entities[0].aliases == ["LangGraph Platform"]
    assert parsed.claims[0].subject == "LangGraph"


def test_parse_report_rejects_malformed_sync_metadata_with_actionable_error() -> None:
    output = ResearchOutput(
        metadata=ReportMetadata(topic="LangGraph", model="fake-model", search_provider="fake"),
        summary="LangGraph uses stateful graph execution.",
        entities=[EntityMention(name="LangGraph", source_urls=["https://example.com/langgraph"])],
        claims=[Claim(text="LangGraph supports stateful agents", subject="LangGraph")],
        sources=[Source(title="LangGraph docs", url="https://example.com/langgraph")],
    )
    report = render_report(output)
    broken_report = report.replace(
        "entities:\n- name: LangGraph",
        "entities:\n- [unterminated",
    )

    with pytest.raises(ReportParseError, match="Autowiki Sync Metadata is invalid"):
        parse_report(broken_report)


def test_parse_report_rejects_duplicate_required_sections() -> None:
    output = ResearchOutput(
        metadata=ReportMetadata(topic="LangGraph", model="fake-model", search_provider="fake"),
        summary="LangGraph uses stateful graph execution.",
    )
    report = render_report(output).replace("## Sources\n", "## Claims\n- duplicate\n\n## Sources\n")

    with pytest.raises(ReportParseError, match="duplicate section: Claims"):
        parse_report(report)


def test_rendered_report_with_multiline_bullet_text_round_trips() -> None:
    output = ResearchOutput(
        metadata=ReportMetadata(topic="LangGraph", model="fake-model", search_provider="fake"),
        summary="LangGraph uses stateful graph execution.",
        findings=[Finding(summary="first line\nsecond line\twith spacing", source_urls=["https://example.com/langgraph"])],
        entities=[EntityMention(name="LangGraph\nPlatform", source_urls=["https://example.com/langgraph"])],
        claims=[Claim(text="LangGraph supports\nstateful agents", source_urls=["https://example.com/langgraph"])],
        contradictions=[Contradiction(summary="No\ncontradictions found", source_urls=[])],
        sources=[Source(title="LangGraph docs", url="https://example.com/langgraph")],
        errors=["warning line one\nwarning line two"],
    )

    report = render_report(output)
    parsed = parse_report(report)

    assert parsed.findings[0].summary == "first line second line with spacing"
    assert parsed.findings[0].source_urls == ["https://example.com/langgraph"]
    assert parsed.entities[0].name == "LangGraph Platform"
    assert parsed.claims[0].text == "LangGraph supports stateful agents"
    assert parsed.contradictions[0].summary == "No contradictions found"
    assert parsed.errors == ["warning line one warning line two"]


def test_rendered_report_with_markdown_link_delimiters_round_trips() -> None:
    url = "https://example.com/a_(b)?q=x y"
    output = ResearchOutput(
        metadata=ReportMetadata(topic="LangGraph", model="fake-model", search_provider="fake"),
        summary="LangGraph uses stateful graph execution.",
        findings=[Finding(summary="Source with parenthesized URL", source_urls=[url])],
        entities=[EntityMention(name="LangGraph", source_urls=[url])],
        claims=[Claim(text="LangGraph supports stateful agents", source_urls=[url])],
        contradictions=[],
        sources=[Source(title="RFC [draft] \\ notes", url=url)],
        errors=[],
    )

    report = render_report(output)
    parsed = parse_report(report)

    assert "RFC \\[draft\\] \\\\ notes" in report
    assert "https://example.com/a_%28b%29?q=x%20y" in report
    assert parsed.findings[0].source_urls == [url]
    assert parsed.entities[0].source_urls == [url]
    assert parsed.claims[0].source_urls == [url]
    assert parsed.sources[0].title == "RFC [draft] \\ notes"
    assert str(parsed.sources[0].url) == url


def test_rendered_report_with_markdown_links_in_bullet_text_round_trips() -> None:
    output = ResearchOutput(
        metadata=ReportMetadata(topic="LangGraph", model="fake-model", search_provider="fake"),
        summary="LangGraph uses stateful graph execution.",
        findings=[
            Finding(
                summary="Read [docs](https://example.com/doc) for details",
                source_urls=["https://example.com/langgraph"],
            )
        ],
        entities=[EntityMention(name="LangGraph [Platform](https://example.com/platform)", source_urls=[])],
        claims=[Claim(text="Claim includes [literal](https://example.com/literal)", source_urls=[])],
        contradictions=[Contradiction(summary="Conflict in [note](https://example.com/note)", source_urls=[])],
        sources=[],
        errors=["warning has [link](https://example.com/warning)"],
    )

    report = render_report(output)
    parsed = parse_report(report)

    assert "Read \\[docs\\](https://example.com/doc)" in report
    assert parsed.findings[0].summary == "Read [docs](https://example.com/doc) for details"
    assert parsed.findings[0].source_urls == ["https://example.com/langgraph"]
    assert parsed.entities[0].name == "LangGraph [Platform](https://example.com/platform)"
    assert parsed.entities[0].source_urls == []
    assert parsed.claims[0].text == "Claim includes [literal](https://example.com/literal)"
    assert parsed.contradictions[0].summary == "Conflict in [note](https://example.com/note)"
    assert parsed.errors == ["warning has [link](https://example.com/warning)"]


def test_parse_report_rejects_malformed_reports_with_actionable_errors() -> None:
    with pytest.raises(ReportParseError, match="frontmatter"):
        parse_report("# not a report\n")

    report = "---\ntopic: LangGraph\ncreated_at: 2026-01-01T00:00:00+00:00\nmodel: fake\n---\n## Summary\nOk\n"
    with pytest.raises(ReportParseError, match="search_provider"):
        parse_report(report)

    report = (
        "---\n"
        "topic: LangGraph\n"
        "created_at: 2026-01-01T00:00:00+00:00\n"
        "model: fake\n"
        "search_provider: fake\n"
        "---\n"
        "## Summary\nOk\n"
    )
    with pytest.raises(ReportParseError, match="Findings"):
        parse_report(report)


def test_parse_report_fixture_for_downstream_sync() -> None:
    fixture = Path(__file__).parent / "fixtures" / "reports" / "langgraph.md"

    parsed = parse_report_file(fixture)

    assert parsed.metadata.topic == "LangGraph"
    assert parsed.entities[0].name == "LangGraph"
    assert parsed.claims[0].text == "LangGraph supports stateful agents"
    assert parsed.sources[0].title == "LangGraph docs"


def test_report_render_and_parse_dedupe_sources_by_normalized_url(tmp_path: Path) -> None:
    output = ResearchOutput(
        metadata=ReportMetadata(topic="LangGraph", model="fake-model", search_provider="fake"),
        summary="Summary",
        sources=[
            Source(title="LangGraph docs", url="https://EXAMPLE.com/langgraph/"),
            Source(title="Duplicate docs", url="https://example.com/langgraph"),
        ],
        entities=[EntityMention(name="LangGraph", source_urls=["https://EXAMPLE.com/langgraph/", "https://example.com/langgraph"])],
        claims=[Claim(text="LangGraph supports stateful agents", source_urls=["https://EXAMPLE.com/langgraph/", "https://example.com/langgraph"])],
    )
    report = render_report(output)
    report_path = tmp_path / "langgraph.md"
    report_path.write_text(report, encoding="utf-8")

    parsed = parse_report_file(report_path)

    assert report.count("## Sources") == 1
    assert report.count("https://EXAMPLE.com/langgraph/") == 5
    assert "Duplicate docs" not in report
    assert len(parsed.sources) == 1
    assert parsed.claims[0].source_urls == ["https://EXAMPLE.com/langgraph/"]
