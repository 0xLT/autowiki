from pathlib import Path

import pytest

from deepwiki.models import Claim, EntityMention, ReportMetadata, ResearchOutput, Source
from deepwiki.wiki import WikiParseError, parse_wiki, route_report_to_wiki


def write_page(path: Path, title: str, aliases: list[str] | None = None) -> None:
    alias_lines = "" if aliases is None else "aliases:\n" + "".join(f"  - {alias}\n" for alias in aliases)
    path.write_text(
        f"---\ntitle: {title}\n{alias_lines}---\n\n# {title}\n\n## Summary\n\n## Claims\n\n## Sources\n",
        encoding="utf-8",
    )


def report_for(entity: EntityMention, claim: Claim | None = None) -> ResearchOutput:
    source = Source(title="LangGraph docs", url="https://example.com/langgraph")
    return ResearchOutput(
        metadata=ReportMetadata(topic="LangGraph", model="fake", search_provider="fake"),
        summary="summary",
        entities=[entity],
        claims=[claim or Claim(text=f"{entity.name} supports stateful agents", subject=entity.name, source_urls=[str(source.url)])],
        sources=[source],
    )


def test_route_matches_exact_page_title(tmp_path: Path) -> None:
    wiki = tmp_path / "wiki"
    wiki.mkdir()
    (wiki / "Index.md").write_text("# Index\n\n- [LangGraph](LangGraph.md)\n", encoding="utf-8")
    write_page(wiki / "LangGraph.md", "LangGraph")

    plan = route_report_to_wiki(report_for(EntityMention(name="LangGraph", source_urls=["https://example.com/langgraph"])), wiki)

    assert plan.unmatched_entities == ()
    assert len(plan.touched_pages) == 1
    route = plan.touched_pages[0]
    assert route.page.title == "LangGraph"
    assert route.matches[0].match_kind == "exact"
    assert route.claims[0].text == "LangGraph supports stateful agents"
    assert route.sources[0].title == "LangGraph docs"


def test_route_matches_page_alias(tmp_path: Path) -> None:
    wiki = tmp_path / "wiki"
    wiki.mkdir()
    (wiki / "Index.md").write_text("# Index\n\n- [LangGraph](LangGraph.md) aliases: LG, LangGraph Platform\n", encoding="utf-8")
    write_page(wiki / "LangGraph.md", "LangGraph")

    plan = route_report_to_wiki(report_for(EntityMention(name="LG")), wiki)

    assert plan.touched_pages[0].matches[0].match_kind == "exact"
    assert plan.touched_pages[0].matches[0].matched_text == "LG"


def test_route_matches_normalized_title(tmp_path: Path) -> None:
    wiki = tmp_path / "wiki"
    wiki.mkdir()
    (wiki / "Index.md").write_text("# Index\n", encoding="utf-8")
    write_page(wiki / "LangGraph.md", "LangGraph Platform")

    plan = route_report_to_wiki(report_for(EntityMention(name="langgraph-platform")), wiki)

    assert plan.touched_pages[0].page.title == "LangGraph Platform"
    assert plan.touched_pages[0].matches[0].match_kind == "normalized"


def test_route_matches_bounded_fuzzy_title(tmp_path: Path) -> None:
    wiki = tmp_path / "wiki"
    wiki.mkdir()
    (wiki / "Index.md").write_text("# Index\n", encoding="utf-8")
    write_page(wiki / "LangGraph.md", "LangGraph")

    plan = route_report_to_wiki(report_for(EntityMention(name="LangGrap")), wiki)

    assert plan.touched_pages[0].page.title == "LangGraph"
    assert plan.touched_pages[0].matches[0].match_kind == "fuzzy"


def test_unmatched_entities_are_reported_without_creating_pages(tmp_path: Path) -> None:
    wiki = tmp_path / "wiki"
    wiki.mkdir()
    (wiki / "Index.md").write_text("# Index\n", encoding="utf-8")
    write_page(wiki / "LangGraph.md", "LangGraph")

    plan = route_report_to_wiki(report_for(EntityMention(name="Unrelated Framework")), wiki)

    assert plan.touched_pages == ()
    assert plan.unmatched_entities[0].entity.name == "Unrelated Framework"
    assert not (wiki / "Unrelated Framework.md").exists()


def test_parse_wiki_rejects_malformed_index(tmp_path: Path) -> None:
    wiki = tmp_path / "wiki"
    wiki.mkdir()
    (wiki / "Index.md").write_text("# Index\n\n- [Missing target]\n", encoding="utf-8")

    with pytest.raises(WikiParseError, match="malformed Index"):
        parse_wiki(wiki)


def test_parse_wiki_rejects_malformed_frontmatter(tmp_path: Path) -> None:
    wiki = tmp_path / "wiki"
    wiki.mkdir()
    (wiki / "Index.md").write_text("# Index\n", encoding="utf-8")
    (wiki / "Bad.md").write_text("---\ntitle:\n  - not a string\n---\n# Bad\n", encoding="utf-8")

    with pytest.raises(WikiParseError, match="title must be a string"):
        parse_wiki(wiki)


def test_parse_wiki_rejects_indexed_symlink_outside_wiki_root(tmp_path: Path) -> None:
    wiki = tmp_path / "wiki"
    outside = tmp_path / "outside"
    wiki.mkdir()
    outside.mkdir()
    write_page(outside / "Escaped.md", "Escaped")
    (wiki / "Escaped.md").symlink_to(outside / "Escaped.md")
    (wiki / "Index.md").write_text("# Index\n\n- [Escaped](Escaped.md)\n", encoding="utf-8")

    with pytest.raises(WikiParseError, match="outside wiki root"):
        parse_wiki(wiki)


def test_parse_wiki_rejects_discovered_symlink_outside_wiki_root(tmp_path: Path) -> None:
    wiki = tmp_path / "wiki"
    outside = tmp_path / "outside"
    wiki.mkdir()
    outside.mkdir()
    (wiki / "Index.md").write_text("# Index\n", encoding="utf-8")
    write_page(outside / "Escaped.md", "Escaped")
    (wiki / "Escaped.md").symlink_to(outside / "Escaped.md")

    with pytest.raises(WikiParseError, match="outside wiki root"):
        parse_wiki(wiki)


def test_duplicate_exact_aliases_are_unmatched_as_ambiguous(tmp_path: Path) -> None:
    wiki = tmp_path / "wiki"
    wiki.mkdir()
    (wiki / "Index.md").write_text("# Index\n", encoding="utf-8")
    write_page(wiki / "First.md", "First", aliases=["Shared"])
    write_page(wiki / "Second.md", "Second", aliases=["Shared"])

    plan = route_report_to_wiki(report_for(EntityMention(name="Shared")), wiki)

    assert plan.touched_pages == ()
    assert plan.unmatched_entities[0].entity.name == "Shared"


def test_index_description_text_is_not_treated_as_aliases(tmp_path: Path) -> None:
    wiki = tmp_path / "wiki"
    wiki.mkdir()
    (wiki / "Index.md").write_text(
        "# Index\n\n- [LangGraph](LangGraph.md) - stateful agent framework\n",
        encoding="utf-8",
    )
    write_page(wiki / "LangGraph.md", "LangGraph")

    plan = route_report_to_wiki(report_for(EntityMention(name="stateful agent framework")), wiki)

    assert plan.touched_pages == ()
    assert plan.unmatched_entities[0].entity.name == "stateful agent framework"


def test_duplicate_normalized_titles_are_unmatched_as_ambiguous(tmp_path: Path) -> None:
    wiki = tmp_path / "wiki"
    wiki.mkdir()
    (wiki / "Index.md").write_text("# Index\n", encoding="utf-8")
    write_page(wiki / "First.md", "LangGraph Platform")
    write_page(wiki / "Second.md", "LangGraph-Platform")

    plan = route_report_to_wiki(report_for(EntityMention(name="langgraph platform")), wiki)

    assert plan.touched_pages == ()
    assert plan.unmatched_entities[0].entity.name == "langgraph platform"


def test_equal_fuzzy_candidates_are_unmatched_as_ambiguous(tmp_path: Path) -> None:
    wiki = tmp_path / "wiki"
    wiki.mkdir()
    (wiki / "Index.md").write_text("# Index\n", encoding="utf-8")
    write_page(wiki / "First.md", "LangGraph A")
    write_page(wiki / "Second.md", "LangGraph B")

    plan = route_report_to_wiki(report_for(EntityMention(name="LangGraph")), wiki, fuzzy_threshold=0.8)

    assert plan.touched_pages == ()
    assert plan.unmatched_entities[0].entity.name == "LangGraph"


def test_claim_fallback_does_not_substring_match_short_aliases(tmp_path: Path) -> None:
    wiki = tmp_path / "wiki"
    wiki.mkdir()
    (wiki / "Index.md").write_text("# Index\n", encoding="utf-8")
    write_page(wiki / "AI.md", "Artificial Intelligence", aliases=["AI"])
    report = report_for(
        EntityMention(name="Artificial Intelligence"),
        Claim(text="The vendor paid for hosting", subject="", source_urls=["https://example.com/langgraph"]),
    )

    plan = route_report_to_wiki(report, wiki)

    assert len(plan.touched_pages) == 1
    assert plan.touched_pages[0].matches[0].entity.name == "Artificial Intelligence"
    assert plan.touched_pages[0].claims == ()


def test_claim_fallback_uses_token_phrase_matching(tmp_path: Path) -> None:
    wiki = tmp_path / "wiki"
    wiki.mkdir()
    (wiki / "Index.md").write_text("# Index\n", encoding="utf-8")
    write_page(wiki / "LangGraph.md", "LangGraph")
    report = report_for(
        EntityMention(name="LangGraph"),
        Claim(text="LangGraph supports stateful agents", subject="", source_urls=["https://example.com/langgraph"]),
    )

    plan = route_report_to_wiki(report, wiki)

    assert plan.touched_pages[0].claims[0].text == "LangGraph supports stateful agents"


def test_fixture_wiki_routes_fixture_report() -> None:
    root = Path(__file__).parent / "fixtures"
    from deepwiki.research import parse_report_file

    report = parse_report_file(root / "reports" / "langgraph.md")
    plan = route_report_to_wiki(report, root / "wiki")

    assert plan.touched_pages[0].page.title == "LangGraph"
    assert plan.touched_pages[0].claims[0].text == "LangGraph supports stateful agents"
