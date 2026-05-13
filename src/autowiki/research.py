from __future__ import annotations

import re
import warnings
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping
from urllib.parse import quote, unquote

import yaml
from langchain_core._api.deprecation import LangChainPendingDeprecationWarning
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field

warnings.filterwarnings(
    "ignore",
    message=r"The default value of `allowed_objects` will change in a future version\..*",
    category=LangChainPendingDeprecationWarning,
    module=r"langgraph\.cache\.base",
)

from langgraph.graph import END, StateGraph

from autowiki.config import AutowikiConfig
from autowiki.models import (
    Claim,
    Contradiction,
    EntityMention,
    Finding,
    ReportMetadata,
    ResearchGraphState,
    ResearchOutput,
    Source,
    dedupe_source_urls,
    dedupe_sources,
    normalize_source_url,
    _dedupe_strings,
    empty_research_state,
    normalize_text,
    state_to_research_output,
)
from autowiki.providers import create_chat_model, create_search_tool, normalize_search_results


LANDSCAPE_PROMPT = "Map the research landscape for: {topic}"
PINPOINT_PROMPT = "Find precise facts and named entities for: {topic}"
CONTRADICTION_PROMPT = "Look for conflicting claims about: {topic}"
RECENCY_PROMPT = "Find recent developments for: {topic}"
SYNTHESIS_PROMPT = "Synthesize a cited research report for: {topic}"
CURATION_PROMPT = "Curate canonical wiki entities and source-backed claims for: {topic}"
ProgressCallback = Callable[[str], None]


class ResearchCuration(BaseModel):
    """Model-curated wiki integration data parsed from structured output."""

    entities: list[EntityMention] = Field(default_factory=list)
    claims: list[Claim] = Field(default_factory=list)


CURATION_PARSER = PydanticOutputParser(pydantic_object=ResearchCuration)


class ResearchGraphError(RuntimeError):
    """Raised when the research graph cannot run or write its report."""


class ReportParseError(ValueError):
    """Raised when a markdown research report cannot be parsed for sync."""


@dataclass(frozen=True)
class ResearchRunResult:

    report_path: Path
    output: ResearchOutput


def compile_research_graph(
    model: Any,
    search_tool: Any,
    *,
    progress: ProgressCallback | None = None,
) -> Any:
    """Compile the MVP LangGraph research graph."""

    graph = StateGraph(ResearchGraphState)
    graph.add_node(
        "landscape",
        _safe_node("landscape", _search_node(search_tool, LANDSCAPE_PROMPT), progress),
    )
    graph.add_node(
        "pinpoint",
        _safe_node("pinpoint", _search_node(search_tool, PINPOINT_PROMPT), progress),
    )
    graph.add_node("contradiction", _safe_node("contradiction", _contradiction_node, progress))
    graph.add_node(
        "recency",
        _safe_node("recency", _search_node(search_tool, RECENCY_PROMPT), progress),
    )
    graph.add_node("synthesis", _safe_node("synthesis", _synthesis_node(model), progress))
    graph.add_node("curation", _safe_node("curation", _curation_node(model), progress))
    graph.set_entry_point("landscape")
    graph.add_edge("landscape", "pinpoint")
    graph.add_edge("pinpoint", "contradiction")
    graph.add_edge("contradiction", "recency")
    graph.add_edge("recency", "synthesis")
    graph.add_edge("synthesis", "curation")
    graph.add_edge("curation", END)
    return graph.compile()


def run_research(
    topic: str,
    config: AutowikiConfig,
    root: Path,
    env: Mapping[str, str] | None = None,
    *,
    progress: ProgressCallback | None = None,
) -> ResearchRunResult:
    """Run research and write a markdown report into the configured reports path."""

    clean_topic = topic.strip()
    if not clean_topic:
        raise ResearchGraphError("topic must not be empty")

    try:
        model = create_chat_model(config, env)
        search_tool = create_search_tool(config, env)
        graph = compile_research_graph(model, search_tool, progress=progress)
        state = graph.invoke(
            empty_research_state(
                clean_topic,
                model=config.provider_model,
                search_provider=config.search_provider,
            )
        )
    except Exception as exc:
        raise ResearchGraphError(f"research graph failed: {exc}") from exc

    output = state_to_research_output(state)
    report_path = _write_report(root / config.reports_path, output)
    return ResearchRunResult(report_path=report_path, output=output)


def _safe_node(
    name: str,
    node: Callable[[ResearchGraphState], ResearchGraphState],
    progress: ProgressCallback | None = None,
) -> Callable[[ResearchGraphState], ResearchGraphState]:
    def wrapped(state: ResearchGraphState) -> ResearchGraphState:
        _emit_agent_progress(progress, name, "started")
        try:
            result = node(state)
        except Exception as exc:  # pragma: no cover - exercised through graph tests
            _emit_agent_progress(progress, name, "failed")
            return {"errors": [f"{name} failed: {exc}"]}
        _emit_agent_progress(progress, name, "finished")
        return result

    return wrapped


def _emit_agent_progress(progress: ProgressCallback | None, name: str, event: str) -> None:
    if progress is not None:
        progress(f"research: {name} agent {event}")


def _search_node(search_tool: Any, prompt: str) -> Callable[[ResearchGraphState], ResearchGraphState]:
    def run(state: ResearchGraphState) -> ResearchGraphState:
        topic = state["topic"]
        query = prompt.format(topic=topic)
        raw_results = search_tool.invoke({"query": query})
        sources = dedupe_sources(normalize_search_results(raw_results))
        source_urls = dedupe_source_urls([str(source.url) for source in sources])
        findings = [
            Finding(
                summary=_finding_summary(source),
                source_urls=[str(source.url)],
                confidence="source-backed",
            )
            for source in sources
        ]
        entities = [EntityMention(name=topic, kind="topic", source_urls=source_urls)] if sources else []
        claims = [
            Claim(text=finding.summary, subject=topic, source_urls=finding.source_urls)
            for finding in findings
        ]
        return {"sources": sources, "findings": findings, "entities": entities, "claims": claims}

    return run


def _contradiction_node(state: ResearchGraphState) -> ResearchGraphState:
    claims = state.get("claims", [])
    contradictions: list[Contradiction] = []
    seen: dict[str, int] = {}
    for index, claim in enumerate(claims):
        normalized = claim.text.lower().replace("not ", "").strip()
        previous = seen.get(normalized)
        if previous is not None and claim.text.lower() != claims[previous].text.lower():
            contradictions.append(
                Contradiction(
                    summary=f"Potential conflict between claims {previous} and {index}",
                    claim_indices=[previous, index],
                    source_urls=[*claims[previous].source_urls, *claim.source_urls],
                )
            )
        seen[normalized] = index
    return {"contradictions": contradictions}


def _synthesis_node(model: Any) -> Callable[[ResearchGraphState], ResearchGraphState]:
    def run(state: ResearchGraphState) -> ResearchGraphState:
        findings = state.get("findings", [])
        if findings:
            fallback = " ".join(finding.summary for finding in findings[:3])
        else:
            fallback = f"No sources were found for {state['topic']}."

        try:
            prompt = _synthesis_prompt(state)
            if prompt is None:
                return {"summary": fallback}
            response = model.invoke(prompt)
            content = str(getattr(response, "content", response)).strip()
        except Exception as exc:
            return {"summary": fallback, "errors": [f"synthesis model failed: {exc}"]}

        return {"summary": content or fallback}

    return run


def _synthesis_prompt(state: ResearchGraphState) -> str | None:
    findings = state.get("findings", [])
    claims = state.get("claims", [])
    contradictions = state.get("contradictions", [])
    sources = state.get("sources", [])
    if not findings and not claims and not sources:
        return None

    lines = [
        SYNTHESIS_PROMPT.format(topic=state["topic"]),
        "Use only the evidence below. If evidence is insufficient, say so.",
        "",
        "Findings:",
        *_numbered([_with_urls(finding.summary, finding.source_urls) for finding in findings]),
        "",
        "Claims:",
        *_numbered([_with_urls(claim.text, claim.source_urls) for claim in claims]),
        "",
        "Contradictions:",
        *_numbered([_with_urls(item.summary, item.source_urls) for item in contradictions]),
        "",
        "Sources:",
        *_numbered([f"{source.title}: {source.url}" for source in sources]),
    ]
    return "\n".join(lines)


def _curation_node(model: Any) -> Callable[[ResearchGraphState], ResearchGraphState]:
    def run(state: ResearchGraphState) -> ResearchGraphState:
        prompt = _curation_prompt(state)
        if prompt is None:
            return {}

        try:
            response = model.invoke(prompt)
            content = str(getattr(response, "content", response)).strip()
            curation = CURATION_PARSER.parse(content)
        except Exception as exc:
            return {"errors": [f"curation model failed: {exc}"]}

        result: ResearchGraphState = {}
        entities = _dedupe_entities(curation.entities)
        claims = _source_backed_claims(curation.claims)
        if entities:
            result["curated_entities"] = entities
        if claims:
            result["curated_claims"] = claims
        dropped = len(curation.claims) - len(claims)
        if dropped:
            result["errors"] = [f"dropped {dropped} unsourced curated claim(s)"]
        return result

    return run


def _curation_prompt(state: ResearchGraphState) -> str | None:
    findings = state.get("findings", [])
    claims = state.get("claims", [])
    sources = state.get("sources", [])
    if not findings and not claims and not sources:
        return None

    lines = [
        CURATION_PROMPT.format(topic=state["topic"]),
        "",
        "Return canonical wiki entities, not raw query strings.",
        "Prefer durable concepts, products, people, organizations, and named workflows.",
        "Use aliases for raw topic wording or alternate names that should route to the same page.",
        "Keep every claim source-backed and set each claim subject to a returned entity name.",
        "",
        CURATION_PARSER.get_format_instructions(),
        "",
        "Current summary:",
        state.get("summary") or "None",
        "",
        "Raw entities:",
        *_numbered([_with_urls(entity.name, entity.source_urls) for entity in state.get("entities", [])]),
        "",
        "Findings:",
        *_numbered([_with_urls(finding.summary, finding.source_urls) for finding in findings]),
        "",
        "Claims:",
        *_numbered([_with_urls(claim.text, claim.source_urls) for claim in claims]),
        "",
        "Sources:",
        *_numbered([f"{source.title}: {source.url}" for source in sources]),
    ]
    return "\n".join(lines)


def _dedupe_entities(entities: list[EntityMention]) -> list[EntityMention]:
    merged: dict[str, EntityMention] = {}
    for entity in entities:
        key = normalize_text(entity.name)
        if not key:
            continue
        entity.source_urls = dedupe_source_urls(entity.source_urls)
        existing = merged.get(key)
        if existing is None:
            merged[key] = entity
            continue
        existing.aliases = _dedupe_strings([*existing.aliases, *entity.aliases])
        existing.source_urls = dedupe_source_urls([*existing.source_urls, *entity.source_urls])
    return list(merged.values())


def _source_backed_claims(claims: list[Claim]) -> list[Claim]:
    result: list[Claim] = []
    seen: set[tuple[str, str, tuple[str, ...]]] = set()
    for claim in claims:
        urls = dedupe_source_urls(claim.source_urls)
        if not urls:
            continue
        claim.source_urls = urls
        key = (claim.text, claim.subject, tuple(normalize_source_url(url) for url in urls))
        if key in seen:
            continue
        seen.add(key)
        result.append(claim)
    return result


def _finding_summary(source: Source) -> str:
    content = source.content.strip()
    if content:
        return f"{source.title}: {content}"
    return f"{source.title}: source found at {source.url}"


def _write_report(reports_path: Path, output: ResearchOutput) -> Path:
    reports_path.mkdir(parents=True, exist_ok=True)
    path = _available_path(reports_path, _slugify(output.metadata.topic) + ".md")
    path.write_text(render_report(output), encoding="utf-8")
    return path


def render_report(output: ResearchOutput) -> str:
    frontmatter = yaml.safe_dump(
        {
            "topic": output.metadata.topic,
            "created_at": output.metadata.created_at.isoformat(),
            "model": output.metadata.model,
            "search_provider": output.metadata.search_provider,
        },
        sort_keys=False,
    ).strip()
    lines = [
        "---",
        frontmatter,
        "---",
        "",
        f"# Research: {output.metadata.topic}",
        "",
        "## Summary",
        output.summary or "No summary generated.",
        "",
        "## Findings",
        *_bullets((finding.summary, dedupe_source_urls(finding.source_urls)) for finding in output.findings),
        "",
        "## Entities",
        *_bullets((entity.name, dedupe_source_urls(entity.source_urls)) for entity in output.entities),
        "",
        "## Claims",
        *_bullets((claim.text, dedupe_source_urls(claim.source_urls)) for claim in output.claims),
        "",
        "## Contradictions",
        *_bullets((item.summary, dedupe_source_urls(item.source_urls)) for item in output.contradictions),
        "",
        "## Sources",
        *_source_lines(dedupe_sources(output.sources)),
        "",
        "## Autowiki Sync Metadata",
        "```yaml",
        _render_sync_metadata(output),
        "```",
    ]
    if output.errors:
        lines.extend(["", "## Errors", *_plain_bullets(output.errors)])
    return "\n".join(lines).rstrip() + "\n"


def _render_sync_metadata(output: ResearchOutput) -> str:
    return yaml.safe_dump(
        {
            "entities": [_sync_entity_dict(entity) for entity in output.entities],
            "claims": [_sync_claim_dict(claim) for claim in output.claims],
        },
        sort_keys=False,
    ).strip()


def _sync_entity_dict(entity: EntityMention) -> dict[str, object]:
    entity.source_urls = dedupe_source_urls(entity.source_urls)
    data = entity.model_dump(mode="json")
    data["name"] = _single_line(str(data.get("name", "")))
    data["aliases"] = [_single_line(alias) for alias in data.get("aliases", [])]
    return data


def _sync_claim_dict(claim: Claim) -> dict[str, object]:
    claim.source_urls = dedupe_source_urls(claim.source_urls)
    data = claim.model_dump(mode="json")
    data["text"] = _single_line(str(data.get("text", "")))
    data["subject"] = _single_line(str(data.get("subject", "")))
    return data


def parse_report(markdown: str) -> ResearchOutput:
    """Parse a rendered research report into structured sync input.

    The parser intentionally accepts only the predictable MVP report shape so
    sync can fail early with actionable errors when a report was hand-edited or
    generated by another tool.
    """

    frontmatter, body = _split_frontmatter(markdown)
    metadata_data = yaml.safe_load(frontmatter) or {}
    if not isinstance(metadata_data, dict):
        raise ReportParseError("report frontmatter must be a YAML mapping")
    for key in ("topic", "created_at", "model", "search_provider"):
        if key not in metadata_data:
            raise ReportParseError(f"report frontmatter missing required key: {key}")

    sections = _report_sections(body)
    required = ["Summary", "Findings", "Entities", "Claims", "Contradictions", "Sources"]
    missing = [name for name in required if name not in sections]
    if missing:
        raise ReportParseError(f"report missing required section(s): {', '.join(missing)}")

    try:
        metadata = ReportMetadata.model_validate(metadata_data)
    except Exception as exc:
        raise ReportParseError(f"report frontmatter is invalid: {exc}") from exc

    sync_metadata = _parse_sync_metadata(
        sections.get("Autowiki Sync Metadata", sections.get("DeepWiki Sync Metadata", ""))
    )
    entities = [EntityMention(name=text, source_urls=dedupe_source_urls(urls)) for text, urls in _parse_bullets(sections["Entities"])]
    claims = [Claim(text=text, source_urls=dedupe_source_urls(urls)) for text, urls in _parse_bullets(sections["Claims"])]
    if sync_metadata is not None:
        entities = sync_metadata.entities
        claims = sync_metadata.claims

    return ResearchOutput(
        metadata=metadata,
        summary=sections["Summary"].strip(),
        findings=[Finding(summary=text, source_urls=urls) for text, urls in _parse_bullets(sections["Findings"])],
        entities=entities,
        claims=claims,
        contradictions=[
            Contradiction(summary=text, source_urls=urls)
            for text, urls in _parse_bullets(sections["Contradictions"])
        ],
        sources=_parse_sources(sections["Sources"]),
        errors=[text for text, _ in _parse_bullets(sections.get("Errors", ""))],
    )


def _parse_sync_metadata(section: str) -> ResearchCuration | None:
    if not section.strip():
        return None
    match = re.fullmatch(r"```(?:yaml|yml)?\n(?P<body>.*)\n```", section.strip(), flags=re.DOTALL)
    if match is None:
        raise ReportParseError("Autowiki Sync Metadata must be a fenced yaml block")
    try:
        data = yaml.safe_load(match.group("body")) or {}
    except Exception as exc:
        raise ReportParseError(f"Autowiki Sync Metadata is invalid: {exc}") from exc
    if not isinstance(data, dict):
        raise ReportParseError("Autowiki Sync Metadata must contain a YAML mapping")
    try:
        return ResearchCuration.model_validate(data)
    except Exception as exc:
        raise ReportParseError(f"Autowiki Sync Metadata is invalid: {exc}") from exc


def parse_report_file(path: Path) -> ResearchOutput:
    """Read and parse a markdown research report from disk."""

    try:
        return parse_report(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ReportParseError(f"could not read report {path}: {exc}") from exc


def _split_frontmatter(markdown: str) -> tuple[str, str]:
    if not markdown.startswith("---\n"):
        raise ReportParseError("report must start with YAML frontmatter delimited by ---")
    try:
        frontmatter, body = markdown[4:].split("\n---\n", 1)
    except ValueError as exc:
        raise ReportParseError("report frontmatter must end with a --- delimiter") from exc
    return frontmatter, body


def _report_sections(body: str) -> dict[str, str]:
    matches = list(re.finditer(r"^## (?P<name>[^\n]+)\s*$", body, flags=re.MULTILINE))
    if not matches:
        raise ReportParseError("report body must contain level-2 sections")

    sections: dict[str, str] = {}
    for index, match in enumerate(matches):
        name = match.group("name").strip()
        if name in sections:
            raise ReportParseError(f"duplicate section: {name}")
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(body)
        sections[name] = body[start:end].strip()
    return sections


def _parse_bullets(section: str) -> list[tuple[str, list[str]]]:
    rows: list[tuple[str, list[str]]] = []
    for line in section.splitlines():
        stripped = line.strip()
        if not stripped or stripped == "- None":
            continue
        if not stripped.startswith("- "):
            raise ReportParseError(f"expected bullet item, got: {stripped}")
        text, urls = _extract_links(stripped[2:])
        rows.append((text.strip(), urls))
    return rows


def _parse_sources(section: str) -> list[Source]:
    sources: list[Source] = []
    for line in section.splitlines():
        stripped = line.strip()
        if not stripped or stripped == "- None":
            continue
        if not stripped.startswith("- "):
            raise ReportParseError(f"expected source bullet item, got: {stripped}")
        link = _parse_markdown_link(stripped[2:].strip())
        if link is None:
            raise ReportParseError(f"source item must be a markdown link: {stripped[2:].strip()}")
        title, url = link
        if not normalize_source_url(url):
            raise ReportParseError(f"source URL is invalid: {url}")
        sources.append(Source(title=title, url=url))
    return dedupe_sources(sources)


def _parse_markdown_link(value: str) -> tuple[str, str] | None:
    links = _markdown_links(value)
    if len(links) != 1:
        return None
    start, end, title, url = links[0]
    if start != 0 or end != len(value):
        return None
    return title, url


def _markdown_links(value: str) -> list[tuple[int, int, str, str]]:
    links: list[tuple[int, int, str, str]] = []
    index = 0
    while index < len(value):
        if value[index] != "[" or _is_escaped(value, index):
            index += 1
            continue

        label_end = _find_unescaped(value, "]", index + 1)
        if label_end is None or label_end + 1 >= len(value) or value[label_end + 1] != "(":
            index += 1
            continue

        url_end = _find_unescaped(value, ")", label_end + 2)
        if url_end is None:
            index += 1
            continue

        title = _unescape_link_text(value[index + 1 : label_end])
        url = unquote(value[label_end + 2 : url_end])
        links.append((index, url_end + 1, title, url))
        index = url_end + 1
    return links


def _find_unescaped(value: str, char: str, start: int) -> int | None:
    for index in range(start, len(value)):
        if value[index] == char and not _is_escaped(value, index):
            return index
    return None


def _is_escaped(value: str, index: int) -> bool:
    backslashes = 0
    cursor = index - 1
    while cursor >= 0 and value[cursor] == "\\":
        backslashes += 1
        cursor -= 1
    return backslashes % 2 == 1


def _unescape_link_text(value: str) -> str:
    output = []
    escaped = False
    for char in value:
        if escaped:
            output.append(char)
            escaped = False
        elif char == "\\":
            escaped = True
        else:
            output.append(char)
    if escaped:
        output.append("\\")
    return "".join(output)


def _extract_links(value: str) -> tuple[str, list[str]]:
    links = _markdown_links(value)
    urls = dedupe_source_urls([url for _, _, _, url in links])
    text = value
    for start, end, _, _ in reversed(links):
        text = f"{text[:start].rstrip()} {text[end:].lstrip()}"
    return _unescape_link_text(text.strip()), urls


def _with_urls(text: str, urls: list[str]) -> str:
    if not urls:
        return text
    return f"{text} Sources: {', '.join(urls)}"


def _numbered(items: list[str]) -> list[str]:
    return [f"{index + 1}. {item}" for index, item in enumerate(items)] or ["None"]


def _single_line(value: str) -> str:
    return " ".join(value.split())


def _escape_link_text(value: str) -> str:
    return _single_line(value).replace("\\", "\\\\").replace("[", "\\[").replace("]", "\\]")


def _escape_link_url(value: str) -> str:
    return quote(_single_line(value), safe="%/:?#[]@!$&'*,;=+~")


def _bullets(items: Iterable[tuple[str, list[str]]]) -> list[str]:
    rows = []
    for text, urls in items:
        suffix = "" if not urls else " " + " ".join(f"[{index + 1}]({_escape_link_url(url)})" for index, url in enumerate(urls))
        rows.append(f"- {_escape_link_text(text)}{suffix}")
    return rows or ["- None"]


def _plain_bullets(items: list[str]) -> list[str]:
    return [f"- {_escape_link_text(item)}" for item in items] or ["- None"]


def _source_lines(sources: list[Source]) -> list[str]:
    return [f"- [{_escape_link_text(source.title)}]({_escape_link_url(str(source.url))})" for source in sources] or ["- None"]


def _slugify(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")
    return slug or "research-report"


def _available_path(directory: Path, filename: str) -> Path:
    stem = Path(filename).stem
    suffix = Path(filename).suffix
    candidate = directory / filename
    counter = 2
    while candidate.exists():
        candidate = directory / f"{stem}-{counter}{suffix}"
        counter += 1
    return candidate

