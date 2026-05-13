from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Annotated, Any, TypedDict, TypeVar
from urllib.parse import urlsplit, urlunsplit

from pydantic import BaseModel, ConfigDict, Field, HttpUrl


T = TypeVar("T")


def append_items(left: list[T] | None, right: list[T] | T | None) -> list[T]:
    """LangGraph reducer that appends node outputs without mutating input state."""

    items = list(left or [])
    if right is None:
        return items
    if isinstance(right, list):
        items.extend(right)
    else:
        items.append(right)
    return _dedupe_graph_items(items)


def _dedupe_graph_items(items: list[T]) -> list[T]:
    seen: set[tuple[object, ...]] = set()
    result: list[T] = []
    for item in items:
        key = _graph_item_key(item)
        if key in seen:
            continue
        seen.add(key)
        result.append(item)
    return result


def _graph_item_key(item: object) -> tuple[object, ...]:
    class_name = type(item).__name__
    if class_name == "Source":
        return (class_name, normalize_source_url(str(getattr(item, "url", ""))))
    if class_name == "Finding":
        return (class_name, getattr(item, "summary", ""), tuple(normalize_source_url(url) for url in getattr(item, "source_urls", [])))
    if class_name == "EntityMention":
        return (
            class_name,
            normalize_text(str(getattr(item, "name", ""))),
            tuple(getattr(item, "aliases", [])),
            tuple(normalize_source_url(url) for url in getattr(item, "source_urls", [])),
        )
    if class_name == "Claim":
        return (
            class_name,
            getattr(item, "text", ""),
            getattr(item, "subject", ""),
            tuple(normalize_source_url(url) for url in getattr(item, "source_urls", [])),
        )
    if class_name == "Contradiction":
        return (class_name, getattr(item, "summary", ""), tuple(normalize_source_url(url) for url in getattr(item, "source_urls", [])))
    return (class_name, repr(item))



def normalize_source_url(url: str) -> str:
    """Return a stable comparison key for source URLs, or an empty string when invalid."""

    value = str(url).strip()
    if not value:
        return ""
    parts = urlsplit(value)
    if parts.scheme.lower() not in {"http", "https"} or not parts.netloc:
        return ""
    hostname = parts.hostname or ""
    if not hostname or "." not in hostname:
        return ""
    netloc = hostname.lower()
    if parts.port and not ((parts.scheme.lower() == "http" and parts.port == 80) or (parts.scheme.lower() == "https" and parts.port == 443)):
        netloc = f"{netloc}:{parts.port}"
    path = parts.path or "/"
    if path != "/":
        path = path.rstrip("/")
    return urlunsplit((parts.scheme.lower(), netloc, path, parts.query, ""))


def dedupe_source_urls(urls: list[str]) -> list[str]:
    """Keep one display URL per normalized valid source URL."""

    seen: set[str] = set()
    result: list[str] = []
    for url in urls:
        key = normalize_source_url(str(url))
        if not key or key in seen:
            continue
        seen.add(key)
        result.append(str(url).strip())
    return result


def dedupe_sources(sources: list["Source"]) -> list["Source"]:
    """Keep one source entry per normalized valid source URL."""

    seen: set[str] = set()
    result: list[Source] = []
    for source in sources:
        key = normalize_source_url(str(source.url))
        if not key or key in seen:
            continue
        seen.add(key)
        result.append(source)
    return result

class Source(BaseModel):
    """Normalized source used by search, graph state, and reports."""

    title: str
    url: HttpUrl | str
    content: str = ""
    raw: dict[str, Any] = Field(default_factory=dict)


class Finding(BaseModel):
    """A sourced research finding ready for synthesis."""

    summary: str
    source_urls: list[str] = Field(default_factory=list)
    confidence: str = "unknown"


class EntityMention(BaseModel):
    """An entity detected during research."""

    name: str
    kind: str = "unknown"
    aliases: list[str] = Field(default_factory=list)
    source_urls: list[str] = Field(default_factory=list)


class Claim(BaseModel):
    """A claim that can be routed to a wiki page."""

    text: str
    subject: str = ""
    source_urls: list[str] = Field(default_factory=list)


class Contradiction(BaseModel):
    """A possible conflict between claims or sources."""

    summary: str
    claim_indices: list[int] = Field(default_factory=list)
    source_urls: list[str] = Field(default_factory=list)


class ReportMetadata(BaseModel):
    """Metadata written with a structured research report."""

    topic: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    model: str = ""
    search_provider: str = ""


class ResearchOutput(BaseModel):
    """Structured output passed from the research graph to the report writer."""

    model_config = ConfigDict(json_encoders={datetime: lambda value: value.isoformat()})

    metadata: ReportMetadata
    summary: str = ""
    sources: list[Source] = Field(default_factory=list)
    findings: list[Finding] = Field(default_factory=list)
    entities: list[EntityMention] = Field(default_factory=list)
    claims: list[Claim] = Field(default_factory=list)
    contradictions: list[Contradiction] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)

    def to_report_dict(self) -> dict[str, Any]:
        """Return JSON-safe data for the markdown report writer."""

        return self.model_dump(mode="json")


class ResearchGraphState(TypedDict, total=False):
    """Typed LangGraph state for the MVP research graph."""

    topic: str
    metadata: ReportMetadata
    summary: str
    sources: Annotated[list[Source], append_items]
    findings: Annotated[list[Finding], append_items]
    entities: Annotated[list[EntityMention], append_items]
    claims: Annotated[list[Claim], append_items]
    curated_entities: list[EntityMention]
    curated_claims: list[Claim]
    contradictions: Annotated[list[Contradiction], append_items]
    errors: Annotated[list[str], append_items]


def empty_research_state(
    topic: str,
    *,
    model: str = "",
    search_provider: str = "",
) -> ResearchGraphState:
    """Create an initialized research graph state."""

    return {
        "topic": topic,
        "metadata": ReportMetadata(topic=topic, model=model, search_provider=search_provider),
        "summary": "",
        "sources": [],
        "findings": [],
        "entities": [],
        "claims": [],
        "contradictions": [],
        "errors": [],
    }


def normalize_text(value: str) -> str:
    """Normalize a string to lowercase alphanumeric words for comparison."""
    return " ".join(re.sub(r"[^a-z0-9]+", " ", value.lower()).split())


def _dedupe_strings(values: list[str]) -> list[str]:
    return list(dict.fromkeys(value for value in values if value))


def _contains_normalized_phrase(normalized_text: str, normalized_phrase: str) -> bool:
    if len(normalized_phrase) < 3:
        return False
    return re.search(rf"(?<!\S){re.escape(normalized_phrase)}(?!\S)", normalized_text) is not None


def _sources_for_urls(urls: list[str], sources_by_url: dict[str, "Source"]) -> list["Source"]:
    seen: set[str] = set()
    sources: list[Source] = []
    for url in urls:
        key = normalize_source_url(url)
        if not key or key in seen:
            continue
        seen.add(key)
        sources.append(sources_by_url.get(key) or Source(title=url, url=url))
    return sources


def state_to_research_output(state: ResearchGraphState) -> ResearchOutput:
    """Serialize graph state into the structured report writer input."""

    topic = state.get("topic", "")
    metadata = state.get("metadata") or ReportMetadata(topic=topic)
    return ResearchOutput(
        metadata=metadata,
        summary=state.get("summary", ""),
        sources=dedupe_sources(state.get("sources", [])),
        findings=state.get("findings", []),
        entities=state.get("curated_entities") or state.get("entities", []),
        claims=state.get("curated_claims") or state.get("claims", []),
        contradictions=state.get("contradictions", []),
        errors=state.get("errors", []),
    )

