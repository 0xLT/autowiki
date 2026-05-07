from __future__ import annotations

from datetime import datetime, timezone
from typing import Annotated, Any, TypedDict, TypeVar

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
    return items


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


def state_to_research_output(state: ResearchGraphState) -> ResearchOutput:
    """Serialize graph state into the structured report writer input."""

    topic = state.get("topic", "")
    metadata = state.get("metadata") or ReportMetadata(topic=topic)
    return ResearchOutput(
        metadata=metadata,
        summary=state.get("summary", ""),
        sources=state.get("sources", []),
        findings=state.get("findings", []),
        entities=state.get("curated_entities") or state.get("entities", []),
        claims=state.get("curated_claims") or state.get("claims", []),
        contradictions=state.get("contradictions", []),
        errors=state.get("errors", []),
    )
