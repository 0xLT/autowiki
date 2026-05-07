from __future__ import annotations

import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path

import yaml

from deepwiki.models import Claim, EntityMention, Source
from deepwiki.research import ResearchOutput


class WikiParseError(ValueError):
    """Raised when local wiki files do not follow the DeepWiki schema."""


@dataclass(frozen=True)
class WikiPage:
    path: Path
    title: str
    aliases: tuple[str, ...] = ()


@dataclass(frozen=True)
class EntityRouteCandidate:
    entity: EntityMention
    reason: str = "no matching wiki page"


@dataclass(frozen=True)
class EntityMatch:
    entity: EntityMention
    page: WikiPage
    match_kind: str
    matched_text: str


@dataclass(frozen=True)
class PageRoute:
    page: WikiPage
    matches: tuple[EntityMatch, ...] = ()
    claims: tuple[Claim, ...] = ()
    sources: tuple[Source, ...] = ()


@dataclass(frozen=True)
class WikiRoutePlan:
    touched_pages: tuple[PageRoute, ...] = ()
    unmatched_entities: tuple[EntityRouteCandidate, ...] = ()


_INDEX_LINK_RE = re.compile(
    r"^-\s+\[(?P<title>[^\]]+)\]\((?P<path>[^)]+)\)(?P<aliases>.*)$",
    re.IGNORECASE,
)


def parse_wiki(wiki_path: Path) -> list[WikiPage]:
    """Parse Index.md and existing markdown wiki pages."""

    if not wiki_path.is_dir():
        raise WikiParseError(f"wiki path is not a directory: {wiki_path}")

    wiki_root = wiki_path.resolve()
    pages: dict[Path, WikiPage] = {}
    index_path = wiki_path / "Index.md"
    if index_path.exists():
        for page in parse_index(index_path, wiki_root=wiki_root):
            pages[page.path] = page

    for path in sorted(wiki_path.rglob("*.md")):
        if path.name in {"Index.md", "SCHEMA.md", "Log.md"}:
            continue
        page = parse_page(path, wiki_root=wiki_root)
        existing = pages.get(page.path)
        if existing is not None:
            aliases = tuple(dict.fromkeys((*existing.aliases, *page.aliases)))
            title = page.title if page.title != page.path.stem else existing.title
            page = WikiPage(path=page.path, title=title, aliases=aliases)
        pages[page.path] = page

    return list(pages.values())


def parse_index(path: Path, *, wiki_root: Path | None = None) -> list[WikiPage]:
    """Parse Index.md page links and optional aliases."""

    root = (wiki_root or path.parent).resolve()
    pages: list[WikiPage] = []
    for line_number, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line or not line.startswith("-"):
            continue
        match = _INDEX_LINK_RE.match(line)
        if match is None:
            raise WikiParseError(f"malformed Index.md entry at line {line_number}: {raw_line}")
        rel_path = Path(match.group("path"))
        if rel_path.is_absolute() or ".." in rel_path.parts:
            raise WikiParseError(f"Index.md entry must use a relative page path at line {line_number}")
        aliases = _parse_aliases(match.group("aliases") or "")
        page_path = _resolve_wiki_page_path(path.parent / rel_path, root)
        pages.append(WikiPage(path=page_path, title=match.group("title").strip(), aliases=aliases))
    return pages


def parse_page(path: Path, *, wiki_root: Path | None = None) -> WikiPage:
    """Parse one wiki page frontmatter for title and aliases."""

    root = (wiki_root or path.parent).resolve()
    resolved_path = _resolve_wiki_page_path(path, root)
    text = path.read_text(encoding="utf-8")
    frontmatter: dict[str, object] = {}
    body = text
    if text.startswith("---\n"):
        try:
            raw_frontmatter, body = text[4:].split("\n---\n", 1)
        except ValueError as exc:
            raise WikiParseError(f"page frontmatter must end with ---: {path}") from exc
        data = yaml.safe_load(raw_frontmatter) or {}
        if not isinstance(data, dict):
            raise WikiParseError(f"page frontmatter must be a YAML mapping: {path}")
        frontmatter = data

    title_value = frontmatter.get("title")
    if title_value is not None and not isinstance(title_value, str):
        raise WikiParseError(f"page frontmatter title must be a string: {path}")
    aliases_value = frontmatter.get("aliases", [])
    if aliases_value is None:
        aliases_value = []
    if not isinstance(aliases_value, list) or not all(isinstance(item, str) for item in aliases_value):
        raise WikiParseError(f"page frontmatter aliases must be a list of strings: {path}")

    return WikiPage(
        path=resolved_path,
        title=(title_value or _heading_title(body) or path.stem).strip(),
        aliases=tuple(alias.strip() for alias in aliases_value if alias.strip()),
    )


def route_report_to_wiki(report: ResearchOutput, wiki_path: Path, *, fuzzy_threshold: float = 0.86) -> WikiRoutePlan:
    """Return a conservative dry-run route plan for report entities and claims."""

    pages = parse_wiki(wiki_path)
    matches: list[EntityMatch] = []
    unmatched: list[EntityRouteCandidate] = []

    for entity in report.entities:
        match = match_entity(entity, pages, fuzzy_threshold=fuzzy_threshold)
        if match is None:
            unmatched.append(EntityRouteCandidate(entity=entity))
        else:
            matches.append(match)

    routes: dict[Path, _MutableRoute] = {}
    for match in matches:
        routes.setdefault(match.page.path, _MutableRoute(page=match.page)).matches.append(match)

    for claim in report.claims:
        page = _page_for_claim(claim, matches, pages, fuzzy_threshold)
        if page is not None:
            routes.setdefault(page.path, _MutableRoute(page=page)).claims.append(claim)

    sources_by_url = {str(source.url): source for source in report.sources}
    for route in routes.values():
        urls: list[str] = []
        for match in route.matches:
            urls.extend(match.entity.source_urls)
        for claim in route.claims:
            urls.extend(claim.source_urls)
        route.sources.extend(_sources_for_urls(urls, sources_by_url))

    return WikiRoutePlan(
        touched_pages=tuple(
            PageRoute(
                page=route.page,
                matches=tuple(route.matches),
                claims=tuple(route.claims),
                sources=tuple(route.sources),
            )
            for route in sorted(routes.values(), key=lambda item: item.page.path.as_posix())
        ),
        unmatched_entities=tuple(_dedupe_unmatched_entities(unmatched)),
    )


def _dedupe_unmatched_entities(candidates: list[EntityRouteCandidate]) -> list[EntityRouteCandidate]:
    merged: dict[str, EntityRouteCandidate] = {}
    for candidate in candidates:
        key = normalize_title(candidate.entity.name)
        if not key:
            continue
        existing = merged.get(key)
        if existing is None:
            merged[key] = candidate
            continue
        existing.entity.aliases = _dedupe_strings([*existing.entity.aliases, *candidate.entity.aliases])
        existing.entity.source_urls = _dedupe_strings([*existing.entity.source_urls, *candidate.entity.source_urls])
    return list(merged.values())


def _dedupe_strings(values: list[str]) -> list[str]:
    return list(dict.fromkeys(value for value in values if value))


def match_entity(
    entity: EntityMention,
    pages: list[WikiPage],
    *,
    fuzzy_threshold: float = 0.86,
) -> EntityMatch | None:
    """Match an entity to an existing page without creating pages."""

    names = [entity.name, *entity.aliases]
    exact_matches: list[tuple[WikiPage, str]] = []
    for name in names:
        for page in pages:
            for candidate in (page.title, *page.aliases):
                if name == candidate:
                    exact_matches.append((page, candidate))
    exact_match = _single_page_match(exact_matches)
    if exact_match is not None:
        return EntityMatch(entity=entity, page=exact_match[0], match_kind="exact", matched_text=exact_match[1])
    if _has_ambiguous_pages(exact_matches):
        return None

    normalized_matches: list[tuple[WikiPage, str]] = []
    for name in names:
        normalized_name = normalize_title(name)
        if not normalized_name:
            continue
        for page in pages:
            for candidate in (page.title, *page.aliases):
                if normalized_name == normalize_title(candidate):
                    normalized_matches.append((page, candidate))
    normalized_match = _single_page_match(normalized_matches)
    if normalized_match is not None:
        return EntityMatch(
            entity=entity, page=normalized_match[0], match_kind="normalized", matched_text=normalized_match[1]
        )
    if _has_ambiguous_pages(normalized_matches):
        return None

    fuzzy_matches: list[tuple[float, WikiPage, str]] = []
    for name in names:
        normalized_name = normalize_title(name)
        if len(normalized_name) < 5:
            continue
        for page in pages:
            for candidate in (page.title, *page.aliases):
                normalized_candidate = normalize_title(candidate)
                if abs(len(normalized_name) - len(normalized_candidate)) > 6:
                    continue
                score = SequenceMatcher(None, normalized_name, normalized_candidate).ratio()
                if score >= fuzzy_threshold:
                    fuzzy_matches.append((score, page, candidate))
    if not fuzzy_matches:
        return None
    best_score = max(score for score, _page, _candidate in fuzzy_matches)
    best_matches = [(page, candidate) for score, page, candidate in fuzzy_matches if score == best_score]
    fuzzy_match = _single_page_match(best_matches)
    if fuzzy_match is None:
        return None
    return EntityMatch(entity=entity, page=fuzzy_match[0], match_kind="fuzzy", matched_text=fuzzy_match[1])


def normalize_title(value: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", value.lower()).split())


@dataclass
class _MutableRoute:
    page: WikiPage
    matches: list[EntityMatch] = field(default_factory=list)
    claims: list[Claim] = field(default_factory=list)
    sources: list[Source] = field(default_factory=list)


def _resolve_wiki_page_path(path: Path, wiki_root: Path) -> Path:
    resolved_path = path.resolve()
    if not resolved_path.is_relative_to(wiki_root):
        raise WikiParseError(f"page path resolves outside wiki root: {path}")
    return resolved_path


def _single_page_match(matches: list[tuple[WikiPage, str]]) -> tuple[WikiPage, str] | None:
    if not matches or _has_ambiguous_pages(matches):
        return None
    return matches[0]


def _has_ambiguous_pages(matches: list[tuple[WikiPage, str]]) -> bool:
    return len({page.path for page, _candidate in matches}) > 1


def _parse_aliases(value: str) -> tuple[str, ...]:
    value = value.strip()
    if value.startswith("(") and value.endswith(")"):
        value = value[1:-1].strip()
    match = re.search(r"(?:^|[-–—:]\s*)aliases?:\s*(?P<aliases>.*)$", value, flags=re.IGNORECASE)
    if match is None:
        return ()
    value = match.group("aliases").strip()
    if not value:
        return ()
    return tuple(alias.strip() for alias in value.split(",") if alias.strip())


def _heading_title(body: str) -> str | None:
    match = re.search(r"^#\s+(.+?)\s*$", body, flags=re.MULTILINE)
    return match.group(1).strip() if match else None


def _page_for_claim(
    claim: Claim,
    matches: list[EntityMatch],
    pages: list[WikiPage],
    fuzzy_threshold: float,
) -> WikiPage | None:
    subject = claim.subject.strip()
    if subject:
        subject_entity = EntityMention(name=subject, source_urls=claim.source_urls)
        match = match_entity(subject_entity, pages, fuzzy_threshold=fuzzy_threshold)
        if match is not None:
            return match.page

    normalized_claim = normalize_title(claim.text)
    for match in matches:
        names = [match.entity.name, *match.entity.aliases, match.page.title, *match.page.aliases]
        if any(_contains_normalized_phrase(normalized_claim, normalize_title(name)) for name in names):
            return match.page
    return None


def _contains_normalized_phrase(normalized_text: str, normalized_phrase: str) -> bool:
    if len(normalized_phrase) < 3:
        return False
    return re.search(rf"(?<!\S){re.escape(normalized_phrase)}(?!\S)", normalized_text) is not None


def _sources_for_urls(urls: list[str], sources_by_url: dict[str, Source]) -> list[Source]:
    seen: set[str] = set()
    sources: list[Source] = []
    for url in urls:
        if url in seen:
            continue
        seen.add(url)
        source = sources_by_url.get(url) or Source(title=url, url=url)
        sources.append(source)
    return sources
