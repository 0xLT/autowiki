from __future__ import annotations

import hashlib
import os
import re
import sys
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TypedDict

import yaml
from langgraph.graph import END, StateGraph

from autowiki.models import (
    Claim,
    EntityMention,
    ResearchOutput,
    Source,
    dedupe_source_urls,
    _contains_normalized_phrase,
    _dedupe_strings,
    _sources_for_urls,
    normalize_source_url,
    normalize_text,
)
from autowiki.research import ReportParseError, _markdown_links, parse_report_file
from autowiki.wiki import PageRoute, WikiParseError, WikiRoutePlan, parse_page, route_report_to_wiki


class SyncError(RuntimeError):
    """Raised when a report cannot be safely synced into the wiki."""


@dataclass(frozen=True)
class PageChange:
    path: Path
    before: str
    after: str
    claims: tuple[Claim, ...] = ()
    sources: tuple[Source, ...] = ()
    is_new: bool = False


@dataclass(frozen=True)
class SyncPreview:
    route_plan: WikiRoutePlan
    page_changes: tuple[PageChange, ...] = ()


@dataclass(frozen=True)
class SyncResult:
    report_path: Path
    wiki_path: Path
    apply: bool
    preview: SyncPreview
    applied_paths: tuple[Path, ...] = ()
    errors: tuple[str, ...] = ()


class SyncGraphState(TypedDict, total=False):
    report_path: Path
    wiki_path: Path
    apply: bool
    allow_new_pages: bool
    report: ResearchOutput
    route_plan: WikiRoutePlan
    page_changes: list[PageChange]
    applied_paths: list[Path]
    errors: list[str]


def compile_sync_graph() -> Any:
    """Compile the safety-first report-to-wiki sync graph."""

    graph = StateGraph(SyncGraphState)
    graph.add_node("parse_report", _safe_node(_parse_report_node))
    graph.add_node("route_entities", _safe_node(_route_entities_node))
    graph.add_node("rewrite_pages", _safe_node(_rewrite_pages_node))
    graph.add_node("validate", _safe_node(_validate_node))
    graph.add_node("validate_current_files", _safe_node(_validate_current_files_node))
    graph.add_node("apply", _safe_node(_apply_node))
    graph.set_entry_point("parse_report")
    graph.add_edge("parse_report", "route_entities")
    graph.add_edge("route_entities", "rewrite_pages")
    graph.add_edge("rewrite_pages", "validate")
    graph.add_edge("validate", "validate_current_files")
    graph.add_edge("validate_current_files", "apply")
    graph.add_edge("apply", END)
    return graph.compile()


_SYNC_GRAPH: Any = None


def _get_sync_graph() -> Any:
    global _SYNC_GRAPH
    if _SYNC_GRAPH is None:
        _SYNC_GRAPH = compile_sync_graph()
    return _SYNC_GRAPH


def run_sync(report_path: Path, wiki_path: Path, *, apply: bool = False, allow_new_pages: bool = False) -> SyncResult:
    """Preview or apply a structured research report to a local wiki."""

    state = _get_sync_graph().invoke(
        {
            "report_path": report_path,
            "wiki_path": wiki_path,
            "apply": apply,
            "allow_new_pages": allow_new_pages,
            "page_changes": [],
            "applied_paths": [],
            "errors": [],
        }
    )
    errors = tuple(state.get("errors", []))
    if errors:
        raise SyncError("; ".join(errors))
    route_plan = state.get("route_plan") or WikiRoutePlan()
    page_changes = tuple(state.get("page_changes", []))
    return SyncResult(
        report_path=report_path,
        wiki_path=wiki_path,
        apply=apply,
        preview=SyncPreview(route_plan=route_plan, page_changes=page_changes),
        applied_paths=tuple(state.get("applied_paths", [])),
        errors=errors,
    )


def render_sync_result(result: SyncResult) -> str:
    """Render a terminal-friendly dry-run/apply summary."""

    lines = [f"mode: {'apply' if result.apply else 'dry-run'}"]
    lines.append(f"touched pages: {len(result.preview.route_plan.touched_pages)}")
    for route in result.preview.route_plan.touched_pages:
        rel_path = _display_path(route.page.path, result.wiki_path)
        lines.append(f"- {rel_path}")
        if route.claims:
            lines.append("  claims:")
            lines.extend(f"  {_claim_line(claim)}" for claim in route.claims)
        if route.sources:
            lines.append("  sources:")
            lines.extend(f"  - {source.title}: {source.url}" for source in route.sources)
    lines.append(f"new entity candidates: {len(result.preview.route_plan.unmatched_entities)}")
    for candidate in result.preview.route_plan.unmatched_entities:
        lines.append(f"- {candidate.entity.name} ({candidate.reason})")
    if result.apply:
        lines.append(f"applied files: {len(result.applied_paths)}")
        lines.extend(f"- {_display_path(path, result.wiki_path)}" for path in result.applied_paths)
    else:
        lines.append("no files modified")
    return "\n".join(lines)


def _safe_node(node: Any) -> Any:
    def wrapped(state: SyncGraphState) -> SyncGraphState:
        if state.get("errors"):
            return {}
        try:
            return node(state)
        except (OSError, ReportParseError, WikiParseError, SyncError, ValueError) as exc:
            return {"errors": [str(exc)]}

    return wrapped


def _parse_report_node(state: SyncGraphState) -> SyncGraphState:
    report = parse_report_file(state["report_path"])
    _validate_report_sources(report)
    return {"report": report}


def _validate_report_sources(report: ResearchOutput) -> None:
    for claim in report.claims:
        claim.source_urls = dedupe_source_urls(claim.source_urls)
    unsourced = [claim.text for claim in report.claims if not claim.source_urls]
    if unsourced:
        raise SyncError(f"claim must include at least one valid source URL: {unsourced[0]}")


def _route_entities_node(state: SyncGraphState) -> SyncGraphState:
    return {"route_plan": route_report_to_wiki(state["report"], state["wiki_path"])}


def _rewrite_pages_node(state: SyncGraphState) -> SyncGraphState:
    changes = [_change_for_route(route) for route in state["route_plan"].touched_pages]
    if state.get("allow_new_pages"):
        changes.extend(
            _new_page_change(candidate.entity, state["wiki_path"], state["report"])
            for candidate in state["route_plan"].unmatched_entities
        )
    return {"page_changes": changes}


def _validate_node(state: SyncGraphState) -> SyncGraphState:
    wiki_root = state["wiki_path"].resolve()
    for change in state.get("page_changes", []):
        resolved_path = change.path.resolve()
        if not resolved_path.is_relative_to(wiki_root):
            raise SyncError(f"change path resolves outside wiki root: {change.path}")
        if change.is_new:
            if not state.get("allow_new_pages"):
                raise SyncError("new pages require --new-pages")
            if change.path.exists():
                raise SyncError(f"new page already exists: {change.path}")
            _parse_page_title_text(change.path, change.after, wiki_root=wiki_root)
            _require_wiki_sections(change.after, change.path)
            continue
        if not change.path.exists():
            raise SyncError(f"routed page does not exist: {change.path}")
        before_page = parse_page(change.path, wiki_root=wiki_root)
        after_title = _parse_page_title_text(change.path, change.after, wiki_root=wiki_root)
        if after_title != before_page.title:
            raise SyncError(f"unexpected page rename: {change.path}")
        _require_wiki_sections(change.after, change.path)
    return {}


def _validate_current_files_node(state: SyncGraphState) -> SyncGraphState:
    if not state.get("apply"):
        return {}
    wiki_root = state["wiki_path"].resolve()
    for change in state.get("page_changes", []):
        resolved_path = change.path.resolve()
        if not resolved_path.is_relative_to(wiki_root):
            raise SyncError(f"change path resolves outside wiki root: {change.path}")
        if change.is_new:
            if change.path.exists():
                raise SyncError(f"new page already exists: {change.path}")
            continue
        try:
            current = change.path.read_text(encoding="utf-8")
        except OSError as exc:
            raise SyncError(f"could not re-read page before apply: {change.path}: {exc}") from exc
        if current != change.before:
            raise SyncError(f"page changed since preview: {change.path}")
    return {}


def _apply_node(state: SyncGraphState) -> SyncGraphState:
    if not state.get("apply"):
        return {"applied_paths": []}
    applied: list[Path] = []
    for change in state.get("page_changes", []):
        if change.is_new:
            _atomic_create(change.path, change.after)
        else:
            _atomic_write_if_unchanged(change.path, change.after, expected_text=change.before)
        applied.append(change.path)
    index_path = _append_index_entries(state["wiki_path"], state.get("page_changes", []))
    if index_path is not None:
        applied.append(index_path)
    log_path = _append_log_entry(
        state["wiki_path"],
        report_path=state["report_path"],
        report=state["report"],
        page_changes=state.get("page_changes", []),
    )
    applied.append(log_path)
    return {"applied_paths": applied}


def _atomic_write(path: Path, text: str) -> None:
    _atomic_write_if_unchanged(path, text, expected_text=None)


def _atomic_write_if_unchanged(path: Path, text: str, *, expected_text: str | None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with _file_lock(path):
        if expected_text is not None:
            if path.exists():
                current_text = path.read_text(encoding="utf-8")
            else:
                current_text = None
            if current_text != expected_text:
                raise SyncError(f"file changed since preview: {path}")
        mode = _replacement_mode(path)
        before_stat = path.stat() if expected_text is not None and path.exists() else None
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as handle:
            temp_name = handle.name
            handle.write(text)
        try:
            os.chmod(temp_name, mode)
            if before_stat is not None:
                current_stat = path.stat()
                if (current_stat.st_ino, current_stat.st_size, current_stat.st_mtime_ns) != (
                    before_stat.st_ino,
                    before_stat.st_size,
                    before_stat.st_mtime_ns,
                ):
                    raise SyncError(f"file changed since preview: {path}")
            os.replace(temp_name, path)
        except Exception:
            Path(temp_name).unlink(missing_ok=True)
            raise


def _replacement_mode(path: Path) -> int:
    if path.exists():
        return path.stat().st_mode & 0o777
    return 0o644


def _atomic_create(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with _file_lock(path):
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
        try:
            fd = os.open(path, flags, 0o644)
        except FileExistsError as exc:
            raise SyncError(f"new page already exists: {path}") from exc
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)


@contextmanager
def _file_lock(path: Path):
    lock_path = _lock_path(path)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+b") as handle:
        if sys.platform == "win32":
            import msvcrt

            if lock_path.stat().st_size == 0:
                handle.write(b"\0")
                handle.flush()
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _lock_path(path: Path) -> Path:
    lock_id = hashlib.sha256(path.resolve().as_posix().encode("utf-8")).hexdigest()
    return Path(tempfile.gettempdir()) / "autowiki-locks" / f"{lock_id}.lock"


def _change_for_route(route: PageRoute) -> PageChange:
    before = route.page.path.read_text(encoding="utf-8")
    after = rewrite_page(before, claims=route.claims, sources=route.sources, path=route.page.path)
    return PageChange(path=route.page.path, before=before, after=after, claims=route.claims, sources=route.sources)


def _append_log_entry(
    wiki_path: Path,
    *,
    report_path: Path,
    report: ResearchOutput,
    page_changes: list[PageChange],
) -> Path:
    log_path = wiki_path / "Log.md"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if not log_path.exists():
        _atomic_write(log_path, "# Log\n")

    touched_pages = _dedupe_strings([_display_path(change.path, wiki_path) for change in page_changes])
    unresolved = [item.summary for item in report.contradictions]
    lines = [
        "",
        f"## Sync {datetime.now(timezone.utc).date().isoformat()}",
        f"- report: {report_path.as_posix()}",
        "- touched pages:",
        *[f"  - {path}" for path in touched_pages],
        "- unresolved contradictions:",
        *[f"  - {summary}" for summary in unresolved],
    ]
    if not touched_pages:
        lines.insert(lines.index("- unresolved contradictions:"), "  - None")
    if not unresolved:
        lines.append("  - None")
    existing_text = log_path.read_text(encoding="utf-8")
    existing = existing_text.rstrip()
    _atomic_write_if_unchanged(
        log_path,
        existing + "\n" + "\n".join(lines).lstrip("\n") + "\n",
        expected_text=existing_text,
    )
    return log_path


def rewrite_page(markdown: str, *, claims: tuple[Claim, ...], sources: tuple[Source, ...], path: Path) -> str:
    """Return page markdown with routed claims and sources appended once."""

    _require_wiki_sections(markdown, path)
    text = markdown.rstrip() + "\n"
    text = _append_to_section(text, "Claims", [_claim_line(claim) for claim in claims])
    text = _append_to_section(text, "Sources", [_source_line(source) for source in _new_sources_for_page(text, sources)])
    return text


def _new_page_change(entity: EntityMention, wiki_path: Path, report: ResearchOutput) -> PageChange:
    path = _available_page_path(wiki_path, entity.name)
    title = entity.name.strip()
    claims = tuple(_claims_for_entity(entity, report.claims))
    sources = tuple(_sources_for_entity(entity, claims, report.sources))
    frontmatter_data: dict[str, object] = {"title": title}
    if entity.aliases:
        frontmatter_data["aliases"] = entity.aliases
    frontmatter = yaml.safe_dump(frontmatter_data, sort_keys=False).strip()
    claim_lines = "\n".join(_claim_line(claim) for claim in claims)
    source_lines = "\n".join(_source_line(source) for source in sources)
    after = (
        f"---\n{frontmatter}\n---\n\n"
        f"# {title}\n\n"
        "## Summary\n\n"
        "## Claims\n"
        f"{claim_lines + chr(10) if claim_lines else ''}\n"
        "## Sources\n"
        f"{source_lines + chr(10) if source_lines else ''}"
    )
    return PageChange(path=path, before="", after=after, claims=claims, sources=sources, is_new=True)


def _append_index_entries(wiki_path: Path, page_changes: list[PageChange]) -> Path | None:
    new_changes = [change for change in page_changes if change.is_new]
    if not new_changes:
        return None

    index_path = wiki_path / "Index.md"
    if index_path.exists():
        text = index_path.read_text(encoding="utf-8")
    else:
        text = "# Index\n\n## Pages\n"

    entries: list[str] = []
    wiki_root = wiki_path.resolve()
    for change in new_changes:
        page = parse_page(change.path, wiki_root=wiki_root)
        rel_path = _display_path(change.path, wiki_path)
        if f"]({rel_path})" in text or any(f"]({rel_path})" in entry for entry in entries):
            continue
        alias_suffix = "" if not page.aliases else f" aliases: {', '.join(page.aliases)}"
        entries.append(f"- [{page.title}]({rel_path}){alias_suffix}")

    if not entries:
        return None

    index_path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write_if_unchanged(
        index_path,
        text.rstrip() + "\n" + "\n".join(entries) + "\n",
        expected_text=text if index_path.exists() else None,
    )
    return index_path


def _claims_for_entity(entity: EntityMention, claims: list[Claim]) -> list[Claim]:
    names = [entity.name, *entity.aliases]
    normalized_names = [n for name in names if (n := normalize_text(name))]
    entity_urls = set(entity.source_urls)
    matched: list[Claim] = []
    for claim in claims:
        normalized_subject = normalize_text(claim.subject)
        normalized_claim = normalize_text(claim.text)
        if normalized_subject and normalized_subject in normalized_names:
            matched.append(claim)
        elif any(_contains_normalized_phrase(normalized_claim, name) for name in normalized_names):
            matched.append(claim)
        elif entity_urls and entity_urls.intersection(claim.source_urls):
            matched.append(claim)
    return _dedupe_claims(matched)


def _sources_for_entity(entity: EntityMention, claims: tuple[Claim, ...], sources: list[Source]) -> list[Source]:
    sources_by_url = {normalize_source_url(str(source.url)): source for source in sources}
    urls = [*entity.source_urls]
    for claim in claims:
        urls.extend(claim.source_urls)
    return _sources_for_urls(urls, sources_by_url)


def _dedupe_claims(claims: list[Claim]) -> list[Claim]:
    seen: set[tuple[str, str]] = set()
    result: list[Claim] = []
    for claim in claims:
        key = (claim.text, claim.subject)
        if key in seen:
            continue
        seen.add(key)
        result.append(claim)
    return result


def _require_wiki_sections(markdown: str, path: Path) -> None:
    sections = _section_spans(markdown)
    missing = [name for name in ("Summary", "Claims", "Sources") if name not in sections]
    if missing:
        raise SyncError(f"wiki page {path} missing required section(s): {', '.join(missing)}")


def _append_to_section(markdown: str, section: str, lines: list[str]) -> str:
    if not lines:
        return markdown
    spans = _section_spans(markdown)
    start, end = spans[section]
    section_text = markdown[start:end]
    unique_lines = [line for line in lines if line not in section_text]
    if not unique_lines:
        return markdown
    body = section_text.rstrip()
    insertion = "\n".join(unique_lines)
    replacement = f"\n\n{insertion}\n" if not body else f"{body}\n{insertion}\n"
    return markdown[:start] + replacement + markdown[end:]


def _new_sources_for_page(markdown: str, sources: tuple[Source, ...]) -> list[Source]:
    existing_urls = _source_url_keys_in_section(markdown)
    result: list[Source] = []
    for source in sources:
        key = normalize_source_url(str(source.url))
        if not key or key in existing_urls:
            continue
        existing_urls.add(key)
        result.append(source)
    return result


def _source_url_keys_in_section(markdown: str) -> set[str]:
    spans = _section_spans(markdown)
    if "Sources" not in spans:
        return set()
    start, end = spans["Sources"]
    keys: set[str] = set()
    for _, _, _, url in _markdown_links(markdown[start:end]):
        key = normalize_source_url(url)
        if key:
            keys.add(key)
    return keys


def _section_spans(markdown: str) -> dict[str, tuple[int, int]]:
    matches = list(re.finditer(r"^## (?P<name>[^\n]+)\s*$", markdown, flags=re.MULTILINE))
    spans: dict[str, tuple[int, int]] = {}
    for index, match in enumerate(matches):
        name = match.group("name").strip()
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(markdown)
        spans[name] = (start, end)
    return spans


def _parse_page_title_text(path: Path, text: str, *, wiki_root: Path) -> str:
    with tempfile.TemporaryDirectory() as directory:
        temp_root = Path(directory)
        rel_path = path.resolve().relative_to(wiki_root)
        temp_path = temp_root / rel_path
        temp_path.parent.mkdir(parents=True, exist_ok=True)
        temp_path.write_text(text, encoding="utf-8")
        page = parse_page(temp_path, wiki_root=temp_root)
    return page.title


def _claim_line(claim: Claim) -> str:
    return f"- {claim.text}{_links(claim.source_urls)}"


def _source_line(source: Source) -> str:
    return f"- [{source.title}]({source.url})"


def _links(urls: list[str]) -> str:
    urls = dedupe_source_urls(urls)
    if not urls:
        return ""
    return " " + " ".join(f"[{index + 1}]({url})" for index, url in enumerate(urls))


def _display_path(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _available_page_path(wiki_path: Path, title: str) -> Path:
    stem = re.sub(r"[^A-Za-z0-9]+", "-", title).strip("-") or "New-Page"
    candidate = wiki_path / f"{stem}.md"
    counter = 2
    while candidate.exists():
        candidate = wiki_path / f"{stem}-{counter}.md"
        counter += 1
    return candidate

