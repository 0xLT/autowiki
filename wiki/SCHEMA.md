# DeepWiki local wiki schema

This contract describes the local markdown wiki that DeepWiki reads when it builds a dry-run sync route plan. It is intentionally separate from AGENTS.md because it is user data, not agent operating guidance.

## Files

- `Index.md` lists canonical wiki pages. Each page entry is a markdown link:
  - `[Canonical Title](RelativePage.md) aliases: Alias One, Alias Two`
- Wiki pages are markdown files under the wiki directory. `Index.md`, `SCHEMA.md`, and `Log.md` are reserved files and are not routed as entity pages.
- Page paths in `Index.md` must be relative and must not traverse outside the wiki directory.

## Page frontmatter

Pages may define YAML frontmatter:

```
---
title: LangGraph
aliases:
  - LangGraph Platform
  - langgraph
---
```

Conventions:

- `title` is the canonical page title and must be a string when present.
- `aliases` is optional and must be a list of strings when present.
- If `title` is omitted, DeepWiki uses the first level-one heading, then the filename stem as a fallback.
- Malformed frontmatter fails routing; DeepWiki does not guess around invalid page metadata.

## Routing model

Routing is conservative. It proposes touched pages and candidate unmatched entities; it does not create pages and does not rewrite existing pages by default.

Entities are matched to existing pages in this order:

1. Exact title or alias match.
2. Normalized title or alias match after case-folding and punctuation collapse.
3. Bounded fuzzy title or alias match for close spelling variants only.

Routing output groups matched entities, claims, and sources by page. Unmatched report entities are returned as candidates for a human or later explicit create-page workflow.
