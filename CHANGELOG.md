# Changelog

## 0.3.0 — 2026-12-19

- `exclude_collection_ids` (HTTP and MCP `search`): leave collections out of a search, e.g. one
  that a separate tool queries on its own. Combines with `collection_ids`; documents without a
  collection are never excluded. No reindex needed.

## 0.2.0 — 2026-12-18

- Search results carry `similarity` (cosine, query vs. passage) next to the rank-based
  `score`; new optional `min_similarity` (HTTP and MCP) drops weak matches, so a search can
  come back empty instead of returning the least-bad passages.
- Full-text search ignores German/English/Catalan stopwords in the query and ranks by the
  number of distinct matched terms, then length-normalised `ts_rank_cd`. Fixes long texts
  ranking high only because they contain words like "zu" and "um".
- No reindex needed (query-side changes only).

## 0.1.0 — 2026-12-18

First version: hybrid search (pgvector + Postgres full-text, reciprocal rank fusion) over a
self-hosted Outline wiki; HTTP API (`/search`, `/read`, `/index`, `/healthz`) and MCP tools
(`search`, `read_doc`); polling sync with reconciliation; `reindex` and `check` commands.
