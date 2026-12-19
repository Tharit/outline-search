# outline-search

Hybrid (semantic + full-text) search over a self-hosted [Outline](https://www.getoutline.com)
wiki, for agents. One small service keeps an embedding index of Outline content in
Postgres/pgvector and offers search over it as

- a plain **HTTP API** (for agents whose tools are native functions), and
- an **MCP server** (Streamable HTTP, for clients like Claude Code).

"temperature preference" finds "Anna likes the living room cooler in the evening" — and
`light.kitchen_ceiling_2` finds the document with exactly that entity ID.

Three principles:

1. **Outline is the single source of truth.** The index is derived and can be dropped and
   rebuilt from Outline at any time. Nothing exists only in the index — it needs no backup.
2. **The Outline API key is the access boundary.** The service indexes exactly what its key
   can read. There are no users or permissions in this service: whoever may call it can
   search everything in its index. Different audiences get separate instances.
3. **Read-only.** The service never creates, changes or deletes anything in Outline (the
   client refuses any non-read API method).

Contents: [Access model](#access-model) · [Prerequisites](#prerequisites) ·
[Running](#running) · [Configuration](#configuration) · [HTTP API](#http-api) ·
[MCP](#mcp) · [How it works](#how-it-works) · [Operations](#operations) ·
[Security notes](#security-notes-and-known-limitations) · [Development](#development)

## Access model

The API key decides what is searchable. So:

1. Create the key under an Outline user that sees **exactly** what the callers of this
   instance are allowed to see — a dedicated user, not your own. (If Outline logins go
   through SSO, that user is a separate account at the identity provider.)
2. Give that user access to the collections the callers may see, nothing more. Anything
   it can read, every caller can find. Use `OUTLINE_EXCLUDED_COLLECTION_IDS` for collections
   the user must see for other reasons but this instance should not index.
3. Create the API key with the narrowest scopes your Outline version supports. The sync
   calls exactly three methods, so the narrowest choice is three route scopes (Settings →
   API & Apps → New API key → Scopes, space-separated):

   ```
   /api/documents.list /api/documents.info /api/collections.list
   ```

   Newer Outline versions also accept them without the `/api/` prefix (they add it). If a
   version rejects route scopes, use the broader read-only namespace scopes
   `documents:read collections:read` instead. Check after the first start: if `/healthz`
   shows no `last_sync` and the log shows 401/403 errors, the scopes are too narrow.
4. Anyone with the service's bearer token (`API_TOKEN`) can search everything in the index.
   Treat the token like the key.

**A second audience** (e.g. agents that may see less) gets a second instance: its own Outline
user + key, its own `DB_SCHEMA`, port and `API_TOKEN`. Both can share one database and image:

```yaml
  outline-search-guests:
    image: outline-search:0.1.0
    ports: ["8084:8000"]
    environment:
      <<: *common              # same Outline URL, Postgres, embeddings settings
      OUTLINE_API_KEY: ${GUESTS_OUTLINE_API_KEY:?required}
      DB_SCHEMA: "outline_search_guests"
      API_TOKEN: ${GUESTS_API_TOKEN:?required}
```

## Prerequisites

### Postgres with pgvector

- An existing Postgres (tested with 18). This service gets **its own database and a
  non-superuser role**; it never needs superuser at runtime and never touches anything
  outside its schema.
- **pgvector ≥ 0.8.0 must be installed on the server.** A stock `postgres` image does
  **not** ship pgvector; use an image that does, e.g. `pgvector/pgvector:1.0.0-pg18-trixie`.
  When switching an existing server's image, keep the same Debian release as before
  (a glibc change can change collation order and corrupt text indexes).
- pgvector is not a "trusted" extension, so a superuser creates it once:

```sql
CREATE ROLE outline_search LOGIN PASSWORD '…';
CREATE DATABASE outline_search OWNER outline_search;
\c outline_search
CREATE EXTENSION vector;
```

On start the service checks this and stops with the exact fix when something is missing:

| Situation | What the service says |
|---|---|
| pgvector not installed on the server | the server image must include pgvector; then `CREATE EXTENSION vector` |
| installed, but not enabled in the database | `psql -d <db> -c 'CREATE EXTENSION vector;'` as superuser (it first tries itself, which only works with sufficient privileges) |
| enabled but older than 0.8.0 | `ALTER EXTENSION vector UPDATE;` (after upgrading the server's pgvector if needed) |

Do not point this service at Outline's own database.

### Embedding server

Any OpenAI-compatible `POST /v1/embeddings` endpoint. Tested design target: llama.cpp's
`llama-server` in embedding mode with
[`harrier-oss-v1-0.6b`](https://huggingface.co/microsoft/harrier-oss-v1-0.6b)
(multilingual, 1024 dimensions). Start `llama-server` with:

```
--embeddings            # embedding-only mode
--pooling last          # harrier/Qwen3-style models; bge-m3 would be `cls`
-c 2048 -b 2048 -ub 2048   # every input is processed in one physical batch: keep
                           # ctx = batch = ubatch >= the largest input
-np 1                   # one slot is plenty; inputs are sent in batches anyway
--alias harrier-oss-v1-0.6b   # = EMBEDDINGS_MODEL
```

and configure:

```
EMBEDDINGS_MODEL=harrier-oss-v1-0.6b
EMBEDDINGS_DIM=1024
EMBEDDINGS_QUERY_PREFIX="Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: "
CHUNK_MAX_TOKENS=768
```

- **Input length**: `llama-server` rejects an input that does not fit into one ubatch.
  `CHUNK_MAX_TOKENS` (estimated: UTF-8 bytes ÷ 3, which overestimates German/English prose
  and roughly matches CJK) covers prefix + title + heading path + chunk text. Keep it well
  below the server's `-ub` — identifier-heavy text can tokenize ~1.5× denser than estimated.
  768 against 2048 leaves that margin. If a chunk is still rejected, that document is
  logged, keeps its previous index state and is retried next sync.
- **Batching**: `EMBEDDINGS_BATCH_SIZE` inputs per request (default 16).
- **Prefixes**: modern embedding models are asymmetric. Harrier needs the instruction on
  queries and nothing on documents. Models without prefixes (e.g. bge-m3): leave both empty.
- Nothing llama.cpp-specific is used beyond the OpenAI-compatible endpoint.

## Running

```bash
docker build -t outline-search:0.1.0 .
```

The production compose service: see [docs/deploy.md](docs/deploy.md) (every variable,
hardening, example). For local development, `compose.dev.yaml` starts a throwaway pgvector
database next to the service:

```bash
cp .env.example .env        # fill in Outline URL + key, an embeddings endpoint, secrets
docker compose -f compose.dev.yaml up --build
```

Startup order: wait for the database (up to `DB_WAIT_SECONDS`) → pgvector check →
migrations → embedding settings check → HTTP server up → initial full sync in the
background. Outline being down does not prevent startup.

## Configuration

All configuration is via environment variables; the full table is in
[docs/deploy.md](docs/deploy.md). Secrets (`OUTLINE_API_KEY`, `PGPASSWORD`, `API_TOKEN`,
`EMBEDDINGS_API_KEY`) are plain environment variables — never written to the image, the
repository or the logs, and never echoed in error messages (only variable names are).

## HTTP API

Every endpoint except `/healthz` needs `Authorization: Bearer $API_TOKEN`. JSON in and out.

```bash
H="Authorization: Bearer $API_TOKEN"

# search (limit default 5, max 50; collection_ids, exclude_collection_ids, min_similarity optional)
curl -s -X POST http://localhost:8000/search -H "$H" \
  -d '{"query": "temperature preference", "limit": 5}'

curl -s -X POST http://localhost:8000/search -H "$H" \
  -d '{"query": "temperature preference", "min_similarity": 0.5}'

curl -s -X POST http://localhost:8000/search -H "$H" \
  -d '{"query": "light.kitchen_ceiling_2", "collection_ids": ["<collection-uuid>"]}'

# everything except one collection (e.g. one that another tool searches on its own)
curl -s -X POST http://localhost:8000/search -H "$H" \
  -d '{"query": "robot vacuum", "exclude_collection_ids": ["<collection-uuid>"]}'
```

```json
{
  "results": [
    {
      "text": "Anna likes the living room cooler in the evening.",
      "title": "Preferences",
      "heading_path": "Living room",
      "document_id": "065cf532-14ed-43a1-96f6-097ed2e44c39",
      "collection_id": "46335c82-ceb8-40f5-b35d-8da758f32e3d",
      "collection_name": "People",
      "url": "https://outline.example.org/doc/preferences-065cf532-1",
      "updated_at": "2026-12-01T12:00:10+00:00",
      "score": 0.032787,
      "similarity": 0.7312
    }
  ],
  "mode": "hybrid"
}
```

Two numbers per hit, for two different jobs:

- **`score`** orders the results. It is the reciprocal-rank-fusion score, computed from
  ranks only (`1/(60 + vector rank) + 1/(60 + full-text rank)`, maximum 2/61 ≈ 0.0328): it
  says *where* a passage placed, not *how good* it is, and is not comparable across queries.
  The nearest passage always scores high, even when nothing in the wiki is related.
- **`similarity`** says how close a passage is: cosine similarity between query and passage
  (0–1 in practice, comparable across queries; higher = closer). Use it to judge relevance.
  `min_similarity` (default 0 = no cut-off) drops passages below the threshold, so a search
  can come back empty instead of returning the least-bad passages. What a good threshold is
  depends on the embedding model and your content — look at the values your own queries
  produce before setting one.

`mode` is `text_only` when the embedding server is unreachable — search then answers from
full-text alone instead of failing; `similarity` is `null` and `min_similarity` is ignored.

```bash
# full markdown of one indexed document (served from the index: works while Outline is down)
curl -s -X POST http://localhost:8000/read -H "$H" -d '{"document_id": "<uuid>"}'
# -> {"document_id", "title", "markdown", "collection_id", "collection_name", "url", "updated_at"}
#    404 if the document is not in the index

# index-now: fetch one document from Outline and update its index entry before responding
curl -s -X POST http://localhost:8000/index -H "$H" -d '{"document_id": "<uuid or urlId>"}'
# -> {"document_id": "<uuid>", "status": "indexed" | "unchanged" | "removed"}
#    "removed": gone, archived, a draft, in an excluded collection, or not readable by the key
#    503 if Outline (or the embedding server) is unreachable — nothing was changed

# health (no auth, no content)
curl -s http://localhost:8000/healthz
# -> {"status": "ok", "database": "ok", "last_sync": "<timestamp or null>", "version": "0.1.0"}
#    503 only when the database is unreachable; a stale last_sync (Outline down) stays 200
```

Index-now is for callers that write to Outline themselves (with their own key) and need to
find what they wrote without waiting for the next poll. It is HTTP only, not exposed via MCP.

## MCP

Streamable HTTP at `/mcp`, stateless, same bearer token. Tools:

- `search(query, limit=5, collection_ids=None, min_similarity=0, exclude_collection_ids=None)` —
  same as `POST /search`
- `read_doc(document_id)` — same as `POST /read`

Claude Code:

```bash
claude mcp add --transport http outline-search https://outline-search.example.org/mcp \
  --header "Authorization: Bearer $API_TOKEN"
```

(If a reverse proxy injects the header for the client's network, drop `--header`.)

## How it works

- **Index**: one schema (`DB_SCHEMA`) with `meta`, `collections`, `documents` (metadata,
  content hash, full markdown) and `chunks` (heading path, text, `vector(dim)` with an HNSW
  cosine index, and a generated `tsvector` with the `simple` configuration + GIN index).
- **Scope**: every published document the key can list, minus excluded collections. Drafts,
  archived and deleted documents and templates are skipped.
- **Chunking**: split on Markdown headings (not inside code fences); oversized sections split
  on paragraphs, then lines, then hard. Each chunk is embedded as
  `document prefix + title + heading path + text`.
- **Hybrid search**: up to 50 candidates from pgvector cosine similarity and 50 from
  full-text search are merged with reciprocal rank fusion (k = 60). Full-text uses the
  `simple` configuration, so identifiers and non-English words are not stemmed. It ORs the
  query's terms (natural-language queries rarely have all their words in one chunk) after
  removing German/English/Catalan **stopwords from the query** (only the query: documents
  are indexed unchanged) — otherwise words like "zu", "um", "the" match nearly everything.
  Full-text ranking: exact identifier matches first, then the number of *distinct* query
  terms in a chunk, then `ts_rank_cd` normalised by chunk length (long texts don't win by
  repetition).
  Identifier-looking tokens (`light.kitchen_ceiling_2`, `SM-G991B`) are additionally matched
  as exact phrases and rank first — Postgres's parser splits them into parts otherwise.
  Collection filters use pgvector's iterative index scans, so filtered queries still return
  full result lists.
- **Sync** (polling, no webhooks):
  - at startup and every `RECONCILE_INTERVAL_SECONDS`: a **full pass** — list everything,
    re-embed documents whose content hash changed, refresh metadata (collection, path)
    without re-embedding, then **remove everything not listed**: deleted, archived, moved to
    an excluded collection, or no longer readable by the key;
  - every `POLL_INTERVAL_SECONDS`: an **incremental pass** — list newest-first and stop at
    the watermark (Outline's own `updatedAt`, minus 5 minutes overlap, so clock differences
    don't matter). Documents that became ineligible (moved to an excluded collection,
    unpublished) are removed right away.
- **Deletion safety**: a listing that fails part-way never deletes anything; a full pass that
  would leave fewer than `RECONCILE_MIN_RATIO` (default 50 %) of the indexed documents
  (with at least 10 indexed) deletes nothing and logs a warning — e.g. when the key lost
  access by mistake; documents written by index-now after a pass started are never removed
  by that pass; a slow sync never overwrites a newer version written by index-now.
- **Outline API etiquette**: pages of 100; on 429 it waits for `Retry-After` (capped at
  300 s); timeouts, connection errors and 5xx are retried with exponential backoff. A
  rejected key (401) never counts as "documents gone".

### Differences from the original brief, from the current Outline API docs

- `documents.list` has a new structured `filters` parameter; `statusFilter`/`collectionId`
  are deprecated. The service sends **no status filter** and filters drafts, archived,
  deleted and templates itself — this works with both older and newer Outline versions.
- The document `url` field is deprecated in favour of `path`; links are built as
  `OUTLINE_PUBLIC_URL + path` (falling back to `url`).
- `documents.list` returns the markdown `text`; if a version does not, the service falls back
  to `documents.info` per changed document.
- API keys support scopes (see [Access model](#access-model)).
- The MCP Python SDK is at v2 (`MCPServer`, formerly `FastMCP`); the service uses its
  stateless Streamable HTTP transport with JSON responses.
- pgvector 1.0 enables iterative index scans by default; the service requires ≥ 0.8.0 and
  enables them per query, so 0.8.x behaves the same.

## Operations

- **Logs**: one line per event on stdout. Sync activity as counts and document IDs. Never
  document contents, query texts or secrets at `INFO` (the access log shows method, path and
  status only).
- **Reindex** (after changing the embedding model, dimension or prefixes — the service refuses
  to start until then — or whenever in doubt):

  ```bash
  docker compose run --rm outline-search reindex
  ```

  Drops this instance's tables (inside `DB_SCHEMA` only), recreates them, runs a full sync,
  exits. Dropping the whole schema and restarting has the same effect.
- **Outline down**: search and read keep working from the index; index-now returns 503;
  `/healthz` stays 200 with an old `last_sync`.
- **Embedding server down**: search falls back to full-text (`"mode": "text_only"`); syncs
  fail and are retried next interval.
- **Shutdown**: SIGTERM stops the HTTP server and the sync loop within ~10 s; an interrupted
  document write is rolled back.

## Security notes and known limitations

Deliberate choices and shortcuts, so nothing comes as a surprise:

- **One bearer token per instance**, shared by all its callers. No per-caller identity,
  revocation means rotating the token for everyone. Compared in constant time.
- **No TLS** in the service. Run it behind a TLS reverse proxy; on the plain-HTTP hop the
  token travels unencrypted.
- **No rate limiting** of callers. Each search costs one embedding request; the token is the
  only guard.
- **`/healthz` is unauthenticated** and reveals that the service exists, its version, database
  reachability and the last sync time (no content).
- **Search results are what the key can read** — including anything sensitive the Outline user
  can see. The service cannot tell what a caller "should" see.
- **Content is passed through unchanged.** Text from Outline is data, never interpreted as
  instructions or configuration by this service; but callers (LLM agents) receive it verbatim
  and should treat it as untrusted input (prompt injection via wiki content is possible).
- **DNS-rebinding protection of the MCP SDK is disabled** (it would reject the proxy's
  hostname); the bearer token is required for every MCP request instead.
- **Token-count estimate, not a tokenizer**: see [Embedding server](#embedding-server).
- **Clock**: index-now/sync conflict handling relies on Outline's `updatedAt` and the
  database clock, not the container clock.
- **Not verified in this repository's CI/dev environment**: the Docker build and running under
  the read-only/non-root hardening were not executed (no Docker available while building);
  the code needs nothing beyond `/tmp`, but try `compose.dev.yaml` before production.

## Development

Python 3.12, [uv](https://docs.astral.sh/uv/), locked dependencies (`uv.lock`, hashes).

```bash
uv sync
scripts/dev-postgres.sh setup     # local Postgres 18 + pgvector in .dev/ (micromamba, no Docker)
source scripts/dev-test-env.sh
uv run pytest                     # unit tests always; integration tests need the dev database
uv run ruff check . && uv run ruff format --check .
```

- Unit tests: chunker, rank fusion, collection filter/validation, config (incl. no secrets in
  messages), startup checks (pgvector states, embedding settings), Outline/embeddings clients
  (429/Retry-After, retries, pagination, read-only guard).
- Integration tests (real Postgres + pgvector, stubbed Outline, deterministic fake embedder):
  initial sync, search by meaning and by identifier, collection filter, update, metadata-only
  change, deletion reconciled away, archived, lost access, moved to an excluded collection,
  mass-delete guard, failed listing, index-now + immediate search, Outline down, embedder
  down, missing extension, changed embedding settings, two instances in one database, drop
  schema + rebuild yields the same index with nothing changed outside the schema, and the
  HTTP API vs. MCP returning identical results, both rejecting requests without the token.

Release: bump `version` in `pyproject.toml` (one commit), add a `CHANGELOG.md` entry, build
the image tagged with that version.
