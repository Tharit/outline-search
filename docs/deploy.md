# Deploying outline-search

Everything needed to write a production compose file. The service is one container, stateless
(no volumes), configured only through environment variables.

## Image

```bash
docker build -t outline-search:<version> .      # version from pyproject.toml
```

- Runs as UID/GID `10001`, needs no capabilities, writes only to `/tmp`.
- Works with `read_only: true`, `tmpfs: [/tmp]`, `cap_drop: [ALL]`,
  `security_opt: [no-new-privileges:true]`, `mem_limit: 512m`, `pids_limit: 128`.
- Listens on `0.0.0.0:$PORT` (default 8000). No TLS (put a reverse proxy in front).
- Healthcheck: `["CMD", "python", "-m", "outline_search.health"]` (also baked into the image).
- Commands (entrypoint `python -m outline_search`): `serve` (default), `check` (startup
  checks only), `reindex` (drop this instance's index, rebuild from Outline, exit).
- Startup failures (config, database, pgvector, changed embedding settings) exit with code 2
  and a plain message on stderr.

## Environment variables

| Variable | Required | Secret | Default | Meaning |
|---|---|---|---|---|
| `OUTLINE_API_URL` | yes | | — | Base URL for API calls (`…/api/<method>` is appended) |
| `OUTLINE_PUBLIC_URL` | | | = `OUTLINE_API_URL` | Base for the links in results |
| `OUTLINE_API_KEY` | yes | **yes** | — | Outline API key; decides what is searchable |
| `OUTLINE_EXCLUDED_COLLECTION_IDS` | | | empty | Comma-separated collection UUIDs never indexed |
| `PGHOST` | | | libpq default | Postgres host |
| `PGPORT` | | | `5432` | |
| `PGDATABASE` | yes | | — | |
| `PGUSER` | yes | | — | non-superuser role owning the database |
| `PGPASSWORD` | yes | **yes** | — | |
| `PGSSLMODE` | | | libpq default (`prefer`) | e.g. `disable` on a trusted LAN |
| `DB_SCHEMA` | | | `outline_search` | All objects live here; one per instance |
| `DB_WAIT_SECONDS` | | | `120` | How long to wait for the database at startup |
| `EMBEDDINGS_BASE_URL` | yes | | — | OpenAI-compatible base, e.g. `http://host:8085/v1` |
| `EMBEDDINGS_MODEL` | yes | | — | Model name sent to the server, stored in the index |
| `EMBEDDINGS_DIM` | | | `1024` | Vector dimension, stored in the index |
| `EMBEDDINGS_API_KEY` | | **yes** | empty | Sent as Bearer token if set |
| `EMBEDDINGS_QUERY_PREFIX` | | | empty | Prepended to search queries only |
| `EMBEDDINGS_DOCUMENT_PREFIX` | | | empty | Prepended to every indexed chunk |
| `EMBEDDINGS_BATCH_SIZE` | | | `16` | Inputs per embeddings request |
| `EMBEDDINGS_TIMEOUT_SECONDS` | | | `120` | Per request |
| `CHUNK_MAX_TOKENS` | | | `768` | Estimated tokens per embedded text (incl. prefixes) |
| `POLL_INTERVAL_SECONDS` | | | `60` | Incremental sync interval (min 5) |
| `RECONCILE_INTERVAL_SECONDS` | | | `900` | Full pass incl. deletions (min 30) |
| `RECONCILE_MIN_RATIO` | | | `0.5` | Mass-delete guard, `0` disables (see README) |
| `HOST` | | | `0.0.0.0` | Bind address inside the container |
| `PORT` | | | `8000` | |
| `API_TOKEN` | yes | **yes** | — | Bearer token for every endpoint but `/healthz`; ≥ 32 chars |
| `LOG_LEVEL` | | | `INFO` | `DEBUG`, `INFO`, `WARNING`, `ERROR` |

Model, dimension and both prefixes are stored in the index. Changing any of them makes the
service refuse to start until `reindex` has run.

**Newlines in prefixes:** a real newline is used as-is; a literal `\n` (backslash + n) is
turned into a newline. In a compose file, a double-quoted YAML string
(`"Instruct: …\nQuery: "`) already yields a real newline; in an env file use double quotes.

## Example compose service

```yaml
services:
  outline-search:
    image: outline-search:0.1.0
    restart: unless-stopped
    ports:
      - "8083:8000"
    environment:
      OUTLINE_API_URL: "https://outline.example.org"
      OUTLINE_API_KEY: ${OUTLINE_API_KEY:?required}
      PGHOST: "db.example.org"
      PGDATABASE: "outline_search"
      PGUSER: "outline_search"
      PGPASSWORD: ${POSTGRES_PASSWORD:?required}
      EMBEDDINGS_BASE_URL: "http://embeddings.example.org:8085/v1"
      EMBEDDINGS_MODEL: "harrier-oss-v1-0.6b"
      EMBEDDINGS_DIM: "1024"
      EMBEDDINGS_QUERY_PREFIX: "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: "
      API_TOKEN: ${API_TOKEN:?required}
    healthcheck:
      test: ["CMD", "python", "-m", "outline_search.health"]
      interval: 30s
      timeout: 5s
      retries: 3
      start_period: 30s
    read_only: true
    tmpfs: ["/tmp:size=32m,mode=1777"]
    cap_drop: [ALL]
    security_opt: [no-new-privileges:true]
    mem_limit: 512m
    pids_limit: 128
```

## Reverse proxy notes

- MCP uses Streamable HTTP with JSON responses (`/mcp`); disable response buffering anyway
  (Caddy: `flush_interval -1`).
- The service does not trust `X-Forwarded-*` for anything.
- A proxy may inject the `Authorization` header for some callers; the service only compares
  the token.

## Reindex

```bash
docker compose … run --rm outline-search reindex
```

Drops the tables in `DB_SCHEMA` (nothing else), recreates them with the current embedding
settings and runs a full sync in the foreground. While the main service is refusing to start
because of changed settings, it restarts normally once the reindex has finished.
