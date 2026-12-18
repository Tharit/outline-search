"""Database connection, startup checks and migrations.

Everything this service creates lives in one schema (Config.db_schema). The only thing it may
try outside of that is `CREATE EXTENSION vector` when the extension is missing — which
needs superuser for pgvector and normally fails, producing the instructions below.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from typing import Any

import psycopg
from psycopg import sql
from psycopg.errors import InsufficientPrivilege

from .config import Config

log = logging.getLogger(__name__)

MIN_PGVECTOR = (0, 8, 0)  # iterative index scans: filtered HNSW queries return complete results
HNSW_MAX_DIM = 2000
SCHEMA_VERSION = 1

META_MODEL = "embedding_model"
META_DIM = "embedding_dim"
META_QUERY_PREFIX = "query_prefix"
META_DOCUMENT_PREFIX = "document_prefix"
META_SCHEMA_VERSION = "schema_version"
META_LAST_SYNC = "last_sync_at"
META_WATERMARK = "watermark"


class StartupError(Exception):
    """A problem the operator has to fix; the message is shown as-is, without a traceback."""


def connect_kwargs(cfg: Config, search_path: str | None = None) -> dict[str, Any]:
    kwargs: dict[str, Any] = dict(cfg.pg_conninfo)
    kwargs["password"] = cfg.pg_password.get()
    kwargs["application_name"] = "outline-search"
    kwargs["connect_timeout"] = 10
    if search_path:
        kwargs["options"] = f"-c search_path={search_path}"
    return kwargs


def search_path_for(schema: str, extension_schema: str) -> str:
    parts = [schema] if schema == extension_schema else [schema, extension_schema]
    return ",".join('"' + p.replace('"', '""') + '"' for p in parts)


async def wait_for_database(cfg: Config) -> psycopg.AsyncConnection:
    """Connect, retrying with backoff for up to cfg.db_wait_seconds."""
    deadline = time.monotonic() + cfg.db_wait_seconds
    attempt = 0
    while True:
        attempt += 1
        try:
            return await psycopg.AsyncConnection.connect(**connect_kwargs(cfg), autocommit=True)
        except psycopg.OperationalError as exc:
            remaining = deadline - time.monotonic()
            # psycopg's message names host/port/db but never the password
            reason = str(exc).strip().splitlines()[0] if str(exc).strip() else type(exc).__name__
            if remaining <= 0:
                raise StartupError(
                    f"cannot reach {cfg.database_label} after {attempt} attempts: {reason}"
                ) from None
            delay = min(10.0, 1.0 * 2 ** min(attempt - 1, 4), remaining)
            log.warning("database not reachable yet (attempt %d): %s", attempt, reason)
            await asyncio.sleep(delay)


# --------------------------------------------------------------------------- extension check


def parse_version(raw: str) -> tuple[int, ...]:
    parts: list[int] = []
    for piece in raw.split("."):
        digits = "".join(ch for ch in piece if ch.isdigit())
        parts.append(int(digits) if digits else 0)
    while len(parts) < 3:
        parts.append(0)
    return tuple(parts)


def _fmt(version: tuple[int, ...]) -> str:
    return ".".join(str(p) for p in version)


@dataclass(frozen=True)
class ExtensionState:
    installed_version: str | None  # pg_extension in this database
    installed_schema: str | None
    available_version: str | None  # pg_available_extensions on the server (default_version)


def not_available_message(dbname: str) -> str:
    return (
        "pgvector is not installed on the Postgres server at all "
        "('vector' is missing from pg_available_extensions).\n"
        "A stock 'postgres' image does not ship pgvector. Run the server from an image that "
        "includes it (e.g. 'pgvector/pgvector:<version>-pg18', matching your current Debian "
        "base), then have a superuser run once, in this database:\n"
        f"    psql -d {dbname} -c 'CREATE EXTENSION vector;'"
    )


def create_denied_message(dbname: str, role: str) -> str:
    return (
        f"The 'vector' extension is not enabled in database '{dbname}', and role '{role}' "
        "may not create it (pgvector is not a trusted extension, creating it needs superuser).\n"
        "Have a superuser run this once, in that database:\n"
        f"    psql -d {dbname} -c 'CREATE EXTENSION vector;'"
    )


def too_old_message(dbname: str, installed: str, available: str | None) -> str:
    need = _fmt(MIN_PGVECTOR)
    if available and parse_version(available) >= MIN_PGVECTOR:
        fix = (
            "The server already ships a newer pgvector; have a superuser run once:\n"
            f"    psql -d {dbname} -c 'ALTER EXTENSION vector UPDATE;'"
        )
    else:
        fix = (
            "Upgrade pgvector on the server (newer image/package) first, then have a superuser "
            f"run once:\n    psql -d {dbname} -c 'ALTER EXTENSION vector UPDATE;'"
        )
    return (
        f"pgvector {installed} is enabled in database '{dbname}', but >= {need} is required.\n{fix}"
    )


def evaluate_extension(state: ExtensionState, dbname: str) -> str | None:
    """Return None if the installed extension is usable, otherwise what to do.

    Called with the state *after* an attempted CREATE EXTENSION (if it was missing)."""
    if state.installed_version is None:
        if state.available_version is None:
            return not_available_message(dbname)
        return None  # creatable: caller handles the create attempt / denial
    if parse_version(state.installed_version) < MIN_PGVECTOR:
        return too_old_message(dbname, state.installed_version, state.available_version)
    return None


async def _extension_state(conn: psycopg.AsyncConnection) -> ExtensionState:
    cur = await conn.execute(
        """
        SELECT e.extversion, n.nspname
        FROM pg_extension e JOIN pg_namespace n ON n.oid = e.extnamespace
        WHERE e.extname = 'vector'
        """
    )
    row = await cur.fetchone()
    cur = await conn.execute(
        "SELECT default_version FROM pg_available_extensions WHERE name = 'vector'"
    )
    avail = await cur.fetchone()
    return ExtensionState(
        installed_version=row[0] if row else None,
        installed_schema=row[1] if row else None,
        available_version=avail[0] if avail else None,
    )


async def ensure_extension(conn: psycopg.AsyncConnection, cfg: Config) -> str:
    """Make sure pgvector is usable; returns the schema it lives in."""
    dbname, role = await _db_and_role(conn)
    state = await _extension_state(conn)
    problem = evaluate_extension(state, dbname)
    if problem:
        raise StartupError(problem)
    if state.installed_version is None:
        log.info("pgvector not enabled in database %s, trying CREATE EXTENSION", dbname)
        try:
            # created in the first schema of the search_path, i.e. our own schema
            await conn.execute(
                sql.SQL("CREATE SCHEMA IF NOT EXISTS {}").format(sql.Identifier(cfg.db_schema))
            )
            await conn.execute(
                sql.SQL("CREATE EXTENSION IF NOT EXISTS vector SCHEMA {}").format(
                    sql.Identifier(cfg.db_schema)
                )
            )
        except InsufficientPrivilege:
            raise StartupError(create_denied_message(dbname, role)) from None
        state = await _extension_state(conn)
        problem = evaluate_extension(state, dbname)
        if problem or state.installed_schema is None:
            raise StartupError(problem or create_denied_message(dbname, role))
        log.info("created extension vector %s", state.installed_version)
    assert state.installed_schema is not None
    log.info("pgvector %s found (schema %s)", state.installed_version, state.installed_schema)
    return state.installed_schema


async def _db_and_role(conn: psycopg.AsyncConnection) -> tuple[str, str]:
    cur = await conn.execute("SELECT current_database(), current_user")
    row = await cur.fetchone()
    assert row is not None
    return row[0], row[1]


# --------------------------------------------------------------------------- migrations


def _migration_v1(schema: str, dim: int) -> list[sql.Composable]:
    s = sql.Identifier(schema)
    stmts: list[sql.Composable] = [
        sql.SQL(
            "CREATE TABLE IF NOT EXISTS {}.collections (id uuid PRIMARY KEY, name text NOT NULL)"
        ).format(s),
        sql.SQL(
            """CREATE TABLE IF NOT EXISTS {}.documents (
                id uuid PRIMARY KEY,
                collection_id uuid,
                title text NOT NULL,
                path text NOT NULL,
                text text NOT NULL,
                content_hash text NOT NULL,
                updated_at timestamptz NOT NULL,
                indexed_at timestamptz NOT NULL DEFAULT now()
            )"""
        ).format(s),
        sql.SQL(
            """CREATE TABLE IF NOT EXISTS {}.chunks (
                id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
                document_id uuid NOT NULL REFERENCES {}.documents(id) ON DELETE CASCADE,
                collection_id uuid,
                ord integer NOT NULL,
                heading_path text NOT NULL,
                content text NOT NULL,
                search_text text NOT NULL,
                embedding vector({}) NOT NULL,
                tsv tsvector GENERATED ALWAYS AS
                    (to_tsvector('simple'::regconfig, search_text)) STORED
            )"""
        ).format(s, s, sql.Literal(dim)),
        sql.SQL("CREATE INDEX IF NOT EXISTS chunks_document_idx ON {}.chunks (document_id)").format(
            s
        ),
        sql.SQL(
            "CREATE INDEX IF NOT EXISTS chunks_collection_idx ON {}.chunks (collection_id)"
        ).format(s),
        sql.SQL("CREATE INDEX IF NOT EXISTS chunks_tsv_idx ON {}.chunks USING gin (tsv)").format(s),
    ]
    if dim <= HNSW_MAX_DIM:
        stmts.append(
            sql.SQL(
                "CREATE INDEX IF NOT EXISTS chunks_embedding_idx ON {}.chunks "
                "USING hnsw (embedding vector_cosine_ops)"
            ).format(s)
        )
    else:
        log.warning("EMBEDDINGS_DIM %d > %d: no HNSW index, exact search", dim, HNSW_MAX_DIM)
    return stmts


INDEX_TABLES = ("chunks", "documents", "collections", "meta")


async def migrate(conn: psycopg.AsyncConnection, cfg: Config) -> None:
    """Create/upgrade the schema. Serialized across instances with an advisory lock."""
    s = sql.Identifier(cfg.db_schema)
    async with conn.transaction():
        await conn.execute(
            "SELECT pg_advisory_xact_lock(hashtext(%s))", (f"outline_search:{cfg.db_schema}",)
        )
        await conn.execute(sql.SQL("CREATE SCHEMA IF NOT EXISTS {}").format(s))
        await conn.execute(
            sql.SQL(
                "CREATE TABLE IF NOT EXISTS {}.meta (key text PRIMARY KEY, value text NOT NULL)"
            ).format(s)
        )
        cur = await conn.execute(
            sql.SQL("SELECT value FROM {}.meta WHERE key = %s").format(s), (META_SCHEMA_VERSION,)
        )
        row = await cur.fetchone()
        version = int(row[0]) if row else 0
        if version > SCHEMA_VERSION:
            raise StartupError(
                f"schema '{cfg.db_schema}' has version {version}, this build only knows "
                f"{SCHEMA_VERSION} — running an older image against a newer index? "
                "Use the newer image or run the reindex command."
            )
        if version < 1:
            for stmt in _migration_v1(cfg.db_schema, cfg.embeddings_dim):
                await conn.execute(stmt)
            log.info("migrated schema %s to version 1", cfg.db_schema)
        await conn.execute(
            sql.SQL(
                "INSERT INTO {}.meta (key, value) VALUES (%s, %s) "
                "ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value"
            ).format(s),
            (META_SCHEMA_VERSION, str(SCHEMA_VERSION)),
        )


async def drop_index(conn: psycopg.AsyncConnection, cfg: Config) -> None:
    """Drop this instance's tables (inside its schema only)."""
    s = sql.Identifier(cfg.db_schema)
    async with conn.transaction():
        await conn.execute(
            "SELECT pg_advisory_xact_lock(hashtext(%s))", (f"outline_search:{cfg.db_schema}",)
        )
        for table in INDEX_TABLES:
            await conn.execute(
                sql.SQL("DROP TABLE IF EXISTS {}.{} CASCADE").format(s, sql.Identifier(table))
            )
    log.info("dropped index tables in schema %s", cfg.db_schema)


# --------------------------------------------------------------------------- embedding config


def configured_embedding_meta(cfg: Config) -> dict[str, str]:
    return {
        META_MODEL: cfg.embeddings_model,
        META_DIM: str(cfg.embeddings_dim),
        META_QUERY_PREFIX: cfg.embeddings_query_prefix,
        META_DOCUMENT_PREFIX: cfg.embeddings_document_prefix,
    }


def embedding_meta_mismatch(stored: dict[str, str], configured: dict[str, str]) -> list[str]:
    """Names of the settings that differ (only keys present in `stored` are compared —
    a fresh index has none and adopts the configuration)."""
    return [key for key, value in configured.items() if key in stored and stored[key] != value]


def mismatch_message(cfg: Config, stored: dict[str, str], keys: list[str]) -> str:
    lines = [f"The index in schema '{cfg.db_schema}' was built with different embedding settings:"]
    for key in keys:
        if key in (META_MODEL, META_DIM):
            lines.append(
                f"  {key}: index has {stored[key]!r}, configuration says "
                f"{configured_embedding_meta(cfg)[key]!r}"
            )
        else:
            lines.append(f"  {key}: differs")
    lines.append("Vectors from different settings are not comparable. Rebuild the index with")
    lines.append("the 'reindex' command, e.g.:")
    lines.append("    docker compose run --rm <service> reindex")
    lines.append("    (outside Docker: python -m outline_search reindex)")
    return "\n".join(lines)


async def check_embedding_meta(conn: psycopg.AsyncConnection, cfg: Config) -> None:
    s = sql.Identifier(cfg.db_schema)
    configured = configured_embedding_meta(cfg)
    cur = await conn.execute(
        sql.SQL("SELECT key, value FROM {}.meta WHERE key = ANY(%s)").format(s),
        (list(configured),),
    )
    stored = {k: v for k, v in await cur.fetchall()}
    keys = embedding_meta_mismatch(stored, configured)
    if keys:
        raise StartupError(mismatch_message(cfg, stored, keys))
    missing = {k: v for k, v in configured.items() if k not in stored}
    if missing:
        for key, value in missing.items():
            await conn.execute(
                sql.SQL(
                    "INSERT INTO {}.meta (key, value) VALUES (%s, %s) ON CONFLICT DO NOTHING"
                ).format(s),
                (key, value),
            )


async def prepare_database(cfg: Config, *, check_meta: bool = True) -> str:
    """All startup steps that need the database. Returns the search_path to use."""
    conn = await wait_for_database(cfg)
    try:
        ext_schema = await ensure_extension(conn, cfg)
        search_path = search_path_for(cfg.db_schema, ext_schema)
        # the vector type/operators must resolve while creating tables
        await conn.execute(sql.SQL("SET search_path TO " + search_path))
        await migrate(conn, cfg)
        if check_meta:
            await check_embedding_meta(conn, cfg)
        return search_path
    finally:
        await conn.close()
