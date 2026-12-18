"""Configuration from environment variables.

Secrets are read like everything else (plain environment variables), but they are kept in
`Secret` wrappers whose repr/str never reveal the value, and error messages only ever name
the variable, never its value.
"""

from __future__ import annotations

import os
import re
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field

MIN_API_TOKEN_LENGTH = 32
_SCHEMA_RE = re.compile(r"^[a-z_][a-z0-9_]{0,62}$")


class ConfigError(Exception):
    """Invalid or missing configuration. The message never contains secret values."""


class Secret:
    """A string that does not reveal itself in logs, reprs or tracebacks."""

    __slots__ = ("_value",)

    def __init__(self, value: str) -> None:
        self._value = value

    def get(self) -> str:
        return self._value

    def __bool__(self) -> bool:
        return bool(self._value)

    def __repr__(self) -> str:
        return "Secret('***')"

    __str__ = __repr__


@dataclass(frozen=True)
class Config:
    outline_api_url: str
    outline_public_url: str
    outline_api_key: Secret
    excluded_collection_ids: frozenset[str]

    db_schema: str
    # libpq settings (PGHOST etc.) are read by libpq itself; we only keep what we need
    # for messages and for building the connection.
    pg_conninfo: dict[str, str] = field(repr=False)
    pg_password: Secret = field(repr=False)

    embeddings_base_url: str = ""
    embeddings_model: str = ""
    embeddings_dim: int = 1024
    embeddings_api_key: Secret = field(default_factory=lambda: Secret(""))
    embeddings_query_prefix: str = ""
    embeddings_document_prefix: str = ""
    embeddings_batch_size: int = 16
    embeddings_timeout_seconds: float = 120.0
    chunk_max_tokens: int = 768

    poll_interval_seconds: float = 60.0
    reconcile_interval_seconds: float = 900.0
    reconcile_min_ratio: float = 0.5
    db_wait_seconds: float = 120.0

    host: str = "0.0.0.0"
    port: int = 8000
    api_token: Secret = field(default_factory=lambda: Secret(""))
    log_level: str = "INFO"

    @property
    def database_label(self) -> str:
        """Human-readable database identity for messages (no password)."""
        host = self.pg_conninfo.get("host", "localhost")
        port = self.pg_conninfo.get("port", "5432")
        db = self.pg_conninfo.get("dbname", "?")
        user = self.pg_conninfo.get("user", "?")
        return f"database '{db}' on {host}:{port} as role '{user}'"


def _required(env: Mapping[str, str], name: str) -> str:
    value = env.get(name, "").strip()
    if not value:
        raise ConfigError(f"missing required environment variable {name}")
    return value


def _float(env: Mapping[str, str], name: str, default: float, minimum: float = 0.0) -> float:
    raw = env.get(name, "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        raise ConfigError(f"{name} must be a number") from None
    if value < minimum:
        raise ConfigError(f"{name} must be >= {minimum}")
    return value


def _int(env: Mapping[str, str], name: str, default: int, minimum: int = 1) -> int:
    raw = env.get(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        raise ConfigError(f"{name} must be an integer") from None
    if value < minimum:
        raise ConfigError(f"{name} must be >= {minimum}")
    return value


def _url(env: Mapping[str, str], name: str, default: str | None = None) -> str:
    raw = env.get(name, "").strip() or (default or "")
    if not raw:
        raise ConfigError(f"missing required environment variable {name}")
    if not raw.startswith(("http://", "https://")):
        raise ConfigError(f"{name} must start with http:// or https://")
    return raw.rstrip("/")


def _prefix(env: Mapping[str, str], name: str) -> str:
    # Compose turns "\n" inside a double-quoted YAML string into a real newline. When the value
    # arrives with a literal backslash-n instead (e.g. from a .env file), translate it.
    return env.get(name, "").replace("\\n", "\n")


def parse_uuid_list(raw: str, name: str) -> frozenset[str]:
    ids: set[str] = set()
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            ids.add(str(uuid.UUID(part)))
        except ValueError:
            raise ConfigError(f"{name} contains an entry that is not a UUID") from None
    return frozenset(ids)


def load_config(env: Mapping[str, str] | None = None) -> Config:
    env = os.environ if env is None else env

    api_url = _url(env, "OUTLINE_API_URL")
    public_url = _url(env, "OUTLINE_PUBLIC_URL", default=api_url)

    schema = env.get("DB_SCHEMA", "").strip() or "outline_search"
    if not _SCHEMA_RE.match(schema):
        raise ConfigError("DB_SCHEMA must match [a-z_][a-z0-9_]* (max 63 chars)")

    conninfo: dict[str, str] = {}
    for var, key in (
        ("PGHOST", "host"),
        ("PGPORT", "port"),
        ("PGDATABASE", "dbname"),
        ("PGUSER", "user"),
        ("PGSSLMODE", "sslmode"),
    ):
        value = env.get(var, "").strip()
        if value:
            conninfo[key] = value
    for var in ("PGDATABASE", "PGUSER"):
        _required(env, var)

    api_token = _required(env, "API_TOKEN")
    if len(api_token) < MIN_API_TOKEN_LENGTH:
        raise ConfigError(f"API_TOKEN must be at least {MIN_API_TOKEN_LENGTH} characters long")

    log_level = (env.get("LOG_LEVEL", "").strip() or "INFO").upper()
    if log_level not in {"DEBUG", "INFO", "WARNING", "ERROR"}:
        raise ConfigError("LOG_LEVEL must be one of DEBUG, INFO, WARNING, ERROR")

    reconcile_min_ratio = _float(env, "RECONCILE_MIN_RATIO", 0.5)
    if reconcile_min_ratio > 1:
        raise ConfigError("RECONCILE_MIN_RATIO must be between 0 and 1")

    return Config(
        outline_api_url=api_url,
        outline_public_url=public_url,
        outline_api_key=Secret(_required(env, "OUTLINE_API_KEY")),
        excluded_collection_ids=parse_uuid_list(
            env.get("OUTLINE_EXCLUDED_COLLECTION_IDS", ""), "OUTLINE_EXCLUDED_COLLECTION_IDS"
        ),
        db_schema=schema,
        pg_conninfo=conninfo,
        pg_password=Secret(_required(env, "PGPASSWORD")),
        embeddings_base_url=_url(env, "EMBEDDINGS_BASE_URL"),
        embeddings_model=_required(env, "EMBEDDINGS_MODEL"),
        embeddings_dim=_int(env, "EMBEDDINGS_DIM", 1024),
        embeddings_api_key=Secret(env.get("EMBEDDINGS_API_KEY", "").strip()),
        embeddings_query_prefix=_prefix(env, "EMBEDDINGS_QUERY_PREFIX"),
        embeddings_document_prefix=_prefix(env, "EMBEDDINGS_DOCUMENT_PREFIX"),
        embeddings_batch_size=_int(env, "EMBEDDINGS_BATCH_SIZE", 16),
        embeddings_timeout_seconds=_float(env, "EMBEDDINGS_TIMEOUT_SECONDS", 120.0, 1.0),
        chunk_max_tokens=_int(env, "CHUNK_MAX_TOKENS", 768, minimum=64),
        poll_interval_seconds=_float(env, "POLL_INTERVAL_SECONDS", 60.0, 5.0),
        reconcile_interval_seconds=_float(env, "RECONCILE_INTERVAL_SECONDS", 900.0, 30.0),
        reconcile_min_ratio=reconcile_min_ratio,
        db_wait_seconds=_float(env, "DB_WAIT_SECONDS", 120.0),
        host=env.get("HOST", "").strip() or "0.0.0.0",
        port=_int(env, "PORT", 8000),
        api_token=Secret(api_token),
        log_level=log_level,
    )
