from __future__ import annotations

import os
import sys
import uuid
from pathlib import Path

import psycopg
import pytest

sys.path.insert(0, str(Path(__file__).parent))

from outline_search.config import Config, load_config  # noqa: E402

TEST_TOKEN = "t" * 40


def base_env(**overrides: str) -> dict[str, str]:
    env = {
        "OUTLINE_API_URL": "http://outline.test",
        "OUTLINE_PUBLIC_URL": "https://wiki.example.org",
        "OUTLINE_API_KEY": "ol_api_test",
        "PGHOST": os.environ.get("TEST_PGHOST", "127.0.0.1"),
        "PGPORT": os.environ.get("TEST_PGPORT", "5432"),
        "PGDATABASE": os.environ.get("TEST_PGDATABASE", "outline_search_test"),
        "PGUSER": os.environ.get("TEST_PGUSER", "outline_search"),
        "PGPASSWORD": os.environ.get("TEST_PGPASSWORD", "x"),
        "PGSSLMODE": "disable",
        "DB_SCHEMA": "outline_search",
        "EMBEDDINGS_BASE_URL": "http://embed.test/v1",
        "EMBEDDINGS_MODEL": "fake-embedder",
        "EMBEDDINGS_DIM": "64",
        "EMBEDDINGS_QUERY_PREFIX": "Instruct: find passages\\nQuery: ",
        "API_TOKEN": TEST_TOKEN,
        "DB_WAIT_SECONDS": "5",
        "RECONCILE_MIN_RATIO": "0.5",
    }
    env.update(overrides)
    return env


def make_config(**overrides: str) -> Config:
    return load_config(base_env(**overrides))


requires_db = pytest.mark.skipif(
    "TEST_PGHOST" not in os.environ,
    reason="no test database (run scripts/dev-postgres.sh setup && source scripts/dev-test-env.sh)",
)


@pytest.fixture
def schema() -> str:
    name = "t_" + uuid.uuid4().hex[:12]
    yield name
    if "TEST_PGHOST" in os.environ:
        cfg = make_config()
        kwargs = dict(cfg.pg_conninfo, password=cfg.pg_password.get())
        with psycopg.connect(**kwargs, autocommit=True) as conn:
            conn.execute(f'DROP SCHEMA IF EXISTS "{name}" CASCADE')
