from conftest import make_config

from outline_search.db import (
    META_DIM,
    META_DOCUMENT_PREFIX,
    META_MODEL,
    META_QUERY_PREFIX,
    ExtensionState,
    configured_embedding_meta,
    embedding_meta_mismatch,
    evaluate_extension,
    mismatch_message,
    parse_version,
    search_path_for,
)


def test_pgvector_not_installed_on_server():
    msg = evaluate_extension(ExtensionState(None, None, None), "mydb")
    assert msg is not None
    assert "not installed on the Postgres server" in msg
    assert "stock 'postgres' image does not ship pgvector" in msg
    assert "psql -d mydb -c 'CREATE EXTENSION vector;'" in msg


def test_pgvector_available_but_not_enabled_is_left_to_create_attempt():
    assert evaluate_extension(ExtensionState(None, None, "1.0.0"), "mydb") is None


def test_pgvector_too_old_with_newer_available():
    msg = evaluate_extension(ExtensionState("0.7.4", "public", "1.0.0"), "mydb")
    assert msg is not None and ">= 0.8.0" in msg
    assert "ALTER EXTENSION vector UPDATE" in msg
    assert "already ships a newer pgvector" in msg


def test_pgvector_too_old_without_newer_available():
    msg = evaluate_extension(ExtensionState("0.5.1", "public", "0.5.1"), "mydb")
    assert msg is not None and "Upgrade pgvector on the server" in msg


def test_pgvector_recent_enough():
    assert evaluate_extension(ExtensionState("0.8.0", "public", "0.8.0"), "db") is None
    assert evaluate_extension(ExtensionState("1.0.0", "public", "1.0.0"), "db") is None


def test_parse_version():
    assert parse_version("0.8.6") == (0, 8, 6)
    assert parse_version("1.0") == (1, 0, 0)
    assert parse_version("1.0.1dev") == (1, 0, 1)


def test_embedding_meta_fresh_index_adopts_config():
    cfg = make_config()
    assert embedding_meta_mismatch({}, configured_embedding_meta(cfg)) == []


def test_embedding_meta_detects_each_difference():
    cfg = make_config()
    configured = configured_embedding_meta(cfg)
    for key, other in (
        (META_MODEL, "bge-m3"),
        (META_DIM, "1024"),
        (META_QUERY_PREFIX, ""),
        (META_DOCUMENT_PREFIX, "passage: "),
    ):
        stored = dict(configured, **{key: other})
        assert embedding_meta_mismatch(stored, configured) == [key]


def test_mismatch_message_tells_to_reindex():
    cfg = make_config()
    stored = dict(configured_embedding_meta(cfg), **{META_MODEL: "bge-m3", META_DIM: "1024"})
    keys = embedding_meta_mismatch(stored, configured_embedding_meta(cfg))
    msg = mismatch_message(cfg, stored, keys)
    assert "'bge-m3'" in msg and "'fake-embedder'" in msg
    assert "python -m outline_search reindex" in msg


def test_search_path_quoting():
    assert search_path_for("s", "public") == '"s","public"'
    assert search_path_for("s", "s") == '"s"'
    assert search_path_for("s", 'we"ird') == '"s","we""ird"'
