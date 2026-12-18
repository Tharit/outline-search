import pytest
from conftest import base_env

from outline_search.config import ConfigError, Secret, load_config

SECRETS = {
    "OUTLINE_API_KEY": "ol_api_SUPERSECRETVALUE1234567890",
    "PGPASSWORD": "pg-SUPERSECRET-password",
    "API_TOKEN": "tok-SUPERSECRET-" + "z" * 30,
    "EMBEDDINGS_API_KEY": "emb-SUPERSECRET",
}


def test_loads_defaults_and_prefix_newlines():
    cfg = load_config(base_env())
    assert cfg.db_schema == "outline_search"
    assert cfg.poll_interval_seconds == 60
    assert cfg.reconcile_interval_seconds == 900
    assert cfg.embeddings_query_prefix == "Instruct: find passages\nQuery: "
    assert cfg.embeddings_document_prefix == ""
    assert cfg.port == 8000 and cfg.host == "0.0.0.0"


def test_real_newline_in_prefix_is_kept():
    cfg = load_config(base_env(EMBEDDINGS_QUERY_PREFIX="Instruct: x\nQuery: "))
    assert cfg.embeddings_query_prefix == "Instruct: x\nQuery: "


@pytest.mark.parametrize(
    "missing",
    [
        "OUTLINE_API_URL",
        "OUTLINE_API_KEY",
        "PGPASSWORD",
        "PGDATABASE",
        "PGUSER",
        "EMBEDDINGS_BASE_URL",
        "EMBEDDINGS_MODEL",
        "API_TOKEN",
    ],
)
def test_missing_required_variable_is_named(missing):
    env = base_env()
    del env[missing]
    with pytest.raises(ConfigError) as exc:
        load_config(env)
    assert missing in str(exc.value)


def test_short_token_rejected():
    with pytest.raises(ConfigError, match="API_TOKEN must be at least"):
        load_config(base_env(API_TOKEN="short"))


@pytest.mark.parametrize("schema", ["Bad", "1abc", "a-b", "x" * 64, 'a"; drop'])
def test_invalid_schema_rejected(schema):
    with pytest.raises(ConfigError, match="DB_SCHEMA"):
        load_config(base_env(DB_SCHEMA=schema))


def test_excluded_collections_parsed_and_validated():
    a = "5f8d2e1c-0b3a-4f6e-9d7c-1a2b3c4d5e6f"
    cfg = load_config(base_env(OUTLINE_EXCLUDED_COLLECTION_IDS=f" {a.upper()} ,, "))
    assert cfg.excluded_collection_ids == frozenset({a})
    with pytest.raises(ConfigError, match="OUTLINE_EXCLUDED_COLLECTION_IDS"):
        load_config(base_env(OUTLINE_EXCLUDED_COLLECTION_IDS="not-a-uuid"))


def test_secrets_never_appear_in_repr_or_errors():
    cfg = load_config(base_env(**SECRETS))
    text = repr(cfg) + str(cfg)
    for value in SECRETS.values():
        assert value not in text
    assert repr(Secret("abc")) == "Secret('***')"

    # error messages name variables, never values
    for bad in (
        {"EMBEDDINGS_DIM": SECRETS["PGPASSWORD"]},
        {"PORT": SECRETS["API_TOKEN"]},
        {"OUTLINE_API_URL": SECRETS["OUTLINE_API_KEY"]},
    ):
        with pytest.raises(ConfigError) as exc:
            load_config(base_env(**SECRETS, **bad))
        for value in SECRETS.values():
            assert value not in str(exc.value)


def test_public_url_defaults_to_api_url():
    env = base_env()
    del env["OUTLINE_PUBLIC_URL"]
    cfg = load_config(env)
    assert cfg.outline_public_url == "http://outline.test"
