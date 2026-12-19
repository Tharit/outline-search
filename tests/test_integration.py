"""Integration tests: real Postgres + pgvector, stubbed Outline, deterministic fake embedder.

Run with:  scripts/dev-postgres.sh setup && source scripts/dev-test-env.sh && uv run pytest
"""

from __future__ import annotations

import contextlib
import os
from dataclasses import dataclass

import psycopg
import pytest
from conftest import make_config, requires_db
from fakes import FakeEmbedder, FakeOutline

from outline_search.config import Config
from outline_search.db import StartupError, prepare_database
from outline_search.outline import OutlineClient, OutlineError
from outline_search.runtime import make_pool
from outline_search.service import SearchService
from outline_search.store import Store
from outline_search.sync import Indexer

pytestmark = requires_db

ANNA = "Anna likes the living room cooler in the evening."
KITCHEN = "Device light.kitchen_ceiling_2 (Shelly Plus 1PM) controls the kitchen ceiling lamp."


@dataclass
class Env:
    cfg: Config
    outline: FakeOutline
    embedder: FakeEmbedder
    store: Store
    indexer: Indexer
    service: SearchService

    async def titles(self, query: str, **kw) -> list[str]:
        res = await self.service.search(query, **kw)
        return [r["title"] for r in res["results"]]


@contextlib.asynccontextmanager
async def environment(cfg: Config, fake: FakeOutline | None = None):
    search_path = await prepare_database(cfg)
    pool = make_pool(cfg, search_path)
    await pool.open(wait=True)
    fake = fake or FakeOutline()
    client = OutlineClient(
        cfg.outline_api_url, "ol_api_test", transport=fake.transport(), max_attempts=1
    )
    embedder = FakeEmbedder(cfg.embeddings_dim)
    store = Store(pool)
    indexer = Indexer(cfg, store, client, embedder)
    try:
        yield Env(cfg, fake, embedder, store, indexer, SearchService(cfg, store, embedder, indexer))
    finally:
        await client.aclose()
        await pool.close()


@pytest.fixture
async def env(schema):
    async with environment(make_config(DB_SCHEMA=schema)) as e:
        yield e


def seed(fake: FakeOutline) -> dict[str, str]:
    home = fake.add_collection("Home")
    people = fake.add_collection("People")
    ids = {
        "home": home,
        "people": people,
        "anna": fake.add_doc("Preferences", f"# Living room\n{ANNA}", people),
        "kitchen": fake.add_doc("Kitchen", f"# Devices\n{KITCHEN}", home),
        "vacuum": fake.add_doc("Vacuum", "# Roborock\nThe staubsauger runs on Mondays.", home),
        "draft": fake.add_doc("Secret draft", "draft about the thermostat", home, published=False),
    }
    return ids


# ---------------------------------------------------------------------------- sync basics


async def test_stopwords_do_not_drive_full_text_ranking(env):
    """Regression (real wiki, 2026-12-18): 'Tool um hintergrund zu entfernen' ranked a long
    German text high on the full-text side only because it contains 'um' and 'zu'."""
    tools = env.outline.add_doc(
        "Graphic Tools", "Hintergrund entferner: <https://liftapp.example/remove>", None
    )
    filler = " ".join(
        ["Wir haben um eine Aktualisierung gebeten, um das Angebot zu prüfen und zu klären."] * 15
    )
    env.outline.add_doc("Lüftung", filler, None)
    await env.indexer.full_sync()
    hits = await env.store.hits(
        await env.store.text_candidates("Tool um hintergrund zu entfernen", 10, None)
    )
    assert [h.title for h in hits.values()] == ["Graphic Tools"]
    res = await env.service.search("Tool um hintergrund zu entfernen", limit=1)
    assert res["results"][0]["document_id"] == tools


async def test_distinct_terms_beat_repetition(env):
    env.outline.add_doc("Both", "Die Heizung im Wohnzimmer.", None)
    env.outline.add_doc("Repeat", " ".join(["Heizung"] * 40), None)
    await env.indexer.full_sync()
    ids = await env.store.text_candidates("heizung wohnzimmer", 10, None)
    hits = await env.store.hits(ids)
    assert [hits[i].title for i in ids] == ["Both", "Repeat"]


async def test_only_stopwords_means_no_full_text_candidates(env):
    seed(env.outline)
    await env.indexer.full_sync()
    assert await env.store.text_candidates("und zu um the of", 10, None) == []
    # the vector side still answers
    assert (await env.service.search("und zu um the of"))["results"]


async def test_similarity_is_reported_and_min_similarity_filters(env):
    seed(env.outline)
    await env.indexer.full_sync()
    res = await env.service.search("temperature preference", limit=5)
    sims = [r["similarity"] for r in res["results"]]
    assert all(isinstance(s, float) and -1.0 <= s <= 1.0 for s in sims)
    top = res["results"][0]
    assert top["title"] == "Preferences"
    assert top["similarity"] == max(sims)
    others = [s for s in sims[1:]]
    assert others and max(others) < top["similarity"]

    threshold = (top["similarity"] + max(others)) / 2
    filtered = await env.service.search("temperature preference", limit=5, min_similarity=threshold)
    assert [r["title"] for r in filtered["results"]] == ["Preferences"]
    # nothing close enough -> an empty result instead of the least-bad passages
    nothing = await env.service.search("quantum chromodynamics", min_similarity=0.99)
    assert nothing["results"] == []


async def test_text_only_mode_has_no_similarity_and_no_cutoff(env):
    seed(env.outline)
    await env.indexer.full_sync()
    env.embedder.fail = True
    res = await env.service.search("staubsauger", min_similarity=0.9)
    assert res["mode"] == "text_only"
    assert res["results"][0]["title"] == "Vacuum"
    assert res["results"][0]["similarity"] is None


async def test_initial_sync_indexes_published_documents_only(env):
    ids = seed(env.outline)
    stats = await env.indexer.full_sync()
    assert stats.embedded == 3
    states = await env.store.states()
    assert set(states) == {ids["anna"], ids["kitchen"], ids["vacuum"]}
    assert ids["draft"] not in states
    # read-only towards Outline
    assert set(env.outline.calls) <= {"collections.list", "documents.list", "documents.info"}


async def test_search_by_meaning_without_shared_keywords(env):
    seed(env.outline)
    await env.indexer.full_sync()
    res = await env.service.search("temperature preference")
    top = res["results"][0]
    assert top["title"] == "Preferences"
    assert res["mode"] == "hybrid"
    assert top["heading_path"] == "Living room"
    assert top["text"] == ANNA
    assert top["collection_name"] == "People"
    assert top["url"].startswith("https://wiki.example.org/doc/preferences-")
    # nothing lexical in common: full-text alone finds nothing for this query
    assert await env.store.text_candidates("temperature preference", 10, None) == []


async def test_search_by_exact_identifier(env):
    seed(env.outline)
    env.outline.add_doc("Kitchen old", "light.kitchen and ceiling 2 notes, unrelated", None)
    await env.indexer.full_sync()
    res = await env.service.search("light.kitchen_ceiling_2")
    assert res["results"][0]["title"] == "Kitchen"


async def test_collection_filter_restricts_results(env):
    ids = seed(env.outline)
    await env.indexer.full_sync()
    titles = await env.titles("temperature preference", collection_ids=[ids["home"]])
    assert "Preferences" not in titles
    res = await env.service.search("temperature preference", limit=10, collection_ids=[ids["home"]])
    assert {r["collection_id"] for r in res["results"]} <= {ids["home"]}
    assert await env.titles("temperature preference", collection_ids=[ids["people"]]) == [
        "Preferences"
    ]


async def test_exclude_collection_filter(env):
    ids = seed(env.outline)
    loose = env.outline.add_doc("Loose note", "temperature preference without a collection", None)
    await env.indexer.full_sync()
    res = await env.service.search(
        "temperature preference", limit=10, exclude_collection_ids=[ids["people"]]
    )
    found = {r["document_id"] for r in res["results"]}
    assert ids["anna"] not in found
    assert loose in found  # no collection = never excluded
    assert {r["collection_id"] for r in res["results"]} <= {ids["home"], None}
    # include and exclude combine; excluding the only included collection leaves nothing
    assert (
        await env.titles(
            "temperature preference",
            collection_ids=[ids["people"]],
            exclude_collection_ids=[ids["people"]],
        )
        == []
    )
    # full-text side alone honours the exclusion too
    text_hits = await env.store.hits(
        await env.store.text_candidates("staubsauger", 10, None, [ids["home"]])
    )
    assert "Vacuum" not in {h.title for h in text_hits.values()}


async def test_update_is_reflected_and_unchanged_docs_are_not_reembedded(env):
    ids = seed(env.outline)
    await env.indexer.full_sync()
    calls_before = env.embedder.calls
    env.outline.edit(ids["vacuum"], text="# Roborock\nThe vacuum now runs on Fridays.")
    stats = await env.indexer.incremental_sync()
    assert stats.embedded == 1
    assert env.embedder.calls == calls_before + 1
    doc = await env.service.read(ids["vacuum"])
    assert "Fridays" in doc["markdown"]

    # nothing changed -> nothing embedded
    stats = await env.indexer.incremental_sync()
    assert stats.embedded == 0


async def test_metadata_only_change_updates_without_reembedding(env):
    ids = seed(env.outline)
    await env.indexer.full_sync()
    calls_before = env.embedder.calls
    env.outline.edit(ids["vacuum"], collectionId=ids["people"])  # moved, same text
    await env.indexer.incremental_sync()
    assert env.embedder.calls == calls_before
    res = await env.service.search("staubsauger", collection_ids=[ids["people"]])
    assert res["results"][0]["title"] == "Vacuum"


async def test_listing_without_bodies_falls_back_to_documents_info(env):
    seed(env.outline)
    env.outline.include_text_in_list = False
    stats = await env.indexer.full_sync()
    assert stats.embedded == 3
    assert "documents.info" in env.outline.calls


# ---------------------------------------------------------------------------- deletions


async def test_deleted_document_is_reconciled_away(env):
    ids = seed(env.outline)
    await env.indexer.full_sync()
    env.outline.delete(ids["anna"])
    # an incremental poll cannot see deletions...
    await env.indexer.incremental_sync()
    # ...the reconciliation pass removes it
    stats = await env.indexer.full_sync()
    assert stats.removed_ids == [ids["anna"]]
    assert "Preferences" not in await env.titles("temperature preference", limit=10)
    assert await env.service.read(ids["anna"]) is None


async def test_archived_document_is_reconciled_away(env):
    ids = seed(env.outline)
    await env.indexer.full_sync()
    env.outline.archive(ids["kitchen"])
    await env.indexer.full_sync()
    assert ids["kitchen"] not in await env.store.states()


async def test_document_the_key_loses_access_to_is_removed(env):
    ids = seed(env.outline)
    await env.indexer.full_sync()
    env.outline.unreadable.add(ids["anna"])
    await env.indexer.full_sync()
    assert ids["anna"] not in await env.store.states()
    assert "Preferences" not in await env.titles("temperature preference", limit=10)


async def test_moved_into_excluded_collection_is_removed_on_next_poll(schema):
    fake = FakeOutline()
    ids = seed(fake)
    excluded = fake.add_collection("Private")
    cfg = make_config(DB_SCHEMA=schema, OUTLINE_EXCLUDED_COLLECTION_IDS=excluded)
    async with environment(cfg, fake) as env:
        await env.indexer.full_sync()
        assert ids["vacuum"] in await env.store.states()
        fake.edit(ids["vacuum"], collectionId=excluded)
        stats = await env.indexer.incremental_sync()
        assert stats.removed_ids == [ids["vacuum"]]
        assert ids["vacuum"] not in await env.store.states()


async def test_mass_delete_guard_blocks_suspicious_reconcile(env):
    for i in range(12):
        env.outline.add_doc(f"Doc {i}", f"text number {i}", None)
    await env.indexer.full_sync()
    assert await env.store.count_documents() == 12
    for doc_id in list(env.outline.docs)[:10]:
        env.outline.unreadable.add(doc_id)  # e.g. the key lost most of its access by mistake
    stats = await env.indexer.full_sync()
    assert stats.removed == 0
    assert await env.store.count_documents() == 12


async def test_failed_listing_never_deletes(env):
    seed(env.outline)
    await env.indexer.full_sync()
    env.outline.down = True
    with pytest.raises(OutlineError):
        await env.indexer.full_sync()
    assert await env.store.count_documents() == 3


# ---------------------------------------------------------------------------- index-now


async def test_index_now_then_immediate_search(env):
    seed(env.outline)
    await env.indexer.full_sync()
    new = env.outline.add_doc("Memory", "Anna mag es abends im Wohnzimmer kühler.", None)
    assert "Memory" not in await env.titles("Wohnzimmer", limit=50)
    result = await env.service.index_now(new)
    assert (result.document_id, result.status) == (new, "indexed")
    assert (await env.titles("Wohnzimmer"))[0] == "Memory"


async def test_index_now_by_url_id(env):
    seed(env.outline)
    new = env.outline.add_doc("By url id", "findable zebra text", None)
    result = await env.service.index_now(new[:10])
    assert result.document_id == new
    assert (await env.titles("zebra"))[0] == "By url id"


async def test_index_now_removes_gone_archived_or_unreadable(env):
    ids = seed(env.outline)
    await env.indexer.full_sync()
    env.outline.archive(ids["vacuum"])
    assert (await env.service.index_now(ids["vacuum"])).status == "removed"
    env.outline.unreadable.add(ids["kitchen"])
    assert (await env.service.index_now(ids["kitchen"])).status == "removed"
    env.outline.delete(ids["anna"])
    assert (await env.service.index_now(ids["anna"])).status == "removed"
    assert await env.store.count_documents() == 0


async def test_index_now_fails_clearly_when_outline_is_down_and_search_keeps_working(env):
    ids = seed(env.outline)
    await env.indexer.full_sync()
    env.outline.down = True
    with pytest.raises(OutlineError):
        await env.service.index_now(ids["anna"])
    assert (await env.titles("temperature preference"))[0] == "Preferences"
    assert (await env.service.read(ids["anna"]))["title"] == "Preferences"


async def test_reconcile_does_not_delete_documents_indexed_during_the_pass(env):
    """A document written by index-now after a reconcile pass started is missing from that
    pass's (older) listing, but must not be deleted by it."""
    from datetime import timedelta

    seed(env.outline)
    await env.indexer.full_sync()
    late = env.outline.add_doc("Late", "written during a reconcile pass", None)
    await env.service.index_now(late)
    env.outline.unreadable.add(late)  # stands in for "not in this pass's listing"
    async with env.store.pool.connection() as conn:
        cur = await conn.execute("SELECT indexed_at FROM documents WHERE id = %s", (late,))
        (indexed_at,) = await cur.fetchone()

    real_now = env.store.now
    calls = 0

    async def pass_started_before_index_now():
        nonlocal calls
        calls += 1
        return indexed_at - timedelta(seconds=1) if calls == 1 else await real_now()

    env.store.now = pass_started_before_index_now  # type: ignore[method-assign]
    stats = await env.indexer.full_sync()
    assert late not in stats.removed_ids
    assert late in await env.store.states()

    # the next pass (started after the write) does remove it
    env.store.now = real_now  # type: ignore[method-assign]
    stats = await env.indexer.full_sync()
    assert stats.removed_ids == [late]


async def test_older_version_never_overwrites_newer(env):
    ids = seed(env.outline)
    await env.indexer.full_sync()
    from datetime import timedelta

    state = (await env.store.states([ids["anna"]]))[ids["anna"]]
    written = await env.store.upsert_document(
        document_id=ids["anna"],
        title="stale",
        text="stale",
        collection_id=None,
        path="/x",
        updated_at=state.updated_at - timedelta(hours=1),
        chunks=[],
        search_texts=[],
        vectors=[],
    )
    assert written is False
    assert (await env.service.read(ids["anna"]))["title"] == "Preferences"


# ---------------------------------------------------------------------------- degraded modes


async def test_search_falls_back_to_full_text_when_embedder_is_down(env):
    seed(env.outline)
    await env.indexer.full_sync()
    env.embedder.fail = True
    res = await env.service.search("staubsauger")
    assert res["mode"] == "text_only"
    assert res["results"][0]["title"] == "Vacuum"


# ---------------------------------------------------------------------------- startup checks


async def test_database_without_extension_stops_with_instructions(schema):
    cfg = make_config(DB_SCHEMA=schema, PGDATABASE=os.environ["TEST_PGDATABASE_NOVEC"])
    with pytest.raises(StartupError) as exc:
        await prepare_database(cfg)
    msg = str(exc.value)
    assert "not enabled in database 'outline_search_test_novec'" in msg
    assert "psql -d outline_search_test_novec -c 'CREATE EXTENSION vector;'" in msg


async def test_embedding_settings_change_refuses_to_start(schema):
    await prepare_database(make_config(DB_SCHEMA=schema))
    for override in (
        {"EMBEDDINGS_MODEL": "other-model"},
        {"EMBEDDINGS_DIM": "32"},
        {"EMBEDDINGS_QUERY_PREFIX": ""},
    ):
        with pytest.raises(StartupError, match="reindex"):
            await prepare_database(make_config(DB_SCHEMA=schema, **override))


async def test_two_instances_share_one_database(schema):
    other = schema + "_b"
    try:
        fake_a, fake_b = FakeOutline(), FakeOutline()
        fake_a.add_doc("Only A", "alpha content", None)
        fake_b.add_doc("Only B", "beta content", None)
        async with (
            environment(make_config(DB_SCHEMA=schema), fake_a) as a,
            environment(make_config(DB_SCHEMA=other), fake_b) as b,
        ):
            await a.indexer.full_sync()
            await b.indexer.full_sync()
            assert await a.titles("content") == ["Only A"]
            assert await b.titles("content") == ["Only B"]
    finally:
        cfg = make_config()
        with psycopg.connect(
            **cfg.pg_conninfo, password=cfg.pg_password.get(), autocommit=True
        ) as conn:
            conn.execute(f'DROP SCHEMA IF EXISTS "{other}" CASCADE')


def _objects_outside(cfg: Config, schema: str) -> set[tuple[str, str, str]]:
    with psycopg.connect(**cfg.pg_conninfo, password=cfg.pg_password.get()) as conn:
        rows = conn.execute(
            """
            SELECT n.nspname, c.relname, c.relkind::text FROM pg_class c
            JOIN pg_namespace n ON n.oid = c.relnamespace
            WHERE n.nspname NOT IN ('pg_catalog', 'information_schema', 'pg_toast', %s)
              AND n.nspname NOT LIKE 't\\_%%'
            UNION ALL
            SELECT 'schema', nspname, '' FROM pg_namespace
            WHERE nspname NOT LIKE 't\\_%%' AND nspname <> %s
            UNION ALL
            SELECT 'extension', extname, extversion FROM pg_extension
            """,
            (schema, schema),
        ).fetchall()
    return set(rows)


async def test_drop_schema_and_restart_rebuilds_same_index(schema):
    fake = FakeOutline()
    seed(fake)
    cfg = make_config(DB_SCHEMA=schema)
    before_outside = _objects_outside(cfg, schema)

    async def snapshot(env: Env):
        async with env.store.pool.connection() as conn:
            cur = await conn.execute(
                "SELECT d.id::text, c.ord, c.heading_path, c.content, c.embedding::text "
                "FROM chunks c JOIN documents d ON d.id = c.document_id ORDER BY 1, 2"
            )
            return await cur.fetchall()

    async with environment(cfg, fake) as env:
        await env.indexer.full_sync()
        first = await snapshot(env)
    assert first

    with psycopg.connect(
        **cfg.pg_conninfo, password=cfg.pg_password.get(), autocommit=True
    ) as conn:
        conn.execute(f'DROP SCHEMA "{schema}" CASCADE')

    async with environment(cfg, fake) as env:  # "restart": checks + migrations + full sync
        await env.indexer.full_sync()
        assert await snapshot(env) == first

    assert _objects_outside(cfg, schema) == before_outside
