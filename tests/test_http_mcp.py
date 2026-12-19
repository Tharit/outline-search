"""HTTP API + MCP over the real ASGI app (Starlette TestClient runs the lifespan)."""

from __future__ import annotations

import contextlib

import pytest
from conftest import TEST_TOKEN, make_config, requires_db
from fakes import FakeEmbedder, FakeOutline
from starlette.testclient import TestClient

from outline_search.app import AppState, create_app
from outline_search.db import prepare_database
from outline_search.outline import OutlineClient
from outline_search.runtime import make_pool
from outline_search.service import SearchService
from outline_search.store import Store
from outline_search.sync import Indexer

pytestmark = requires_db

AUTH = {"Authorization": f"Bearer {TEST_TOKEN}"}
MCP_HEADERS = {
    **AUTH,
    "Accept": "application/json, text/event-stream",
    "Content-Type": "application/json",
}


@pytest.fixture
def client(schema):
    cfg = make_config(DB_SCHEMA=schema)
    fake = FakeOutline()
    people = fake.add_collection("People")
    fake.add_doc(
        "Preferences", "# Living room\nAnna likes the living room cooler in the evening.", people
    )
    fake.add_doc("Kitchen", "# Devices\nDevice light.kitchen_ceiling_2 controls the lamp.", None)

    @contextlib.asynccontextmanager
    async def build_state():
        search_path = await prepare_database(cfg)
        pool = make_pool(cfg, search_path)
        await pool.open(wait=True)
        outline = OutlineClient(
            cfg.outline_api_url, "ol_api_test", transport=fake.transport(), max_attempts=2
        )
        embedder = FakeEmbedder(cfg.embeddings_dim)
        store = Store(pool)
        indexer = Indexer(cfg, store, outline, embedder)
        await indexer.full_sync()
        try:
            yield AppState(cfg, store, SearchService(cfg, store, embedder, indexer), indexer)
        finally:
            await outline.aclose()
            await pool.close()

    with TestClient(create_app(cfg, build_state)) as c:
        c.fake = fake
        yield c


def mcp_call(client, tool: str, arguments: dict, headers=MCP_HEADERS):
    return client.post(
        "/mcp",
        headers=headers,
        json={
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": tool, "arguments": arguments},
        },
    )


def mcp_result(resp) -> dict:
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert "error" not in body, body
    result = body["result"]
    assert not result.get("isError"), result
    return result["structuredContent"]


def test_healthz_is_public_and_reports_sync(client):
    resp = client.get("/healthz")
    assert resp.status_code == 200
    body = resp.json()
    assert body["database"] == "ok"
    assert body["last_sync"] is not None
    assert set(body) == {"status", "database", "last_sync", "version"}  # no content


@pytest.mark.parametrize(
    "headers", [{}, {"Authorization": "Bearer wrong"}, {"Authorization": TEST_TOKEN}]
)
def test_everything_else_requires_the_token(client, headers):
    for path in ("/search", "/read", "/index"):
        assert client.post(path, json={"query": "x"}, headers=headers).status_code == 401
    resp = mcp_call(
        client,
        "search",
        {"query": "x"},
        headers={**headers, "Accept": "application/json, text/event-stream"},
    )
    assert resp.status_code == 401


def test_http_and_mcp_return_the_same_results(client):
    for args in (
        {"query": "temperature preference"},
        {"query": "light.kitchen_ceiling_2", "limit": 3},
    ):
        http = client.post("/search", json=args, headers=AUTH)
        assert http.status_code == 200
        assert mcp_result(mcp_call(client, "search", args)) == http.json()
        assert http.json()["results"]

    doc_id = client.post("/search", json={"query": "temperature preference"}, headers=AUTH).json()[
        "results"
    ][0]["document_id"]
    http_doc = client.post("/read", json={"document_id": doc_id}, headers=AUTH).json()
    assert mcp_result(mcp_call(client, "read_doc", {"document_id": doc_id})) == http_doc
    assert http_doc["markdown"].startswith("# Living room")


def test_mcp_lists_only_search_and_read_doc(client):
    resp = client.post(
        "/mcp", headers=MCP_HEADERS, json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"}
    )
    assert resp.status_code == 200, resp.text
    tools = {t["name"]: t for t in resp.json()["result"]["tools"]}
    assert set(tools) == {"search", "read_doc"}
    assert "exact identifiers" in tools["search"]["description"]
    assert "read_doc" in tools["search"]["description"]


def test_http_validation_errors(client):
    assert client.post("/search", json={}, headers=AUTH).status_code == 400
    assert client.post("/search", json={"query": "x", "limit": 0}, headers=AUTH).status_code == 400
    assert (
        client.post(
            "/search", json={"query": "x", "collection_ids": ["nope"]}, headers=AUTH
        ).status_code
        == 400
    )
    assert (
        client.post(
            "/search", json={"query": "x", "exclude_collection_ids": "nope"}, headers=AUTH
        ).status_code
        == 400
    )
    assert client.post("/search", content=b"not json", headers=AUTH).status_code == 400
    assert (
        client.post(
            "/read", json={"document_id": "00000000-0000-0000-0000-000000000000"}, headers=AUTH
        ).status_code
        == 404
    )
    resp = mcp_call(client, "read_doc", {"document_id": "00000000-0000-0000-0000-000000000000"})
    assert resp.json()["result"]["isError"] is True


def test_http_index_now_then_search(client):
    new = client.fake.add_doc("Memory", "Der Staubsauger fährt dienstags.", None)
    resp = client.post("/index", json={"document_id": new}, headers=AUTH)
    assert resp.json() == {"document_id": new, "status": "indexed"}
    hits = client.post("/search", json={"query": "Staubsauger"}, headers=AUTH).json()["results"]
    assert hits[0]["document_id"] == new

    client.fake.down = True
    resp = client.post("/index", json={"document_id": new}, headers=AUTH)
    assert resp.status_code == 503
    assert "unreachable" in resp.json()["error"]
    # search keeps working from the index
    assert client.post("/search", json={"query": "Staubsauger"}, headers=AUTH).status_code == 200


def test_index_now_is_not_exposed_over_mcp(client):
    resp = mcp_call(client, "index", {"document_id": "x"})
    body = resp.json()
    assert "error" in body or body["result"].get("isError") is True


def test_min_similarity_over_http_and_mcp(client):
    args = {"query": "temperature preference", "limit": 5, "min_similarity": 0.3}
    http = client.post("/search", json=args, headers=AUTH)
    assert http.status_code == 200
    assert all(r["similarity"] >= 0.3 for r in http.json()["results"])
    assert mcp_result(mcp_call(client, "search", args)) == http.json()
    bad = client.post("/search", json={"query": "x", "min_similarity": 2}, headers=AUTH)
    assert bad.status_code == 400
