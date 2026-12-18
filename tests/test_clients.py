"""Outline + embeddings clients against mock transports (no network)."""

import httpx
import pytest

from outline_search import outline as outline_mod
from outline_search.embeddings import (
    EmbeddingError,
    EmbeddingInputError,
    OpenAIEmbedder,
    to_pgvector,
)
from outline_search.outline import (
    OutlineAuthError,
    OutlineClient,
    OutlineError,
    OutlineNotAccessible,
)


async def no_sleep(_seconds):
    no_sleep.calls.append(_seconds)


no_sleep.calls = []


def _client(handler, **kw):
    return OutlineClient(
        "http://outline.test",
        "ol_api_test",
        transport=httpx.MockTransport(handler),
        sleep=no_sleep,
        **kw,
    )


async def test_429_waits_for_retry_after_then_succeeds():
    no_sleep.calls.clear()
    responses = iter(
        [
            httpx.Response(429, headers={"Retry-After": "7"}),
            httpx.Response(200, json={"ok": True, "data": {"user": {}}}),
        ]
    )
    client = _client(lambda req: next(responses))
    assert await client.auth_info() == {"user": {}}
    assert no_sleep.calls == [7.0]


async def test_transient_errors_retry_then_give_up():
    attempts = []

    def handler(req):
        attempts.append(1)
        raise httpx.ConnectTimeout("boom", request=req)

    client = _client(handler, max_attempts=3)
    with pytest.raises(OutlineError, match="unreachable"):
        await client.auth_info()
    assert len(attempts) == 3


async def test_auth_and_access_errors_are_distinct():
    client = _client(lambda req: httpx.Response(401))
    with pytest.raises(OutlineAuthError):
        await client.auth_info()
    client = _client(lambda req: httpx.Response(404))
    with pytest.raises(OutlineNotAccessible):
        await client.document("x")


async def test_pagination_walks_all_pages(monkeypatch):
    monkeypatch.setattr(outline_mod, "PAGE_SIZE", 2)
    items = [{"id": f"c{i}", "name": f"n{i}"} for i in range(5)]
    seen_offsets = []

    def handler(req):
        import json

        body = json.loads(req.content)
        seen_offsets.append(body["offset"])
        page = items[body["offset"] : body["offset"] + body["limit"]]
        return httpx.Response(200, json={"ok": True, "data": page})

    client = _client(handler)
    assert await client.collections() == {f"c{i}": f"n{i}" for i in range(5)}
    assert seen_offsets == [0, 2, 4]


async def test_only_read_methods_can_be_called():
    client = _client(lambda req: httpx.Response(200, json={"ok": True}))
    for method in ("documents.create", "documents.update", "documents.delete"):
        with pytest.raises(ValueError, match="non-read"):
            await client.call(method, {})


async def test_api_key_never_in_error_messages():
    def handler(req):
        raise httpx.ConnectError("conn refused", request=req)

    client = _client(handler, max_attempts=1)
    with pytest.raises(OutlineError) as exc:
        await client.auth_info()
    assert "ol_api_test" not in str(exc.value)


def _embedder(handler, dim=3, batch_size=2):
    return OpenAIEmbedder(
        "http://embed.test/v1",
        "m",
        dim,
        batch_size=batch_size,
        transport=httpx.MockTransport(handler),
        sleep=no_sleep,
    )


async def test_embedder_batches_and_orders_by_index():
    batches = []

    def handler(req):
        import json

        inputs = json.loads(req.content)["input"]
        batches.append(inputs)
        data = [{"index": i, "embedding": [float(len(t)), 0.0, 1.0]} for i, t in enumerate(inputs)]
        return httpx.Response(200, json={"data": list(reversed(data))})

    emb = _embedder(handler)
    vectors = await emb.embed(["a", "bb", "ccc"])
    assert batches == [["a", "bb"], ["ccc"]]
    assert [v[0] for v in vectors] == [1.0, 2.0, 3.0]


async def test_embedder_dimension_mismatch_is_an_error():
    emb = _embedder(
        lambda req: httpx.Response(200, json={"data": [{"index": 0, "embedding": [1.0]}]})
    )
    with pytest.raises(EmbeddingError, match="dimension mismatch"):
        await emb.embed(["x"])


async def test_embedder_input_rejection_is_not_retried():
    calls = []

    def handler(req):
        calls.append(1)
        return httpx.Response(400, json={"error": "input too large"})

    emb = _embedder(handler)
    with pytest.raises(EmbeddingInputError):
        await emb.embed(["x"])
    assert len(calls) == 1


def test_pgvector_literal():
    assert to_pgvector([1, 0.5, -2]) == "[1.0,0.5,-2.0]"
