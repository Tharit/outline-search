"""Test doubles: a stubbed Outline API and a deterministic fake embedder."""

from __future__ import annotations

import hashlib
import json
import math
import re
import uuid
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx

# ---------------------------------------------------------------------------- fake embedder

# Words in one group share an axis, so texts can match "by meaning" without sharing keywords.
CONCEPTS: dict[str, list[str]] = {
    "temperature": [
        "temperature",
        "temperatur",
        "cooler",
        "kühler",
        "warm",
        "warmer",
        "cold",
        "heating",
        "heizung",
        "fresc",
        "thermostat",
    ],
    "preference": [
        "preference",
        "preferences",
        "likes",
        "like",
        "mag",
        "prefers",
        "agrada",
        "vorlieben",
    ],
    "evening": ["evening", "abends", "vespre", "night"],
    "lighting": ["light", "lamp", "lampe", "licht", "ceiling"],
    "vacuum": ["vacuum", "staubsauger", "roborock", "cleaning"],
}
_CONCEPT_OF = {w: i for i, words in enumerate(CONCEPTS.values()) for w in words}
_WORD = re.compile(r"\w+", re.UNICODE)


class FakeEmbedder:
    def __init__(self, dim: int = 64) -> None:
        self.dim = dim
        self.calls = 0
        self.texts: list[str] = []
        self.fail = False

    def vector(self, text: str) -> list[float]:
        v = [0.0] * self.dim
        n_concepts = len(CONCEPTS)
        for word in _WORD.findall(text.lower()):
            if word in _CONCEPT_OF:
                v[_CONCEPT_OF[word]] += 1.0
            else:
                h = int.from_bytes(hashlib.sha256(word.encode()).digest()[:4], "big")
                v[n_concepts + h % (self.dim - n_concepts)] += 0.3
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        from outline_search.embeddings import EmbeddingError

        if self.fail:
            raise EmbeddingError("fake embedder down")
        self.calls += 1
        self.texts.extend(texts)
        return [self.vector(t) for t in texts]

    async def aclose(self) -> None:
        pass


# ---------------------------------------------------------------------------- fake Outline

BASE_TIME = datetime(2026, 12, 1, 12, 0, tzinfo=UTC)


def iso(ts: datetime) -> str:
    return ts.isoformat().replace("+00:00", "Z")


class FakeOutline:
    """In-memory Outline speaking the RPC-style API over an httpx.MockTransport."""

    def __init__(self) -> None:
        self.collections: dict[str, str] = {}
        self.docs: dict[str, dict[str, Any]] = {}
        self.unreadable: set[str] = set()  # documents the key cannot read
        self.calls: list[str] = []
        self.down = False
        self.include_text_in_list = True
        self._clock = BASE_TIME

    # ---- state helpers

    def tick(self) -> datetime:
        self._clock += timedelta(seconds=10)
        return self._clock

    def add_collection(self, name: str) -> str:
        cid = str(uuid.uuid4())
        self.collections[cid] = name
        return cid

    def add_doc(
        self,
        title: str,
        text: str,
        collection_id: str | None,
        *,
        published: bool = True,
        doc_id: str | None = None,
    ) -> str:
        did = doc_id or str(uuid.uuid4())
        now = self.tick()
        self.docs[did] = {
            "id": did,
            "urlId": did[:10],
            "title": title,
            "text": text,
            "collectionId": collection_id,
            "path": f"/doc/{title.lower().replace(' ', '-')}-{did[:10]}",
            "createdAt": iso(now),
            "updatedAt": iso(now),
            "publishedAt": iso(now) if published else None,
            "archivedAt": None,
            "deletedAt": None,
        }
        return did

    def edit(self, doc_id: str, **fields: Any) -> None:
        self.docs[doc_id].update(fields)
        self.docs[doc_id]["updatedAt"] = iso(self.tick())

    def archive(self, doc_id: str) -> None:
        self.edit(doc_id, archivedAt=iso(self._clock))

    def delete(self, doc_id: str) -> None:
        del self.docs[doc_id]

    # ---- transport

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self._handle)

    def _visible(self, doc: dict[str, Any]) -> bool:
        return doc["id"] not in self.unreadable

    def _handle(self, request: httpx.Request) -> httpx.Response:
        if self.down:
            raise httpx.ConnectError("fake outline down", request=request)
        assert request.headers["authorization"] == "Bearer ol_api_test"
        method = request.url.path.rsplit("/", 1)[-1]
        self.calls.append(method)
        body = json.loads(request.content or b"{}")
        if method == "collections.list":
            items = [{"id": k, "name": v} for k, v in self.collections.items()]
            return self._page(items, body)
        if method == "documents.list":
            docs = [
                d
                for d in self.docs.values()
                if self._visible(d) and not d["archivedAt"] and not d["deletedAt"]
            ]
            docs.sort(key=lambda d: d["updatedAt"], reverse=True)
            if not self.include_text_in_list:
                docs = [{k: v for k, v in d.items() if k != "text"} for d in docs]
            return self._page(docs, body)
        if method == "documents.info":
            ref = body.get("id")
            doc = self.docs.get(ref) or next(
                (d for d in self.docs.values() if d["urlId"] == ref), None
            )
            if doc is None:
                return httpx.Response(404, json={"ok": False, "error": "not_found"})
            if not self._visible(doc):
                return httpx.Response(403, json={"ok": False, "error": "authorization_error"})
            return httpx.Response(200, json={"ok": True, "data": doc})
        if method == "auth.info":
            return httpx.Response(200, json={"ok": True, "data": {"user": {}, "team": {}}})
        return httpx.Response(400, json={"ok": False, "error": f"unexpected {method}"})

    @staticmethod
    def _page(items: list[dict[str, Any]], body: dict[str, Any]) -> httpx.Response:
        offset = int(body.get("offset", 0))
        limit = int(body.get("limit", 25))
        return httpx.Response(
            200,
            json={
                "ok": True,
                "data": items[offset : offset + limit],
                "pagination": {"offset": offset, "limit": limit},
            },
        )
