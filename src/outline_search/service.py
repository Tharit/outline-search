"""The operations both interfaces expose. HTTP and MCP are thin layers over these."""

from __future__ import annotations

import logging
import uuid
from collections.abc import Sequence
from typing import Any

from .config import Config
from .embeddings import Embedder, EmbeddingError
from .fusion import reciprocal_rank_fusion
from .store import Hit, Store, StoredDocument
from .sync import Indexer, IndexNowResult

log = logging.getLogger(__name__)

DEFAULT_LIMIT = 5
MAX_LIMIT = 50
MAX_QUERY_CHARS = 2000
MAX_COLLECTION_IDS = 100
CANDIDATES_MIN = 50


class InvalidRequest(ValueError):
    pass


def normalize_document_id(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise InvalidRequest("document_id is required")
    try:
        return str(uuid.UUID(value.strip()))
    except ValueError:
        raise InvalidRequest("document_id must be a document UUID") from None


def normalize_collection_ids(value: Any, name: str = "collection_ids") -> list[str] | None:
    """None/empty means "no filter"; otherwise a de-duplicated list of UUIDs."""
    if value is None:
        return None
    if isinstance(value, str) or not isinstance(value, Sequence):
        raise InvalidRequest(f"{name} must be a list of collection UUIDs")
    if len(value) > MAX_COLLECTION_IDS:
        raise InvalidRequest(f"at most {MAX_COLLECTION_IDS} {name}")
    out: list[str] = []
    for item in value:
        try:
            normalized = str(uuid.UUID(str(item)))
        except ValueError:
            raise InvalidRequest(f"{name} must be a list of collection UUIDs") from None
        if normalized not in out:
            out.append(normalized)
    return out or None


def normalize_limit(value: Any) -> int:
    if value is None:
        return DEFAULT_LIMIT
    if isinstance(value, bool) or not isinstance(value, int):
        raise InvalidRequest("limit must be an integer")
    if not 1 <= value <= MAX_LIMIT:
        raise InvalidRequest(f"limit must be between 1 and {MAX_LIMIT}")
    return value


def normalize_min_similarity(value: Any) -> float:
    """0 (default) means no cut-off."""
    if value is None:
        return 0.0
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise InvalidRequest("min_similarity must be a number between 0 and 1")
    if not 0.0 <= float(value) <= 1.0:
        raise InvalidRequest("min_similarity must be a number between 0 and 1")
    return float(value)


def normalize_query(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise InvalidRequest("query is required")
    if len(value) > MAX_QUERY_CHARS:
        raise InvalidRequest(f"query must be at most {MAX_QUERY_CHARS} characters")
    return value.strip()


class SearchService:
    def __init__(self, cfg: Config, store: Store, embedder: Embedder, indexer: Indexer) -> None:
        self.cfg = cfg
        self.store = store
        self.embedder = embedder
        self.indexer = indexer

    def _url(self, path: str) -> str:
        if not path:
            return ""
        return self.cfg.outline_public_url + (path if path.startswith("/") else "/" + path)

    def _hit_dict(self, hit: Hit, score: float, similarity: float | None) -> dict[str, Any]:
        return {
            "text": hit.text,
            "title": hit.title,
            "heading_path": hit.heading_path,
            "document_id": hit.document_id,
            "collection_id": hit.collection_id,
            "collection_name": hit.collection_name,
            "url": self._url(hit.path),
            "updated_at": hit.updated_at.isoformat(),
            "score": round(score, 6),
            "similarity": None if similarity is None else round(similarity, 4),
        }

    def _document_dict(self, doc: StoredDocument) -> dict[str, Any]:
        return {
            "document_id": doc.document_id,
            "title": doc.title,
            "markdown": doc.text,
            "collection_id": doc.collection_id,
            "collection_name": doc.collection_name,
            "url": self._url(doc.path),
            "updated_at": doc.updated_at.isoformat(),
        }

    async def search(
        self,
        query: Any,
        limit: Any = None,
        collection_ids: Any = None,
        min_similarity: Any = None,
        exclude_collection_ids: Any = None,
    ) -> dict[str, Any]:
        """Hybrid search. `score` (rank fusion) orders the results; `similarity` (cosine,
        query vs. chunk) says how close each one is and is what `min_similarity` filters on.
        Without a query vector (embedding server down) similarity is null and no cut-off is
        applied — `mode` tells the caller. `collection_ids` restricts the search to those
        collections, `exclude_collection_ids` leaves those out (both may be combined)."""
        query = normalize_query(query)
        limit = normalize_limit(limit)
        collections = normalize_collection_ids(collection_ids)
        excluded = normalize_collection_ids(exclude_collection_ids, "exclude_collection_ids")
        threshold = normalize_min_similarity(min_similarity)
        k = max(CANDIDATES_MIN, limit * 5)

        mode = "hybrid"
        qvec: list[float] | None = None
        rankings: list[list[int]] = []
        try:
            [qvec] = await self.embedder.embed([self.cfg.embeddings_query_prefix + query])
            rankings.append(await self.store.vector_candidates(qvec, k, collections, excluded))
        except EmbeddingError as exc:
            # keep answering from full-text alone rather than failing the caller
            log.warning("query embedding failed, full-text only: %s", exc)
            mode = "text_only"
            qvec = None
        rankings.append(await self.store.text_candidates(query, k, collections, excluded))

        fused = reciprocal_rank_fusion(rankings)
        sims: dict[int, float] = {}
        if qvec is not None:
            sims = await self.store.similarities([cid for cid, _ in fused], qvec)
            if threshold > 0:
                fused = [(cid, sc) for cid, sc in fused if sims.get(cid, -1.0) >= threshold]
        fused = fused[:limit]
        hits = await self.store.hits([chunk_id for chunk_id, _ in fused])
        results = [
            self._hit_dict(hits[cid], score, sims.get(cid) if qvec is not None else None)
            for cid, score in fused
            if cid in hits
        ]
        return {"results": results, "mode": mode}

    async def read(self, document_id: Any) -> dict[str, Any] | None:
        doc = await self.store.document(normalize_document_id(document_id))
        return self._document_dict(doc) if doc else None

    async def index_now(self, document_id: Any) -> IndexNowResult:
        if not isinstance(document_id, str) or not document_id.strip():
            raise InvalidRequest("document_id is required")
        # Outline accepts a UUID or a urlId here
        return await self.indexer.index_now(document_id.strip())
