"""Keeps the index in line with Outline: full passes, incremental polls, index-now.

Outline is the source of truth; everything here can be rebuilt from it at any time.
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta

import psycopg

from .chunker import chunk_document, embedding_text
from .config import Config
from .db import META_LAST_SYNC, META_WATERMARK
from .embeddings import Embedder, EmbeddingError, EmbeddingInputError
from .outline import (
    OutlineAuthError,
    OutlineClient,
    OutlineDocument,
    OutlineError,
    OutlineNotAccessible,
)
from .store import Store, StoredState, content_hash

log = logging.getLogger(__name__)

WATERMARK_OVERLAP = timedelta(minutes=5)
MASS_DELETE_MIN_INDEXED = 10


class DocumentSkipped(Exception):
    """This one document could not be indexed now; it keeps its previous index state."""


@dataclass
class SyncStats:
    kind: str
    listed: int = 0
    embedded: int = 0
    unchanged: int = 0
    removed: int = 0
    skipped: int = 0
    removed_ids: list[str] = field(default_factory=list)

    def summary(self) -> str:
        return (
            f"{self.kind} sync: listed={self.listed} embedded={self.embedded} "
            f"unchanged={self.unchanged} removed={self.removed} skipped={self.skipped}"
        )


@dataclass(frozen=True)
class IndexNowResult:
    document_id: str
    status: str  # "indexed" | "unchanged" | "removed"


class Indexer:
    def __init__(
        self, cfg: Config, store: Store, outline: OutlineClient, embedder: Embedder
    ) -> None:
        self.cfg = cfg
        self.store = store
        self.outline = outline
        self.embedder = embedder
        self.collections: dict[str, str] = {}
        self.last_success: datetime | None = None

    # ------------------------------------------------------------------ eligibility

    def eligible(self, doc: OutlineDocument) -> bool:
        return (
            doc.published
            and not doc.archived
            and not doc.deleted
            and not doc.template
            and (
                doc.collection_id is None
                or doc.collection_id not in self.cfg.excluded_collection_ids
            )
        )

    async def _ensure_collection_known(self, collection_id: str | None) -> None:
        if collection_id and collection_id not in self.collections:
            self.collections = await self.outline.collections()
            await self.store.replace_collections(self.collections)

    # ------------------------------------------------------------------ one document

    async def _embed(self, texts: list[str], document_id: str) -> list[list[float]]:
        try:
            return await self.embedder.embed(texts)
        except EmbeddingInputError:
            # find the offending chunk(s): one by one
            vectors: list[list[float]] = []
            for i, text in enumerate(texts):
                try:
                    vectors.extend(await self.embedder.embed([text]))
                except EmbeddingInputError:
                    log.error(
                        "embedding server rejected chunk %d of document %s "
                        "(too long? lower CHUNK_MAX_TOKENS); document not updated",
                        i,
                        document_id,
                    )
                    raise DocumentSkipped(document_id) from None
            return vectors

    async def apply(self, doc: OutlineDocument, state: StoredState | None) -> str:
        """Bring one eligible document up to date. Returns "embedded" or "unchanged"."""
        meta_differs = state is not None and (
            state.collection_id != doc.collection_id or state.path != doc.path
        )
        if state is not None and state.updated_at >= doc.updated_at and not meta_differs:
            return "unchanged"

        if doc.text is None:  # listing came without bodies (older/newer Outline versions)
            try:
                doc = await self.outline.document(doc.id)
            except OutlineNotAccessible:
                raise DocumentSkipped(doc.id) from None
        text = doc.text or ""

        if state is not None and state.content_hash == content_hash(doc.title, text):
            await self.store.update_metadata(
                document_id=doc.id,
                collection_id=doc.collection_id,
                path=doc.path,
                updated_at=doc.updated_at,
            )
            return "unchanged"

        chunks = chunk_document(
            doc.title, text, self.cfg.chunk_max_tokens, self.cfg.embeddings_document_prefix
        )
        texts = [embedding_text(doc.title, c, self.cfg.embeddings_document_prefix) for c in chunks]
        vectors = await self._embed(texts, doc.id)
        search_texts = [f"{doc.title}\n{c.heading_label}\n{c.text}" for c in chunks]
        written = await self.store.upsert_document(
            document_id=doc.id,
            title=doc.title,
            text=text,
            collection_id=doc.collection_id,
            path=doc.path,
            updated_at=doc.updated_at,
            chunks=chunks,
            search_texts=search_texts,
            vectors=vectors,
        )
        if not written:
            log.info("document %s: index already holds a newer version", doc.id)
            return "unchanged"
        return "embedded"

    async def _apply_counted(
        self, doc: OutlineDocument, state: StoredState | None, stats: SyncStats
    ) -> None:
        try:
            result = await self.apply(doc, state)
        except DocumentSkipped:
            stats.skipped += 1
            return
        if result == "embedded":
            stats.embedded += 1
            log.info("indexed document %s", doc.id)
        else:
            stats.unchanged += 1

    # ------------------------------------------------------------------ full pass

    async def full_sync(self) -> SyncStats:
        """List everything, update what changed, remove everything not listed (reconcile)."""
        stats = SyncStats("full")
        started = await self.store.now()
        self.collections = await self.outline.collections()
        await self.store.replace_collections(self.collections)
        stored = await self.store.states()
        seen: set[str] = set()
        newest: datetime | None = None

        # the whole listing must succeed before anything is deleted: an exception here
        # propagates and the deletion step below never runs
        async for doc in self.outline.documents_newest_first():
            stats.listed += 1
            newest = doc.updated_at if newest is None else max(newest, doc.updated_at)
            if not self.eligible(doc):
                continue
            seen.add(doc.id)
            await self._apply_counted(doc, stored.get(doc.id), stats)

        # documents written after this pass started (index-now) are never removed by it
        candidates = await self.store.ids_indexed_before(started)
        stale = candidates - seen
        indexed = len(stored)
        ratio = self.cfg.reconcile_min_ratio
        if (
            stale
            and ratio > 0
            and indexed >= MASS_DELETE_MIN_INDEXED
            and len(seen) < ratio * indexed
        ):
            log.warning(
                "reconcile: Outline listed %d readable documents but the index holds %d "
                "(below RECONCILE_MIN_RATIO=%.2f) — NOT removing %d documents this time. "
                "If this is intended (e.g. a large collection was excluded), run the reindex "
                "command or lower RECONCILE_MIN_RATIO.",
                len(seen),
                indexed,
                ratio,
                len(stale),
            )
        elif stale:
            stats.removed = await self.store.delete_documents(stale)
            stats.removed_ids = sorted(stale)
            log.info("reconcile: removed documents %s", ", ".join(sorted(stale)))

        await self._advance_watermark(newest)
        await self._mark_success()
        log.info(stats.summary())
        return stats

    # ------------------------------------------------------------------ incremental pass

    async def incremental_sync(self) -> SyncStats:
        raw = await self.store.get_meta(META_WATERMARK)
        if raw is None:
            return await self.full_sync()
        watermark = datetime.fromisoformat(raw)
        cutoff = watermark - WATERMARK_OVERLAP
        stats = SyncStats("incremental")
        newest: datetime | None = None
        async for doc in self.outline.documents_newest_first():
            if doc.updated_at < cutoff:
                break
            stats.listed += 1
            newest = doc.updated_at if newest is None else max(newest, doc.updated_at)
            state = (await self.store.states([doc.id])).get(doc.id)
            if not self.eligible(doc):
                # e.g. moved into an excluded collection, unpublished, turned into a template
                if state is not None:
                    stats.removed += await self.store.delete_documents([doc.id])
                    stats.removed_ids.append(doc.id)
                    log.info("removed document %s (no longer eligible)", doc.id)
                continue
            await self._ensure_collection_known(doc.collection_id)
            await self._apply_counted(doc, state, stats)
        await self._advance_watermark(newest)
        await self._mark_success()
        if stats.listed:
            log.info(stats.summary())
        return stats

    async def _advance_watermark(self, newest: datetime | None) -> None:
        if newest is None:
            return
        raw = await self.store.get_meta(META_WATERMARK)
        if raw is not None and datetime.fromisoformat(raw) >= newest:
            return
        await self.store.set_meta(META_WATERMARK, newest.isoformat())

    async def _mark_success(self) -> None:
        self.last_success = await self.store.now()
        await self.store.set_meta(META_LAST_SYNC, self.last_success.isoformat())

    # ------------------------------------------------------------------ index-now

    async def index_now(self, document_id: str) -> IndexNowResult:
        """Fetch one document from Outline and update its index entry before returning.

        Raises OutlineError when Outline cannot be asked (nothing is changed then)."""
        try:
            doc = await self.outline.document(document_id)
        except OutlineNotAccessible:
            await self._delete_if_uuid(document_id)
            return IndexNowResult(document_id, "removed")
        if not self.eligible(doc):
            await self.store.delete_documents([doc.id])
            log.info("index-now: removed document %s (not eligible)", doc.id)
            return IndexNowResult(doc.id, "removed")
        await self._ensure_collection_known(doc.collection_id)
        state = (await self.store.states([doc.id])).get(doc.id)
        result = await self.apply(doc, state)
        log.info("index-now: document %s %s", doc.id, result)
        return IndexNowResult(doc.id, "indexed" if result == "embedded" else "unchanged")

    async def _delete_if_uuid(self, document_id: str) -> None:
        try:
            normalized = str(uuid.UUID(document_id))
        except ValueError:
            return
        if await self.store.delete_documents([normalized]):
            log.info("index-now: removed document %s (gone or not readable)", normalized)

    # ------------------------------------------------------------------ loop

    async def run_forever(self) -> None:
        next_full = 0.0
        while True:
            try:
                if time.monotonic() >= next_full:
                    await self.full_sync()
                    next_full = time.monotonic() + self.cfg.reconcile_interval_seconds
                else:
                    await self.incremental_sync()
            except asyncio.CancelledError:
                raise
            except OutlineAuthError as exc:
                log.error("sync failed: %s — check OUTLINE_API_KEY", exc)
            except (OutlineError, EmbeddingError, DocumentSkipped) as exc:
                log.warning("sync failed, retrying next interval: %s", exc)
            except psycopg.Error as exc:
                log.warning(
                    "sync failed (database), retrying next interval: %s", type(exc).__name__
                )
            except Exception:  # keep the loop alive; the traceback has no document content
                log.exception("unexpected sync error")
            await asyncio.sleep(self.cfg.poll_interval_seconds)
