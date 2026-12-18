"""Wires config -> pool, clients, indexer, service; runs the sync loop in the background."""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import AsyncIterator

from psycopg_pool import AsyncConnectionPool

from .app import AppState
from .config import Config
from .db import connect_kwargs
from .embeddings import OpenAIEmbedder
from .outline import OutlineClient
from .service import SearchService
from .store import Store
from .sync import Indexer

log = logging.getLogger(__name__)

SHUTDOWN_GRACE_SECONDS = 3.0


def make_pool(cfg: Config, search_path: str) -> AsyncConnectionPool:
    return AsyncConnectionPool(
        kwargs={**connect_kwargs(cfg, search_path), "autocommit": True},
        min_size=1,
        max_size=5,
        open=False,
        name="outline-search",
    )


def make_clients(cfg: Config) -> tuple[OutlineClient, OpenAIEmbedder]:
    outline = OutlineClient(cfg.outline_api_url, cfg.outline_api_key.get())
    embedder = OpenAIEmbedder(
        cfg.embeddings_base_url,
        cfg.embeddings_model,
        cfg.embeddings_dim,
        api_key=cfg.embeddings_api_key.get(),
        batch_size=cfg.embeddings_batch_size,
        timeout=cfg.embeddings_timeout_seconds,
    )
    return outline, embedder


@contextlib.asynccontextmanager
async def components(cfg: Config, search_path: str) -> AsyncIterator[AppState]:
    """Pool + clients + indexer + service, without the background loop (used by reindex)."""
    pool = make_pool(cfg, search_path)
    await pool.open(wait=True, timeout=30)
    outline, embedder = make_clients(cfg)
    try:
        store = Store(pool)
        indexer = Indexer(cfg, store, outline, embedder)
        service = SearchService(cfg, store, embedder, indexer)
        yield AppState(cfg=cfg, store=store, service=service, indexer=indexer)
    finally:
        await outline.aclose()
        await embedder.aclose()
        await pool.close()


@contextlib.asynccontextmanager
async def serving_state(cfg: Config, search_path: str) -> AsyncIterator[AppState]:
    async with components(cfg, search_path) as state:
        task = asyncio.create_task(state.indexer.run_forever(), name="sync-loop")
        try:
            yield state
        finally:
            task.cancel()
            # an in-flight transaction is rolled back when its connection is returned/closed
            with contextlib.suppress(asyncio.CancelledError, TimeoutError, Exception):
                await asyncio.wait_for(task, timeout=SHUTDOWN_GRACE_SECONDS)
            log.info("sync loop stopped")
