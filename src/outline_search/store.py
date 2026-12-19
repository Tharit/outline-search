"""Index storage: documents, chunks, collections, and the two candidate searches.

The connection pool's search_path is set to the instance schema (plus pgvector's schema), so
table names are unqualified here.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from psycopg_pool import AsyncConnectionPool

from .chunker import Chunk
from .embeddings import to_pgvector
from .stopwords import STOPWORDS

# tokens that look like identifiers (entity IDs, model numbers, paths): contain a separator
# between word characters, e.g. light.kitchen_ceiling_2, SM-G991B, /dev/ttyUSB0
_IDENTIFIER_RE = re.compile(r"\w+(?:[._:/\-]\w+)+")


def content_hash(title: str, text: str) -> str:
    return hashlib.sha256(f"{title}\x00{text}".encode()).hexdigest()


def identifier_tokens(query: str) -> list[str]:
    return list(dict.fromkeys(_IDENTIFIER_RE.findall(query)))[:10]


def collection_filter(
    column: str,
    include: Sequence[str] | None,
    exclude: Sequence[str] | None,
) -> tuple[str, dict[str, Any]]:
    """`AND …` clause (or "") restricting `column` to `include` and away from `exclude`.

    Chunks without a collection (NULL) never match an include list and always pass an
    exclude list. Named parameters `incl_colls` / `excl_colls`."""
    clause, params = "", {}
    if include:
        clause += f" AND {column} = ANY(%(incl_colls)s::uuid[])"
        params["incl_colls"] = list(include)
    if exclude:
        clause += f" AND ({column} IS NULL OR {column} <> ALL(%(excl_colls)s::uuid[]))"
        params["excl_colls"] = list(exclude)
    return clause, params


@dataclass(frozen=True)
class StoredState:
    content_hash: str
    updated_at: datetime
    collection_id: str | None
    path: str


@dataclass(frozen=True)
class Hit:
    chunk_id: int
    text: str
    heading_path: str
    document_id: str
    title: str
    collection_id: str | None
    collection_name: str | None
    path: str
    updated_at: datetime


@dataclass(frozen=True)
class StoredDocument:
    document_id: str
    title: str
    text: str
    collection_id: str | None
    collection_name: str | None
    path: str
    updated_at: datetime


class Store:
    def __init__(self, pool: AsyncConnectionPool) -> None:
        self.pool = pool

    # ------------------------------------------------------------------ meta

    async def get_meta(self, key: str) -> str | None:
        async with self.pool.connection() as conn:
            cur = await conn.execute("SELECT value FROM meta WHERE key = %s", (key,))
            row = await cur.fetchone()
            return row[0] if row else None

    async def set_meta(self, key: str, value: str) -> None:
        async with self.pool.connection() as conn:
            await conn.execute(
                "INSERT INTO meta (key, value) VALUES (%s, %s) "
                "ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value",
                (key, value),
            )

    async def ping(self) -> bool:
        async with self.pool.connection() as conn:
            await conn.execute("SELECT 1")
        return True

    # ------------------------------------------------------------------ reads for sync

    async def states(self, ids: Iterable[str] | None = None) -> dict[str, StoredState]:
        async with self.pool.connection() as conn:
            if ids is None:
                cur = await conn.execute(
                    "SELECT id::text, content_hash, updated_at, collection_id::text, path "
                    "FROM documents"
                )
            else:
                cur = await conn.execute(
                    "SELECT id::text, content_hash, updated_at, collection_id::text, path "
                    "FROM documents WHERE id = ANY(%s::uuid[])",
                    (list(ids),),
                )
            return {r[0]: StoredState(r[1], r[2], r[3], r[4]) for r in await cur.fetchall()}

    async def count_documents(self) -> int:
        async with self.pool.connection() as conn:
            cur = await conn.execute("SELECT count(*) FROM documents")
            row = await cur.fetchone()
            return int(row[0]) if row else 0

    async def ids_indexed_before(self, ts: datetime) -> set[str]:
        async with self.pool.connection() as conn:
            cur = await conn.execute("SELECT id::text FROM documents WHERE indexed_at < %s", (ts,))
            return {r[0] for r in await cur.fetchall()}

    async def now(self) -> datetime:
        async with self.pool.connection() as conn:
            cur = await conn.execute("SELECT clock_timestamp()")
            row = await cur.fetchone()
            assert row is not None
            return row[0]

    # ------------------------------------------------------------------ writes

    async def replace_collections(self, collections: dict[str, str]) -> None:
        async with self.pool.connection() as conn, conn.transaction():
            await conn.execute("DELETE FROM collections")
            if collections:
                async with conn.cursor() as cur:
                    await cur.executemany(
                        "INSERT INTO collections (id, name) VALUES (%s, %s)",
                        list(collections.items()),
                    )

    async def upsert_collection(self, collection_id: str, name: str) -> None:
        async with self.pool.connection() as conn:
            await conn.execute(
                "INSERT INTO collections (id, name) VALUES (%s, %s) "
                "ON CONFLICT (id) DO UPDATE SET name = EXCLUDED.name",
                (collection_id, name),
            )

    async def upsert_document(
        self,
        *,
        document_id: str,
        title: str,
        text: str,
        collection_id: str | None,
        path: str,
        updated_at: datetime,
        chunks: Sequence[Chunk],
        search_texts: Sequence[str],
        vectors: Sequence[Sequence[float]],
    ) -> bool:
        """Replace a document and its chunks. Returns False (and changes nothing) when the
        index already holds a *newer* version — protects against a slow sync overwriting what
        index-now just wrote."""
        assert len(chunks) == len(vectors) == len(search_texts)
        async with self.pool.connection() as conn, conn.transaction():
            cur = await conn.execute(
                "SELECT updated_at FROM documents WHERE id = %s FOR UPDATE", (document_id,)
            )
            row = await cur.fetchone()
            if row is not None and row[0] > updated_at:
                return False
            await conn.execute(
                """
                INSERT INTO documents
                    (id, collection_id, title, path, text, content_hash, updated_at, indexed_at)
                VALUES (%s, %s, %s, %s, %s, %s, %s, clock_timestamp())
                ON CONFLICT (id) DO UPDATE SET
                    collection_id = EXCLUDED.collection_id, title = EXCLUDED.title,
                    path = EXCLUDED.path, text = EXCLUDED.text,
                    content_hash = EXCLUDED.content_hash, updated_at = EXCLUDED.updated_at,
                    indexed_at = EXCLUDED.indexed_at
                """,
                (
                    document_id,
                    collection_id,
                    title,
                    path,
                    text,
                    content_hash(title, text),
                    updated_at,
                ),
            )
            await conn.execute("DELETE FROM chunks WHERE document_id = %s", (document_id,))
            rows: list[tuple[Any, ...]] = [
                (document_id, collection_id, i, c.heading_label, c.text, st, to_pgvector(v))
                for i, (c, st, v) in enumerate(zip(chunks, search_texts, vectors, strict=True))
            ]
            if rows:
                async with conn.cursor() as cur2:
                    await cur2.executemany(
                        "INSERT INTO chunks (document_id, collection_id, ord, heading_path, "
                        "content, search_text, embedding) "
                        "VALUES (%s, %s, %s, %s, %s, %s, %s::vector)",
                        rows,
                    )
            return True

    async def update_metadata(
        self,
        *,
        document_id: str,
        collection_id: str | None,
        path: str,
        updated_at: datetime,
    ) -> None:
        """Content unchanged: refresh what is not embedded (collection, path, timestamp)."""
        async with self.pool.connection() as conn, conn.transaction():
            await conn.execute(
                "UPDATE documents SET collection_id = %s, path = %s, "
                "updated_at = GREATEST(updated_at, %s), indexed_at = clock_timestamp() "
                "WHERE id = %s",
                (collection_id, path, updated_at, document_id),
            )
            await conn.execute(
                "UPDATE chunks SET collection_id = %s WHERE document_id = %s "
                "AND collection_id IS DISTINCT FROM %s",
                (collection_id, document_id, collection_id),
            )

    async def delete_documents(self, ids: Iterable[str]) -> int:
        ids = list(ids)
        if not ids:
            return 0
        async with self.pool.connection() as conn:
            cur = await conn.execute("DELETE FROM documents WHERE id = ANY(%s::uuid[])", (ids,))
            return cur.rowcount

    # ------------------------------------------------------------------ search

    async def vector_candidates(
        self,
        vector: Sequence[float],
        k: int,
        collection_ids: Sequence[str] | None,
        exclude_collection_ids: Sequence[str] | None = None,
    ) -> list[int]:
        where, params = collection_filter("collection_id", collection_ids, exclude_collection_ids)
        params.update(q=to_pgvector(vector), k=k)
        async with self.pool.connection() as conn, conn.transaction():
            # pgvector >= 0.8: keep scanning the HNSW index until enough rows pass the filter
            # (default in 1.0, explicit here for 0.8.x)
            await conn.execute("SET LOCAL hnsw.iterative_scan = relaxed_order")
            await conn.execute("SET LOCAL hnsw.ef_search = 100")
            cur = await conn.execute(
                f"SELECT id FROM chunks WHERE TRUE {where} "
                "ORDER BY embedding <=> %(q)s::vector LIMIT %(k)s",
                params,
            )
            rows = await cur.fetchall()
            # relaxed_order may return slightly out-of-order rows; re-sort exactly
            ids = [r[0] for r in rows]
            if not ids:
                return []
            cur = await conn.execute(
                "SELECT id FROM chunks WHERE id = ANY(%s) ORDER BY embedding <=> %s::vector, id",
                (ids, params["q"]),
            )
            return [r[0] for r in await cur.fetchall()]

    async def text_candidates(
        self,
        query: str,
        k: int,
        collection_ids: Sequence[str] | None,
        exclude_collection_ids: Sequence[str] | None = None,
    ) -> list[int]:
        """Full-text candidates, `simple` config.

        The query's lexemes minus stopwords (German/English/Catalan) are ORed — natural-
        language queries rarely have all their words in one chunk. Ranking, best first:
        exact matches of identifier-looking tokens (light.kitchen_ceiling_2) as phrases,
        then the number of *distinct* query terms a chunk contains, then ts_rank_cd normalised
        by chunk length (so long texts do not win by repetition)."""
        idents = identifier_tokens(query)
        params: dict[str, Any] = {
            "q": query,
            "k": k,
            "idents": idents,
            "stop": sorted(STOPWORDS),
        }
        where_coll, coll_params = collection_filter(
            "c.collection_id", collection_ids, exclude_collection_ids
        )
        params.update(coll_params)
        stmt = f"""
            WITH terms AS (
                SELECT plainto_tsquery('simple', u.lexeme) AS tq
                FROM unnest(to_tsvector('simple', %(q)s)) AS u
                WHERE u.lexeme <> ALL(%(stop)s::text[])
            ),
            anyq AS (
                SELECT string_agg(tq::text, ' | ')::tsquery AS q
                FROM terms WHERE tq::text <> ''
            ),
            p AS (
                SELECT phraseto_tsquery('simple', t) AS pq
                FROM unnest(%(idents)s::text[]) AS t
            )
            SELECT c.id
            FROM chunks c, anyq
            WHERE anyq.q IS NOT NULL AND c.tsv @@ anyq.q {where_coll}
            ORDER BY
                (SELECT count(*) FROM p WHERE c.tsv @@ p.pq) DESC,
                (SELECT count(*) FROM terms WHERE c.tsv @@ terms.tq) DESC,
                ts_rank_cd(c.tsv, anyq.q, 1) DESC,
                c.id
            LIMIT %(k)s
        """
        async with self.pool.connection() as conn:
            cur = await conn.execute(stmt, params)
            return [r[0] for r in await cur.fetchall()]

    async def similarities(
        self, chunk_ids: Sequence[int], vector: Sequence[float]
    ) -> dict[int, float]:
        """Cosine similarity between the query vector and each chunk (1 = same direction)."""
        if not chunk_ids:
            return {}
        async with self.pool.connection() as conn:
            cur = await conn.execute(
                "SELECT id, 1 - (embedding <=> %s::vector) FROM chunks WHERE id = ANY(%s)",
                (to_pgvector(vector), list(chunk_ids)),
            )
            return {r[0]: float(r[1]) for r in await cur.fetchall()}

    async def hits(self, chunk_ids: Sequence[int]) -> dict[int, Hit]:
        if not chunk_ids:
            return {}
        async with self.pool.connection() as conn:
            cur = await conn.execute(
                """
                SELECT c.id, c.content, c.heading_path, d.id::text, d.title,
                       d.collection_id::text, col.name, d.path, d.updated_at
                FROM chunks c
                JOIN documents d ON d.id = c.document_id
                LEFT JOIN collections col ON col.id = d.collection_id
                WHERE c.id = ANY(%s)
                """,
                (list(chunk_ids),),
            )
            return {r[0]: Hit(*r) for r in await cur.fetchall()}

    async def document(self, document_id: str) -> StoredDocument | None:
        async with self.pool.connection() as conn:
            cur = await conn.execute(
                """
                SELECT d.id::text, d.title, d.text, d.collection_id::text, col.name,
                       d.path, d.updated_at
                FROM documents d LEFT JOIN collections col ON col.id = d.collection_id
                WHERE d.id = %s
                """,
                (document_id,),
            )
            row = await cur.fetchone()
            return StoredDocument(*row) if row else None
