"""OpenAI-compatible /v1/embeddings client (works with llama.cpp's llama-server)."""

from __future__ import annotations

import asyncio
import logging
import math
from collections.abc import Sequence
from typing import Protocol

import httpx

log = logging.getLogger(__name__)


class EmbeddingError(Exception):
    pass


class EmbeddingInputError(EmbeddingError):
    """The server rejected the input itself (e.g. too long) — retrying won't help."""


class Embedder(Protocol):
    dim: int

    async def embed(self, texts: Sequence[str]) -> list[list[float]]: ...

    async def aclose(self) -> None: ...


class OpenAIEmbedder:
    def __init__(
        self,
        base_url: str,
        model: str,
        dim: int,
        *,
        api_key: str = "",
        batch_size: int = 16,
        timeout: float = 120.0,
        max_attempts: int = 4,
        transport: httpx.AsyncBaseTransport | None = None,
        sleep=asyncio.sleep,
    ) -> None:
        headers = {"Content-Type": "application/json", "User-Agent": "outline-search"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        self._client = httpx.AsyncClient(
            base_url=base_url.rstrip("/") + "/",
            headers=headers,
            timeout=timeout,
            transport=transport,
        )
        self.model = model
        self.dim = dim
        self.batch_size = batch_size
        self._max_attempts = max_attempts
        self._sleep = sleep

    async def aclose(self) -> None:
        await self._client.aclose()

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            out.extend(await self._embed_batch(texts[start : start + self.batch_size]))
        return out

    async def _embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        attempt = 0
        while True:
            attempt += 1
            try:
                resp = await self._client.post(
                    "embeddings", json={"model": self.model, "input": list(texts)}
                )
            except httpx.TransportError as exc:
                if attempt >= self._max_attempts:
                    raise EmbeddingError(
                        f"embedding server unreachable: {type(exc).__name__}"
                    ) from None
                await self._sleep(min(30.0, 2.0**attempt))
                continue
            if resp.status_code == 200:
                return self._parse(resp, len(texts))
            if resp.status_code in (400, 413, 422):
                raise EmbeddingInputError(
                    f"embedding server rejected input: HTTP {resp.status_code}"
                )
            if resp.status_code == 429 or resp.status_code >= 500:
                if attempt >= self._max_attempts:
                    raise EmbeddingError(f"embedding server failed: HTTP {resp.status_code}")
                await self._sleep(min(30.0, 2.0**attempt))
                continue
            raise EmbeddingError(f"embedding server failed: HTTP {resp.status_code}")

    def _parse(self, resp: httpx.Response, expected: int) -> list[list[float]]:
        try:
            data = resp.json()["data"]
            items = sorted(data, key=lambda d: d["index"])
            vectors = [[float(x) for x in item["embedding"]] for item in items]
        except (ValueError, KeyError, TypeError):
            raise EmbeddingError("unexpected embeddings response shape") from None
        if len(vectors) != expected:
            raise EmbeddingError(f"expected {expected} embeddings, got {len(vectors)}")
        for v in vectors:
            if len(v) != self.dim:
                raise EmbeddingError(
                    f"embedding dimension mismatch: server returned {len(v)}, "
                    f"EMBEDDINGS_DIM is {self.dim}"
                )
            if not all(math.isfinite(x) for x in v):
                raise EmbeddingError("embedding contains non-finite values")
        return vectors


def to_pgvector(vector: Sequence[float]) -> str:
    """Text literal for a pgvector value (cast with ::vector in SQL)."""
    return "[" + ",".join(repr(float(x)) for x in vector) + "]"
