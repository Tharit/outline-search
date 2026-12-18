"""Read-only Outline API client.

Only read methods can be called (READ_METHODS); the sync uses collections.list,
documents.list and documents.info — the three route scopes an API key needs.
Handles pagination, 429 with Retry-After, timeouts and transient failures.
"""

from __future__ import annotations

import asyncio
import logging
import random
from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import httpx

log = logging.getLogger(__name__)

PAGE_SIZE = 100
MAX_RETRY_AFTER_SECONDS = 300.0
READ_METHODS = frozenset({"auth.info", "collections.list", "documents.list", "documents.info"})


class OutlineError(Exception):
    """Outline unreachable or returned an unexpected error."""


class OutlineAuthError(OutlineError):
    """The API key was rejected (401). Never treated as "documents are gone"."""


class OutlineNotAccessible(OutlineError):
    """The document does not exist or the key cannot read it (403/404)."""


@dataclass(frozen=True)
class OutlineDocument:
    id: str
    title: str
    text: str | None  # None when the listing did not include the body
    collection_id: str | None
    path: str
    updated_at: datetime
    published: bool
    archived: bool
    deleted: bool
    template: bool

    @classmethod
    def from_api(cls, data: dict[str, Any]) -> OutlineDocument:
        path = data.get("path") or data.get("url") or ""
        return cls(
            id=str(data["id"]),
            title=str(data.get("title") or ""),
            text=data.get("text") if isinstance(data.get("text"), str) else None,
            collection_id=data.get("collectionId") or None,
            path=str(path),
            updated_at=_parse_ts(data["updatedAt"]),
            published=bool(data.get("publishedAt")),
            archived=bool(data.get("archivedAt")),
            deleted=bool(data.get("deletedAt")),
            template=bool(data.get("template")),
        )


def _parse_ts(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


class OutlineClient:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        *,
        timeout: float = 30.0,
        max_attempts: int = 5,
        transport: httpx.AsyncBaseTransport | None = None,
        sleep=asyncio.sleep,
    ) -> None:
        self._client = httpx.AsyncClient(
            base_url=base_url.rstrip("/") + "/api/",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "Accept": "application/json",
                "User-Agent": "outline-search",
            },
            timeout=timeout,
            transport=transport,
        )
        self._max_attempts = max_attempts
        self._sleep = sleep

    async def aclose(self) -> None:
        await self._client.aclose()

    async def call(self, method: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        if method not in READ_METHODS:  # read-only by construction
            raise ValueError(f"refusing to call non-read Outline method {method}")
        attempt = 0
        while True:
            attempt += 1
            try:
                resp = await self._client.post(method, json=payload or {})
            except httpx.TransportError as exc:
                if attempt >= self._max_attempts:
                    raise OutlineError(
                        f"Outline unreachable ({method}): {type(exc).__name__}"
                    ) from None
                await self._sleep(self._backoff(attempt))
                continue

            if resp.status_code == 200:
                try:
                    body = resp.json()
                except ValueError:
                    raise OutlineError(f"Outline returned non-JSON for {method}") from None
                return body
            if resp.status_code == 401:
                raise OutlineAuthError("Outline rejected the API key (401)")
            if resp.status_code in (403, 404):
                raise OutlineNotAccessible(f"{method}: {resp.status_code}")
            if resp.status_code == 429 or resp.status_code >= 500:
                if attempt >= self._max_attempts:
                    raise OutlineError(f"Outline {method} failed with HTTP {resp.status_code}")
                delay = self._retry_after(resp) if resp.status_code == 429 else None
                await self._sleep(delay if delay is not None else self._backoff(attempt))
                continue
            raise OutlineError(f"Outline {method} failed with HTTP {resp.status_code}")

    @staticmethod
    def _backoff(attempt: int) -> float:
        return min(30.0, 0.5 * 2 ** (attempt - 1)) + random.uniform(0, 0.25)

    @staticmethod
    def _retry_after(resp: httpx.Response) -> float | None:
        raw = resp.headers.get("Retry-After")
        if raw is None:
            return None
        try:
            return max(0.0, min(MAX_RETRY_AFTER_SECONDS, float(raw)))
        except ValueError:
            return None

    async def _paginate(
        self, method: str, payload: dict[str, Any]
    ) -> AsyncIterator[dict[str, Any]]:
        offset = 0
        while True:
            body = await self.call(method, {**payload, "limit": PAGE_SIZE, "offset": offset})
            data = body.get("data")
            if not isinstance(data, list):
                raise OutlineError(f"unexpected {method} response shape")
            for item in data:
                yield item
            if len(data) < PAGE_SIZE:
                return
            offset += len(data)

    async def auth_info(self) -> dict[str, Any]:
        return (await self.call("auth.info")).get("data") or {}

    async def collections(self) -> dict[str, str]:
        """collection id -> name, for every collection the key can read."""
        out: dict[str, str] = {}
        async for item in self._paginate("collections.list", {}):
            out[str(item["id"])] = str(item.get("name") or "")
        return out

    async def documents_newest_first(self) -> AsyncIterator[OutlineDocument]:
        """Every document the key can list, most recently updated first.

        No status filters are sent (they changed between Outline versions); drafts, archived,
        deleted and templates are filtered by the caller.
        """
        async for item in self._paginate(
            "documents.list", {"sort": "updatedAt", "direction": "DESC"}
        ):
            yield OutlineDocument.from_api(item)

    async def document(self, document_id: str) -> OutlineDocument:
        body = await self.call("documents.info", {"id": document_id})
        data = body.get("data")
        if not isinstance(data, dict):
            raise OutlineError("unexpected documents.info response shape")
        return OutlineDocument.from_api(data)
