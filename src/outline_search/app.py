"""HTTP API + MCP (Streamable HTTP, stateless) in one Starlette app, behind one bearer token."""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import json
import logging
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Annotated, Any

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.streamable_http_manager import StreamableHTTPASGIApp
from mcp.server.transport_security import TransportSecuritySettings
from pydantic import Field
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route
from starlette.types import ASGIApp, Receive, Scope, Send

from . import __version__
from .config import Config
from .embeddings import EmbeddingError
from .outline import OutlineAuthError, OutlineError
from .service import InvalidRequest, SearchService
from .store import Store
from .sync import DocumentSkipped, Indexer

log = logging.getLogger(__name__)

MAX_BODY_BYTES = 64 * 1024
PUBLIC_PATHS = frozenset({"/healthz"})

MCP_INSTRUCTIONS = (
    "Search the household's Outline wiki: documentation about the home, its devices and "
    "automations, people's preferences and routines, and notes. Use `search` first; use "
    "`read_doc` when a returned passage is not enough. The wiki is mostly German and English, "
    "some Catalan; queries in any of these work."
)

SEARCH_DESCRIPTION = (
    "Search the household's Outline wiki (home documentation, devices and automations, "
    "people's preferences and routines, notes). Hybrid search: it understands meaning "
    "(a query like 'temperature preference' finds 'Anna likes the living room cooler in the "
    "evening', also across German/English/Catalan) and also matches exact identifiers such as "
    "entity IDs, device names and model numbers. Returns the best-matching passages with "
    "document title, heading path, document_id, collection, URL and last-updated time, "
    "ordered by `score`. `similarity` (0-1) says how close each passage is to the query: "
    "low values mean nothing really relevant was found, so don't rely on such passages. "
    "Use min_similarity to drop weak matches. Passages are excerpts; call read_doc with a "
    "document_id when you need the full document."
)

READ_DESCRIPTION = (
    "Return the full markdown of one wiki document by its document_id (from a search result), "
    "with title, collection, URL and last-updated time. Use it when a search passage is not "
    "enough to answer."
)


@dataclass
class AppState:
    cfg: Config
    store: Store
    service: SearchService
    indexer: Indexer


# --------------------------------------------------------------------------- auth


class BearerAuthMiddleware:
    """Every HTTP request except PUBLIC_PATHS needs `Authorization: Bearer <API_TOKEN>`."""

    def __init__(self, app: ASGIApp, token: str) -> None:
        self.app = app
        self._token = token.encode()

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope.get("path") in PUBLIC_PATHS:
            await self.app(scope, receive, send)
            return
        supplied = b""
        for name, value in scope.get("headers", []):
            if name == b"authorization":
                if value[:7].lower() == b"bearer ":
                    supplied = value[7:].strip()
                break
        if not supplied or not hmac.compare_digest(supplied, self._token):
            resp = JSONResponse(
                {"error": "unauthorized"},
                status_code=401,
                headers={"WWW-Authenticate": "Bearer"},
            )
            await resp(scope, receive, send)
            return
        await self.app(scope, receive, send)


# --------------------------------------------------------------------------- HTTP handlers


def _state(request: Request) -> AppState:
    return request.app.state.app_state


async def _json_body(request: Request) -> dict[str, Any]:
    body = await request.body()
    if len(body) > MAX_BODY_BYTES:
        raise InvalidRequest("request body too large")
    try:
        data = json.loads(body or b"{}")
    except ValueError:
        raise InvalidRequest("body must be JSON") from None
    if not isinstance(data, dict):
        raise InvalidRequest("body must be a JSON object")
    return data


def _bad_request(exc: Exception) -> JSONResponse:
    return JSONResponse({"error": str(exc)}, status_code=400)


async def http_search(request: Request) -> JSONResponse:
    try:
        body = await _json_body(request)
        result = await _state(request).service.search(
            body.get("query"),
            body.get("limit"),
            body.get("collection_ids"),
            body.get("min_similarity"),
            body.get("exclude_collection_ids"),
        )
    except InvalidRequest as exc:
        return _bad_request(exc)
    return JSONResponse(result)


async def http_read(request: Request) -> JSONResponse:
    try:
        body = await _json_body(request)
        result = await _state(request).service.read(body.get("document_id"))
    except InvalidRequest as exc:
        return _bad_request(exc)
    if result is None:
        return JSONResponse({"error": "document not in index"}, status_code=404)
    return JSONResponse(result)


async def http_index(request: Request) -> JSONResponse:
    try:
        body = await _json_body(request)
        result = await _state(request).service.index_now(body.get("document_id"))
    except InvalidRequest as exc:
        return _bad_request(exc)
    except OutlineAuthError:
        return JSONResponse({"error": "Outline rejected the API key"}, status_code=502)
    except OutlineError:
        return JSONResponse(
            {"error": "Outline is unreachable; the document was not (re)indexed"},
            status_code=503,
        )
    except EmbeddingError:
        return JSONResponse(
            {"error": "embedding server unavailable; the document was not (re)indexed"},
            status_code=503,
        )
    except DocumentSkipped:
        return JSONResponse(
            {"error": "the embedding server rejected this document's content"},
            status_code=502,
        )
    return JSONResponse({"document_id": result.document_id, "status": result.status})


async def http_healthz(request: Request) -> JSONResponse:
    state = _state(request)
    try:
        await asyncio.wait_for(state.store.ping(), timeout=3)
        db_ok = True
    except Exception:
        db_ok = False
    last = state.indexer.last_success
    body = {
        "status": "ok" if db_ok else "degraded",
        "database": "ok" if db_ok else "unreachable",
        "last_sync": last.isoformat() if last else None,
        "version": __version__,
    }
    # a stale sync (Outline down) is reported, not unhealthy: search still works from the index
    return JSONResponse(body, status_code=200 if db_ok else 503)


# --------------------------------------------------------------------------- MCP


def build_mcp(get_state) -> MCPServer:
    mcp = MCPServer("outline-search", instructions=MCP_INSTRUCTIONS, version=__version__)

    @mcp.tool(name="search", description=SEARCH_DESCRIPTION)
    async def search(
        query: Annotated[
            str, Field(description="What to look for, in natural language or as exact identifiers")
        ],
        limit: Annotated[int, Field(description="Number of passages to return (1-50)")] = 5,
        collection_ids: Annotated[
            list[str] | None,
            Field(description="Optional: only search these collection UUIDs"),
        ] = None,
        exclude_collection_ids: Annotated[
            list[str] | None,
            Field(description="Optional: leave these collection UUIDs out"),
        ] = None,
        min_similarity: Annotated[
            float,
            Field(
                description="Optional: drop passages with similarity below this (0-1); "
                "0 = no cut-off"
            ),
        ] = 0.0,
    ) -> dict[str, Any]:
        try:
            return await get_state().service.search(
                query, limit, collection_ids, min_similarity, exclude_collection_ids
            )
        except InvalidRequest as exc:
            raise ToolError(str(exc)) from None

    @mcp.tool(name="read_doc", description=READ_DESCRIPTION)
    async def read_doc(
        document_id: Annotated[str, Field(description="document_id from a search result")],
    ) -> dict[str, Any]:
        try:
            result = await get_state().service.read(document_id)
        except InvalidRequest as exc:
            raise ToolError(str(exc)) from None
        if result is None:
            raise ToolError("document not in index")
        return result

    return mcp


# --------------------------------------------------------------------------- assembly


def create_app(cfg: Config, build_state) -> ASGIApp:
    """`build_state` is an async context manager factory yielding AppState; it owns the pool,
    clients and the sync task (so tests can substitute pieces)."""
    holder: dict[str, AppState] = {}

    def get_state() -> AppState:
        return holder["state"]

    mcp = build_mcp(get_state)
    # stateless + JSON responses: every MCP request is self-contained, nothing to resume.
    # DNS-rebinding protection is off: the service sits behind Caddy (TLS, source-IP guard)
    # and every request needs the bearer token anyway.
    mcp.streamable_http_app(
        stateless_http=True,
        json_response=True,
        transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
    )
    session_manager = mcp.session_manager

    @contextlib.asynccontextmanager
    async def lifespan(app: Starlette) -> AsyncIterator[None]:
        async with build_state() as state, session_manager.run():
            holder["state"] = state
            app.state.app_state = state
            yield

    app = Starlette(
        routes=[
            Route("/healthz", http_healthz, methods=["GET"]),
            Route("/search", http_search, methods=["POST"]),
            Route("/read", http_read, methods=["POST"]),
            Route("/index", http_index, methods=["POST"]),
            Route("/mcp", StreamableHTTPASGIApp(session_manager)),
        ],
        lifespan=lifespan,
    )
    return BearerAuthMiddleware(app, cfg.api_token.get())
