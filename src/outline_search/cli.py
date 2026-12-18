"""Entry points: `serve` (default), `reindex`, `check`.

Startup problems (config, database, pgvector, embedding settings) are printed as plain
messages with exit code 2 — no tracebacks.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys

from . import __version__
from .config import Config, ConfigError, load_config
from .db import StartupError, drop_index, prepare_database, wait_for_database
from .logs import setup_logging

log = logging.getLogger("outline_search")

EXIT_STARTUP = 2


def _fail(message: str) -> int:
    print(f"outline-search: startup failed:\n{message}", file=sys.stderr, flush=True)
    return EXIT_STARTUP


def cmd_serve(cfg: Config) -> int:
    import uvicorn

    from .app import create_app
    from .runtime import serving_state

    search_path = asyncio.run(prepare_database(cfg))
    app = create_app(cfg, lambda: serving_state(cfg, search_path))
    log.info("outline-search %s listening on %s:%d", __version__, cfg.host, cfg.port)
    uvicorn.run(
        app,
        host=cfg.host,
        port=cfg.port,
        log_config=None,  # keep our handler/format
        access_log=True,  # method, path, status — no bodies, no headers
        timeout_graceful_shutdown=5,
        proxy_headers=False,  # X-Forwarded-* are not trusted for anything
        server_header=False,
    )
    return 0


async def _reindex(cfg: Config) -> None:
    from .runtime import components

    conn = await wait_for_database(cfg)
    try:
        await drop_index(conn, cfg)
    finally:
        await conn.close()
    search_path = await prepare_database(cfg)  # recreates tables, adopts current settings
    async with components(cfg, search_path) as state:
        stats = await state.indexer.full_sync()
    log.info("reindex complete: %d documents embedded", stats.embedded)


def cmd_reindex(cfg: Config) -> int:
    asyncio.run(_reindex(cfg))
    return 0


def cmd_check(cfg: Config) -> int:
    asyncio.run(prepare_database(cfg))
    log.info("startup checks passed")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="outline-search")
    parser.add_argument(
        "command",
        nargs="?",
        default="serve",
        choices=["serve", "reindex", "check"],
        help="serve (default); reindex: drop this instance's index and rebuild it from "
        "Outline; check: run the startup checks and exit",
    )
    parser.add_argument("--version", action="version", version=__version__)
    args = parser.parse_args(argv)

    try:
        cfg = load_config()
    except ConfigError as exc:
        setup_logging("INFO")
        return _fail(str(exc))
    setup_logging(cfg.log_level)

    commands = {"serve": cmd_serve, "reindex": cmd_reindex, "check": cmd_check}
    try:
        return commands[args.command](cfg)
    except StartupError as exc:
        return _fail(str(exc))
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
