# syntax=docker/dockerfile:1
# outline-search image: build with   docker build -t outline-search:<version> .
# Two stages: the first installs the locked dependencies (hash-checked) and the project into a
# virtual environment; the final stage carries only that environment.
# Runs as a fixed non-root UID, needs no writable path except /tmp (read_only rootfs works).

# ---------------------------------------------------------------- build
FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016 AS build
COPY --from=ghcr.io/astral-sh/uv:0.13.9 /uv /bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PYTHON_PREFERENCE=only-system
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
# dependencies first (cache layer), then the project itself, non-editable
RUN uv sync --locked --no-dev --no-install-project
COPY src/ ./src/
RUN uv sync --locked --no-dev --no-editable

# ---------------------------------------------------------------- runtime
FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH" \
    HOME=/tmp
RUN groupadd --system --gid 10001 outline-search \
 && useradd --system --uid 10001 --gid 10001 --no-create-home --home-dir /nonexistent \
        --shell /usr/sbin/nologin outline-search
WORKDIR /app
COPY --from=build /app/.venv /app/.venv
USER 10001:10001
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD ["python", "-m", "outline_search.health"]
# serve (default) | reindex | check
ENTRYPOINT ["python", "-m", "outline_search"]
CMD ["serve"]
