"""Hybrid search over a self-hosted Outline wiki."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("outline-search")
except PackageNotFoundError:  # pragma: no cover - running from a source tree without install
    __version__ = "0.0.0"
