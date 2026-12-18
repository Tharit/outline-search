"""Markdown chunking: split on headings, then on paragraphs, then on lines, then hard.

Each chunk carries its heading path so it can be embedded with "title / heading path"
prepended and still make sense on its own.

Token counts are *estimated* (no tokenizer dependency): UTF-8 bytes / 3. That is
conservative for German/English prose (real ratio ~4 chars per token) and roughly exact for
CJK; identifier-heavy text can come out ~1.5x higher in reality, which the configured limit
must leave room for (see README, "embedding server").
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

_HEADING_RE = re.compile(r"^(#{1,6})[ \t]+(.+?)[ \t]*#*[ \t]*$")
_FENCE_RE = re.compile(r"^[ \t]{0,3}(```|~~~)")


def estimate_tokens(text: str) -> int:
    return math.ceil(len(text.encode("utf-8")) / 3)


@dataclass(frozen=True)
class Chunk:
    heading_path: tuple[str, ...]
    text: str

    @property
    def heading_label(self) -> str:
        return " > ".join(self.heading_path)


def embedding_text(title: str, chunk: Chunk, document_prefix: str = "") -> str:
    """The exact text that is embedded for a chunk."""
    header = title if not chunk.heading_path else f"{title}\n{chunk.heading_label}"
    return f"{document_prefix}{header}\n\n{chunk.text}"


def _sections(markdown: str) -> list[tuple[tuple[str, ...], str]]:
    """Split into (heading_path, body) sections. Headings inside code fences are ignored."""
    sections: list[tuple[tuple[str, ...], str]] = []
    stack: list[tuple[int, str]] = []
    body: list[str] = []
    in_fence: str | None = None

    def flush() -> None:
        text = "\n".join(body).strip()
        if text:
            sections.append((tuple(h for _, h in stack), text))
        body.clear()

    for line in markdown.splitlines():
        fence = _FENCE_RE.match(line)
        if fence:
            marker = fence.group(1)
            if in_fence is None:
                in_fence = marker
            elif in_fence == marker:
                in_fence = None
            body.append(line)
            continue
        if in_fence is None:
            m = _HEADING_RE.match(line)
            if m:
                flush()
                level = len(m.group(1))
                heading = m.group(2).strip()
                while stack and stack[-1][0] >= level:
                    stack.pop()
                stack.append((level, heading))
                continue
        body.append(line)
    flush()
    return sections


def _split_hard(text: str, max_tokens: int) -> list[str]:
    """Last resort: cut by characters so the estimate stays under the limit."""
    parts: list[str] = []
    current = ""
    for ch in text:
        if current and estimate_tokens(current + ch) > max_tokens:
            parts.append(current)
            current = ""
        current += ch
    if current.strip():
        parts.append(current)
    return parts


def _pack(pieces: list[str], sep: str, max_tokens: int, finer) -> list[str]:
    """Greedily pack pieces (joined with sep) into chunks under max_tokens.

    A single piece that is too large on its own is handed to `finer`.
    """
    out: list[str] = []
    current: list[str] = []
    for piece in pieces:
        if not piece.strip():
            continue
        if estimate_tokens(piece) > max_tokens:
            if current:
                out.append(sep.join(current))
                current = []
            out.extend(finer(piece))
            continue
        candidate = sep.join([*current, piece])
        if current and estimate_tokens(candidate) > max_tokens:
            out.append(sep.join(current))
            current = [piece]
        else:
            current.append(piece)
    if current:
        out.append(sep.join(current))
    return out


def _split_section(text: str, max_tokens: int) -> list[str]:
    def by_lines(paragraph: str) -> list[str]:
        return _pack(paragraph.split("\n"), "\n", max_tokens, lambda s: _split_hard(s, max_tokens))

    paragraphs = re.split(r"\n[ \t]*\n", text)
    return [p.strip() for p in _pack(paragraphs, "\n\n", max_tokens, by_lines) if p.strip()]


def chunk_markdown(markdown: str, max_tokens: int) -> list[Chunk]:
    """Chunk a document. `max_tokens` is the budget for the chunk text itself; the caller
    accounts for the title/heading prefix by passing a reduced budget (see `chunk_document`)."""
    chunks: list[Chunk] = []
    for path, body in _sections(markdown):
        # the heading line itself is part of the embedded header, the budget must cover it
        budget = max(32, max_tokens - estimate_tokens(" > ".join(path)) - 4)
        for piece in _split_section(body, budget):
            chunks.append(Chunk(heading_path=path, text=piece))
    return chunks


def chunk_document(
    title: str, markdown: str, max_tokens: int, document_prefix: str = ""
) -> list[Chunk]:
    """Chunk so that every *embedded* text (prefix + title + heading path + chunk) stays within
    max_tokens (estimated)."""
    overhead = estimate_tokens(document_prefix) + estimate_tokens(title) + 2
    budget = max(32, max_tokens - overhead)
    chunks = chunk_markdown(markdown, budget)
    if not chunks and title.strip():
        # a document with only a title is still findable by its title
        chunks = [Chunk(heading_path=(), text=title.strip())]
    return chunks
