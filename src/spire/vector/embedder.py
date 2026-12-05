"""Embeddings via Ollama ``/api/embed`` (PLAN.md §4.5, §9.2) and statement-boundary chunking.

- Documents are sent with the ``search_document:`` prefix and queries with ``search_query:`` (nomic-embed-text);
  the prefixes and request options come from ``llm/payloads.build_embed_payload`` (through ``OllamaClient``).
- ``chunk_definition`` splits a long definition on statement boundaries so each chunk stays under
  ``embed.chunk_tokens`` estimated tokens (``ceil(chars / chars_per_token)``), which keeps it inside
  ``embed.num_ctx``.

Errors from the client (``OllamaUnavailable``, ``OllamaModelMissing``, ``OllamaHTTPError``) propagate: the
store turns them into ``pending_embeddings`` points (degraded mode, §9.7).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Protocol

from spire.config import OllamaSettings
from spire.llm.ollama_client import OllamaClient


class Embedder(Protocol):
    model: str
    dim: int

    async def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    async def embed_query(self, text: str) -> list[float]: ...


class EmbeddingDimensionError(RuntimeError):
    """The model returned vectors of a size other than ``embed_dim``."""


class OllamaEmbedder:
    def __init__(self, client: OllamaClient, settings: OllamaSettings, *, batch_size: int = 16) -> None:
        self.client = client
        self.settings = settings
        self.model = settings.models.embed
        self.dim = settings.models.embed_dim
        self.batch_size = batch_size

    async def _embed(self, texts: list[str], kind: str) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            res = await self.client.embed(texts[i:i + self.batch_size], kind=kind)  # type: ignore[arg-type]
            vecs = res.get("embeddings") or []
            for v in vecs:
                if len(v) != self.dim:
                    raise EmbeddingDimensionError(f"{self.model} returned {len(v)} dims, expected {self.dim}")
            out += vecs
        if len(out) != len(texts):
            raise EmbeddingDimensionError(f"{self.model} returned {len(out)} vectors for {len(texts)} inputs")
        return out

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return await self._embed(texts, "document")

    async def embed_query(self, text: str) -> list[float]:
        return (await self._embed([text], "query"))[0]


# ------------------------------------------------------------------------------------------ chunking
@dataclass(frozen=True)
class Chunk:
    index: int
    start_line: int        # file-absolute
    end_line: int
    text: str


_BOUNDARY = re.compile(r"(;\s*(--.*)?$)|^\s*(GO|END;?|BEGIN|BEGIN\s+(TRY|CATCH)|END\s+(TRY|CATCH))\s*$", re.I)


def estimate_tokens(text: str, chars_per_token: float) -> int:
    return math.ceil(len(text) / chars_per_token) if text else 0


def _statement_groups(lines: list[str]) -> list[tuple[int, int]]:
    """(first, last) line index ranges, each ending at a statement boundary (``;``, a blank line, or a
    block keyword line)."""
    groups: list[tuple[int, int]] = []
    start = 0
    for i, line in enumerate(lines):
        if not line.strip() or _BOUNDARY.search(line):
            if i >= start:
                groups.append((start, i))
            start = i + 1
    if start < len(lines):
        groups.append((start, len(lines) - 1))
    return groups


def chunk_definition(definition: str, *, start_line: int = 1, chunk_tokens: int = 1500,
                     chars_per_token: float = 3.0) -> list[Chunk]:
    """Split on statement boundaries into chunks of at most ``chunk_tokens`` estimated tokens. A single
    statement longer than that is split by lines (and a single overlong line by characters)."""
    text = definition or ""
    if estimate_tokens(text, chars_per_token) <= chunk_tokens:
        return [Chunk(0, start_line, start_line + max(text.count("\n"), 0), text)]
    max_chars = int(chunk_tokens * chars_per_token)
    lines = text.split("\n")
    pieces: list[tuple[int, int]] = []          # line ranges small enough on their own
    for a, b in _statement_groups(lines):
        if len("\n".join(lines[a:b + 1])) <= max_chars:
            pieces.append((a, b))
        else:
            pieces += [(i, i) for i in range(a, b + 1)]
    chunks: list[Chunk] = []
    cur: list[tuple[int, int]] = []
    cur_len = 0

    def flush() -> None:
        nonlocal cur, cur_len
        if cur:
            a, b = cur[0][0], cur[-1][1]
            body = "\n".join(lines[a:b + 1])
            for k in range(0, max(len(body), 1), max_chars):     # only splits an overlong single line
                chunks.append(Chunk(len(chunks), start_line + a, start_line + b, body[k:k + max_chars]))
        cur, cur_len = [], 0

    for a, b in pieces:
        n = len("\n".join(lines[a:b + 1])) + 1
        if cur and cur_len + n > max_chars:
            flush()
        cur.append((a, b))
        cur_len += n
    flush()
    return chunks


__all__ = ["Chunk", "Embedder", "EmbeddingDimensionError", "OllamaEmbedder", "chunk_definition", "estimate_tokens"]
