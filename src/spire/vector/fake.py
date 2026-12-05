"""Deterministic stand-ins for the vector services (PLAN.md §9.7, ``SPIRE_FAKE_SERVICES=1``).

``HashEmbedder`` maps text to a unit vector by feature hashing its identifier tokens (plus the camel-case /
snake-case parts of each identifier). Texts that share words end up close in cosine space, so semantic
search behaves plausibly in tests and demos without Ollama. It is deterministic across processes (blake2b,
not Python's salted ``hash``).
"""

from __future__ import annotations

import hashlib
import math
import os
import re

_TOKEN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+")
_CAMEL = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")


def tokens(text: str) -> list[str]:
    """Lower-case word tokens: each identifier plus its snake / camel-case parts (``usp_GetOrders`` →
    ``usp_getorders``, ``usp``, ``get``, ``orders``)."""
    out: list[str] = []
    for tok in _TOKEN.findall(text):
        low = tok.lower()
        out.append(low)
        parts = [p.lower() for piece in tok.split("_") if piece for p in _CAMEL.findall(piece)]
        if len(parts) > 1:
            out += parts
    return out


class HashEmbedder:
    """Feature-hashing embedder with the same interface as :class:`spire.vector.embedder.OllamaEmbedder`."""

    model = "hash-embedder"
    available = True

    def __init__(self, dim: int = 768) -> None:
        self.dim = dim

    def vector(self, text: str) -> list[float]:
        v = [0.0] * self.dim
        for tok in tokens(text):
            h = hashlib.blake2b(tok.encode(), digest_size=8).digest()
            idx = int.from_bytes(h[:4], "little") % self.dim
            v[idx] += 1.0 if h[4] & 1 else -1.0
        norm = math.sqrt(sum(x * x for x in v))
        if norm == 0.0:
            v[0] = 1.0
            return v
        return [x / norm for x in v]

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.vector(t) for t in texts]

    async def embed_query(self, text: str) -> list[float]:
        return self.vector(text)


def fake_services_enabled() -> bool:
    return os.environ.get("SPIRE_FAKE_SERVICES", "").strip().lower() in ("1", "true", "yes", "on")


__all__ = ["HashEmbedder", "fake_services_enabled", "tokens"]
