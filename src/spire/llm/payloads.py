"""The only place Ollama request bodies and timeouts are built (PLAN.md §9.2).

Ollama's API puts ``think``, ``keep_alive``, ``format`` and ``stream`` at the TOP level of /api/chat;
only sampling/runtime knobs go in ``options``.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Literal

import httpx

from spire.config import OllamaSettings
from spire.llm.schema import audit_format

EMBED_PREFIX = {"document": "search_document: ", "query": "search_query: "}

_USE_AUDIT_FORMAT = object()


def chat_options(s: OllamaSettings, *, num_predict: int | None = None) -> dict[str, Any]:
    c = s.chat
    opts: dict[str, Any] = {
        "num_ctx": c.num_ctx,
        "num_predict": c.num_predict if num_predict is None else num_predict,
        "temperature": c.temperature,
        "top_p": c.top_p,
        "seed": c.seed,
    }
    if c.num_thread is not None:  # unset = let Ollama decide
        opts["num_thread"] = c.num_thread
    return opts


def build_chat_payload(
    s: OllamaSettings,
    model: str,
    messages: list[dict[str, str]],
    *,
    stream: bool = True,
    fmt: Any = _USE_AUDIT_FORMAT,
    num_predict: int | None = None,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": model,
        "stream": stream,
        "think": s.chat.think,
        "keep_alive": s.chat.keep_alive,
        "messages": messages,
        "options": chat_options(s, num_predict=num_predict),
    }
    fmt = audit_format() if fmt is _USE_AUDIT_FORMAT else fmt
    if fmt is not None:
        body["format"] = fmt
    return body


def build_embed_payload(
    s: OllamaSettings, inputs: list[str], *, kind: Literal["document", "query"] | None = "document"
) -> dict[str, Any]:
    prefix = EMBED_PREFIX[kind] if kind else ""
    return {
        "model": s.models.embed,
        "input": [prefix + t for t in inputs],
        "truncate": True,
        "keep_alive": s.embed.keep_alive,
        "options": {"num_ctx": s.embed.num_ctx},
    }


def chat_timeout(s: OllamaSettings) -> httpx.Timeout:
    t = s.timeouts
    return httpx.Timeout(connect=t.connect_s, read=t.generate_read_s, write=30.0, pool=t.connect_s)


def embed_timeout(s: OllamaSettings) -> httpx.Timeout:
    t = s.timeouts
    return httpx.Timeout(connect=t.connect_s, read=t.embed_read_s, write=30.0, pool=t.connect_s)


def options_hash(s: OllamaSettings) -> str:
    """Stable hash of everything that changes model output; part of the audit cache key (§9.8)."""
    material = {"think": s.chat.think, "options": chat_options(s)}
    return hashlib.sha256(json.dumps(material, sort_keys=True).encode()).hexdigest()[:16]
