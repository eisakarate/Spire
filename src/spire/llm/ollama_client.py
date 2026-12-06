"""Async Ollama HTTP client (PLAN.md §9.2, §9.5).

version / tags / show / ps / pull / embed / non-streaming chat (warmup) and the streaming chat used by the
auditor (``chat_stream``: NDJSON chunks; retries and failure policy live in ``llm/auditor.py``).

Two httpx clients are used so chat and embedding calls get their own read timeouts.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any, Literal

import httpx

from spire.config import OllamaSettings
from spire.llm import payloads


class OllamaError(Exception):
    """Base class for client errors."""


class OllamaUnavailable(OllamaError):
    """Server unreachable, connect timeout, or HTTP 503: retry later (-> pending_ollama)."""


class OllamaModelMissing(OllamaError):
    """HTTP 404 / 'model not found': pull the model (-> pending_ollama{model_missing})."""


class OllamaHTTPError(OllamaError):
    def __init__(self, status: int, body: str):
        super().__init__(f"Ollama HTTP {status}: {body[:300]}")
        self.status = status
        self.body = body


class OllamaClient:
    def __init__(self, settings: OllamaSettings, *, transport: httpx.AsyncBaseTransport | None = None):
        self.settings = settings
        base = settings.url
        self._chat = httpx.AsyncClient(base_url=base, timeout=payloads.chat_timeout(settings), transport=transport)
        self._embed = httpx.AsyncClient(base_url=base, timeout=payloads.embed_timeout(settings), transport=transport)

    async def aclose(self) -> None:
        await self._chat.aclose()
        await self._embed.aclose()

    async def __aenter__(self) -> OllamaClient:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    # ------------------------------------------------------------------ low level
    async def _request(self, client: httpx.AsyncClient, method: str, path: str, **kw: Any) -> Any:
        try:
            r = await client.request(method, path, **kw)
        except (httpx.ConnectError, httpx.ConnectTimeout) as e:
            raise OllamaUnavailable(f"cannot reach Ollama at {self.settings.url}: {e}") from e
        _raise_for_status(r)
        return r.json()

    # ------------------------------------------------------------------ metadata
    async def version(self) -> str:
        return (await self._request(self._chat, "GET", "/api/version"))["version"]

    async def tags(self) -> list[dict[str, Any]]:
        return (await self._request(self._chat, "GET", "/api/tags")).get("models", [])

    async def show(self, model: str) -> dict[str, Any]:
        return await self._request(self._chat, "POST", "/api/show", json={"model": model})

    async def ps(self) -> list[dict[str, Any]]:
        return (await self._request(self._chat, "GET", "/api/ps")).get("models", [])

    async def pull(self, model: str) -> AsyncIterator[dict[str, Any]]:
        """Stream /api/pull progress objects: {status, digest?, total?, completed?}. Idempotent."""
        try:
            async with self._chat.stream(
                "POST", "/api/pull", json={"model": model, "stream": True}, timeout=httpx.Timeout(None, connect=5)
            ) as r:
                if r.status_code >= 400:
                    await r.aread()
                    _raise_for_status(r)
                async for line in r.aiter_lines():
                    if line.strip():
                        msg = json.loads(line)
                        if "error" in msg:
                            raise OllamaHTTPError(500, msg["error"])
                        yield msg
        except (httpx.ConnectError, httpx.ConnectTimeout) as e:
            raise OllamaUnavailable(str(e)) from e

    # ------------------------------------------------------------------ inference
    async def embed(
        self, inputs: list[str], *, kind: Literal["document", "query"] | None = "document"
    ) -> dict[str, Any]:
        body = payloads.build_embed_payload(self.settings, inputs, kind=kind)
        return await self._request(self._embed, "POST", "/api/embed", json=body)

    async def chat(
        self, model: str, messages: list[dict[str, str]], *, fmt: Any = None, num_predict: int | None = None
    ) -> dict[str, Any]:
        """Non-streaming chat (warmup / probes). ``fmt=None`` means free text."""
        body = payloads.build_chat_payload(
            self.settings, model, messages, stream=False, fmt=fmt, num_predict=num_predict
        )
        return await self._request(self._chat, "POST", "/api/chat", json=body)


    async def chat_stream(
        self, model: str, messages: list[dict[str, str]], *, fmt: Any = payloads._USE_AUDIT_FORMAT,
        num_predict: int | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """Streaming /api/chat: yields each NDJSON chunk (``message.content`` fragments, then the ``done`` chunk
        with ``done_reason`` and timing counters). ``httpx.ReadTimeout`` (silence > generate_read_s) propagates."""
        body = payloads.build_chat_payload(self.settings, model, messages, stream=True, fmt=fmt,
                                           num_predict=num_predict)
        try:
            async with self._chat.stream("POST", "/api/chat", json=body) as r:
                if r.status_code >= 400:
                    await r.aread()
                    _raise_for_status(r)
                async for line in r.aiter_lines():
                    if not line.strip():
                        continue
                    msg = json.loads(line)
                    if "error" in msg:
                        err = str(msg["error"])
                        if "not found" in err.lower():
                            raise OllamaModelMissing(err)
                        raise OllamaHTTPError(500, err)
                    yield msg
        except (httpx.ConnectError, httpx.ConnectTimeout) as e:
            raise OllamaUnavailable(f"cannot reach Ollama at {self.settings.url}: {e}") from e


def _raise_for_status(r: httpx.Response) -> None:
    if r.status_code < 400:
        return
    text = r.text
    if r.status_code == 503:
        raise OllamaUnavailable(f"Ollama busy/unavailable (503): {text[:200]}")
    lowered = text.lower()
    if r.status_code == 404 or ("model" in lowered and "not found" in lowered):
        raise OllamaModelMissing(text[:300])
    raise OllamaHTTPError(r.status_code, text)
