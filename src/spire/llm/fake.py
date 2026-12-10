"""Canned in-process Ollama (PLAN.md §9.7, ``SPIRE_FAKE_SERVICES=1``).

``FakeOllama`` is an ``httpx.MockTransport`` that implements the endpoints Spire uses:
``/api/version``, ``/api/tags``, ``/api/show``, ``/api/ps``, ``/api/embed`` (hash-embedder vectors) and a
streaming ``/api/chat`` that answers with an ``AuditVerdict``:

- ``responses[(event_id?, node_id)]`` / ``responses[node_id]``: a canned verdict (dict or raw text) matched
  against the user prompt (the candidate name appears in it);
- otherwise the verdict follows the "Static heuristic" fact in the prompt (hard → HARD_BREAK,
  soft → SOFT_IMPACT) with the first evidence line.

The JSON is streamed in small fragments, then a ``done`` chunk with timing counters. ``online = False``
makes every request fail with ``httpx.ConnectError`` (the auditor's ``pending_ollama`` path). ``requests``
records each chat body, and ``max_in_flight`` the peak concurrency.
"""

from __future__ import annotations

import asyncio
import json
import re
from typing import Any

import httpx

from spire.vector.fake import HashEmbedder

DIGESTS = {"qwen3:8b": "500a1f067a9f782620b40bee6f7b0c89e17ae61f686b92c24933e4ca4b2b8b41",
           "nomic-embed-text:latest": "0a109f422b47e3a30ba2b10eca18548e944e8a23073ee3f3e947efcf3c45e59f"}


def _name_of(node_id: str) -> str:
    return node_id.split(":", 1)[1] if ":" in node_id else node_id


class FakeOllama:
    def __init__(self, *, responses: dict[str, Any] | None = None, online: bool = True, chunk_size: int = 9,
                 delay_s: float = 0.0, prompt_eval_count: int | None = None, embed_dim: int = 768) -> None:
        self.responses = dict(responses or {})
        self.online = online
        self.chunk_size = chunk_size
        self.delay_s = delay_s
        self.prompt_eval_count = prompt_eval_count
        self.embedder = HashEmbedder(embed_dim)
        self.requests: list[dict[str, Any]] = []
        self.in_flight = 0
        self.max_in_flight = 0
        self.transport = httpx.MockTransport(self._handle)

    # ------------------------------------------------------------------ verdicts
    def _answer(self, body: dict[str, Any]) -> str:
        user = next((m["content"] for m in body.get("messages", []) if m["role"] == "user"), "")
        cand = re.search(r"^Candidate \S+(?: \S+)? (\S+) \(", user, re.M)
        name = cand.group(1).lower() if cand else ""
        for key, val in self.responses.items():
            if _name_of(key).lower() == name:
                return val if isinstance(val, str) else json.dumps(val)
        heur = re.search(r"Static heuristic: (\w+)(?: \([a-z_]+ at lines? (\d+))?", user)
        sev = {"hard": "HARD_BREAK", "soft": "SOFT_IMPACT"}.get(heur.group(1) if heur else "", "SOFT_IMPACT")
        line = int(heur.group(2)) if heur and heur.group(2) else None
        if line is None:
            m = re.search(r"^\s*(\d+): ", user, re.M)
            line = int(m.group(1)) if m else 1
        return json.dumps({"severity": sev, "confidence": 0.7, "affected_lines": [line],
                           "reason": f"Fake verdict for {name or 'the candidate'} following the static heuristic.",
                           "suggested_tsql_fix": None, "suggested_app_fix": None})

    async def _chat_body(self, body: dict[str, Any]) -> bytes:
        text = self._answer(body)
        lines = []
        for i in range(0, len(text), self.chunk_size):
            lines.append(json.dumps({"model": body["model"], "message": {"role": "assistant",
                                                                        "content": text[i:i + self.chunk_size]},
                                     "done": False}))
        prompt_chars = sum(len(m["content"]) for m in body.get("messages", []))
        lines.append(json.dumps({"model": body["model"], "message": {"role": "assistant", "content": ""},
                                 "done": True, "done_reason": "stop",
                                 "prompt_eval_count": self.prompt_eval_count or prompt_chars // 3,
                                 "eval_count": len(text) // 3, "load_duration": 5_000_000,
                                 "prompt_eval_duration": 40_000_000, "eval_duration": 60_000_000}))
        return ("\n".join(lines) + "\n").encode()

    # ------------------------------------------------------------------ transport
    async def _handle(self, request: httpx.Request) -> httpx.Response:
        if not self.online:
            raise httpx.ConnectError("fake Ollama is offline", request=request)
        path = request.url.path
        if path == "/api/version":
            return httpx.Response(200, json={"version": "0.40.20-fake"})
        if path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": n, "model": n, "digest": d, "size": 1}
                                                        for n, d in DIGESTS.items()]})
        if path == "/api/ps":
            return httpx.Response(200, json={"models": []})
        body = json.loads(request.content or b"{}")
        if path == "/api/show":
            embed = "nomic" in body.get("model", "")
            info = {"general.architecture": "nomic-bert" if embed else "qwen3",
                    "nomic-bert.embedding_length": 768, "qwen3.context_length": 40960}
            caps = ["embedding"] if embed else ["completion", "tools", "thinking"]
            return httpx.Response(200, json={"model_info": info, "capabilities": caps})
        if path == "/api/embed":
            vecs = [self.embedder.vector(t) for t in body.get("input", [])]
            return httpx.Response(200, json={"model": body.get("model"), "embeddings": vecs})
        if path == "/api/chat":
            self.requests.append(body)
            self.in_flight += 1
            self.max_in_flight = max(self.max_in_flight, self.in_flight)
            try:
                if self.delay_s:
                    await asyncio.sleep(self.delay_s)
                if not body.get("stream", True):
                    return httpx.Response(200, json={"message": {"role": "assistant", "content": self._answer(body)},
                                                     "done": True, "done_reason": "stop"})
                return httpx.Response(200, content=await self._chat_body(body),
                                      headers={"content-type": "application/x-ndjson"})
            finally:
                self.in_flight -= 1
        return httpx.Response(404, json={"error": f"unknown path {path}"})


__all__ = ["DIGESTS", "FakeOllama"]
