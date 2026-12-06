"""Priority audit queue (PLAN.md §9.5).

Priority (higher first) = ``decay^(hop−1) × (0.5 + 0.5·hits_authority) × sev_w × review_w``, where
``sev_w`` is 1.2 for a heuristic hard and 1.0 for soft, and ``review_w`` is 1.15 for ``needs_review``
(dynamic SQL). Ties go to the higher ``hits_hub``, then the node id. Nearer and more central objects come
first; a raw ``hop × authority`` product would put far-away objects first.

- Items are de-duplicated by cache key; a cache hit completes immediately (``cached: true``).
- ``concurrency`` workers (default 1) pull from the queue.
- When Ollama goes down (a ``pending_ollama`` record), the remaining items move to ``pending`` and one
  ``pending_ollama{remaining}`` event is sent; ``resume()`` re-queues them.

Events: ``queued{order}`` once per submit, then per item the auditor's events, then ``progress{done,total}``.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any

from spire.llm.auditor import AuditRequest, Auditor, Emit, _emit
from spire.llm.schema import AuditRecord

SEV_W = {"hard": 1.2, "soft": 1.0}
REVIEW_W = 1.15


def priority(imp: Any, sg: Any, decay: float) -> float:
    n = sg.node(imp.node_id)
    return (decay ** (imp.hop - 1) * (0.5 + 0.5 * float(n.get("hits_authority") or 0.0))
            * SEV_W.get(imp.severity, 1.0) * (REVIEW_W if imp.needs_review else 1.0))


def order_nodes(br: Any, sg: Any, node_ids: list[str] | None = None, *, decay: float | None = None) -> list[str]:
    d = decay if decay is not None else float(br.params.get("decay", 0.6))
    ids = node_ids if node_ids is not None else list(br.nodes)
    return sorted(ids, key=lambda nid: (-priority(br.node(nid), sg, d),
                                        -float(sg.node(nid).get("hits_hub") or 0.0), nid))


@dataclass
class _Item:
    req: AuditRequest
    br: Any
    priority: float
    order: int


@dataclass
class QueueState:
    queued: list[str] = field(default_factory=list)
    running: list[str] = field(default_factory=list)
    done: list[str] = field(default_factory=list)
    pending_ollama: list[str] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)


class AuditQueue:
    def __init__(self, auditor: Auditor, *, concurrency: int | None = None, emit: Emit | None = None) -> None:
        self.auditor = auditor
        self.concurrency = concurrency or auditor.settings.queue.concurrency
        self.emit = emit
        self._items: list[_Item] = []
        self._pending: list[_Item] = []
        self._keys: set[str] = set()
        self.records: dict[str, AuditRecord] = {}     # cache key → record
        self.state = QueueState()
        self._offline = False

    def submit(self, br: Any, node_ids: list[str] | None = None) -> list[str]:
        """Queue audits for a blast radius in priority order; returns the newly queued node ids."""
        ordered = order_nodes(br, self.auditor.sg, node_ids)
        decay = float(br.params.get("decay", 0.6))
        added: list[str] = []
        for nid in ordered:
            req = self.auditor.prepare(br, nid)
            if req.cache_key in self._keys:
                continue
            self._keys.add(req.cache_key)
            self._items.append(_Item(req, br, priority(br.node(nid), self.auditor.sg, decay), len(self._items)))
            self.state.queued.append(nid)
            added.append(nid)
        return added

    async def run(self) -> list[AuditRecord]:
        """Process the queue; returns the records produced in this run, in completion order."""
        items = sorted(self._items, key=lambda it: it.order)
        self._items = []
        self._offline = False
        total = len(items)
        await _emit(self.emit, "queued", {"order": [it.req.node_id for it in items]})
        q: asyncio.Queue[_Item] = asyncio.Queue()
        for it in items:
            q.put_nowait(it)
        out: list[AuditRecord] = []
        done = 0

        async def worker() -> None:
            nonlocal done
            while True:
                try:
                    it = q.get_nowait()
                except asyncio.QueueEmpty:
                    return
                if self._offline:
                    self._park(it)
                    continue
                nid = it.req.node_id
                self._move(nid, "queued", "running")
                rec = await self.auditor.run(it.req, self.emit, br=it.br)
                self.records[it.req.cache_key] = rec
                out.append(rec)
                if rec.status == "pending_ollama":
                    self._move(nid, "running", "pending_ollama")
                    self._pending.append(it)
                    if not self._offline:
                        self._offline = True
                        rest = []
                        while not q.empty():
                            rest.append(q.get_nowait())
                        for r in rest:
                            self._park(r)
                        await _emit(self.emit, "pending_ollama",
                                    {"remaining": len(self._pending), "kind": (rec.error or {}).get("kind")})
                    continue
                self._move(nid, "running", "failed" if rec.status == "failed" else "done")
                done += 1
                await _emit(self.emit, "progress", {"done": done, "total": total})

        await asyncio.gather(*(worker() for _ in range(max(1, self.concurrency))))
        return out

    def _park(self, it: _Item) -> None:
        self._move(it.req.node_id, "queued", "pending_ollama")
        self._pending.append(it)

    def _move(self, nid: str, src: str, dst: str) -> None:
        a = getattr(self.state, src)
        if nid in a:
            a.remove(nid)
        getattr(self.state, dst).append(nid)

    @property
    def pending(self) -> list[str]:
        return [it.req.node_id for it in sorted(self._pending, key=lambda it: it.order)]

    async def resume(self) -> list[AuditRecord]:
        """Re-queue the ``pending_ollama`` items (in their original priority order) and run them."""
        items = sorted(self._pending, key=lambda it: it.order)
        self._pending = []
        for it in items:
            self._move(it.req.node_id, "pending_ollama", "queued")
        self._items = items
        return await self.run()

    def snapshot(self) -> dict[str, list[str]]:
        return {k: list(v) for k, v in vars(self.state).items()}


__all__ = ["AuditQueue", "QueueState", "order_nodes", "priority"]
