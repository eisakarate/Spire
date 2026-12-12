"""Graph-ready view of a blast radius and its Mermaid text (PLAN.md §11.1).

``graph_view()`` turns a ``BlastRadius`` into ``nodes[]`` / ``edges[]`` for the UI's graph tab. ``to_mermaid()``
renders the same filtered view as a ``flowchart LR``. ``/blast-radius`` is untouched, so the hand-authored
expected-JSON tests do not depend on anything here.

**Nodes.**
- The **seed**: the event target, hop 0, layer ``mutation``.
- The **blockers**: hop 0, ``is_blocker``, severity ``blocker``.
- Every radius node.
- With ``via=True``, the **via nodes**: the intermediate steps of the paths (result-set columns, output
  parameters, persisted columns a data path runs through, temp tables), with ``is_via`` and their consumer's
  hop.

**Filters** decide which nodes are visible:
- ``layers``: ``tsql`` / ``csharp`` / ``python``.
- ``severities``: ``hard`` / ``soft`` / ``false_positive`` / ``pending``, after any LLM verdict.
- ``path_kinds``: a node is kept when one of its paths has a requested kind; edges must also have a
  requested kind.

The seed and the blockers are always visible, because blockers stop the statement itself. A via node is
visible only when ``via=True``, its layer is requested, and a radius node it leads to is visible.

**Edges** come from the consecutive *visible* nodes of every kept path. Hidden nodes are collapsed, so filtering
never disconnects what remains. The collapsed edge's ``path_kind`` is the strongest step kind (app > call >
data > schema):

| step | path_kind |
| --- | --- |
| ``app_*`` | app |
| ``exec_by``, or a call path step with no graph edge (``INSERT … EXEC`` through a result-set column) | call |
| a write into a persisted column, and the read out of one | data |
| everything else | schema |

**Severity.** An LLM verdict wins when one is present (``HARD_BREAK`` → hard, ``SOFT_IMPACT`` → soft,
``FALSE_POSITIVE`` → false_positive; a parked audit → pending). Otherwise the heuristic severity stands.
``severity_source`` says which.

**Size.** Entities and blockers use ``hits_authority``; programs and app nodes use ``impact``. Values are
min-max normalized to 0–1 within the view.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from pathlib import PurePosixPath
from typing import Any

from spire.graph.cascade import BlastRadius, CascadePath
from spire.graph.model import APP_EDGES, SpireGraph

LAYERS = ("tsql", "csharp", "python")
PATH_KINDS = ("schema", "data", "call", "app")
SEVERITIES = ("blocker", "hard", "soft", "false_positive", "pending")
_KIND_RANK = {"schema": 0, "data": 1, "call": 2, "app": 3}
_LAYER = {"sql": "tsql", "csharp": "csharp", "python": "python"}
_LLM_SEVERITY = {"HARD_BREAK": "hard", "SOFT_IMPACT": "soft", "FALSE_POSITIVE": "false_positive"}
_ENTITY_KINDS = ("table", "column", "ocol", "temp")
MERMAID_MAX_NODES = 200
MERMAID_LABEL_MAX = 60

Verdict = Callable[[str], tuple[str, str] | None]       # node id → (severity, "llm") or None


def _short(node_id: str) -> str:
    return node_id.split(":", 1)[1] if ":" in node_id else node_id


def _kind_of(node_id: str) -> str:
    return node_id.split(":", 1)[0] if ":" in node_id else ""


def verdict_severity(rec: Any) -> tuple[str, str] | None:
    """(severity, source) from an ``AuditRecord``, or None when the heuristic should stand."""
    if rec is None:
        return None
    if rec.verdict is not None:
        return _LLM_SEVERITY.get(rec.verdict.severity, "soft"), "llm"
    if rec.status == "pending_ollama":
        return "pending", "llm"
    return None


class _View:
    def __init__(self, sg: SpireGraph, br: BlastRadius, verdict: Verdict, *, layers: Iterable[str],
                 path_kinds: Iterable[str], severities: Iterable[str], via: bool) -> None:
        self.sg, self.br, self.verdict, self.via = sg, br, verdict, via
        self.layers, self.path_kinds, self.severities = set(layers), set(path_kinds), set(severities)
        self.seed = br.event.target
        self.blockers = {b.node_id: b for b in br.blockers}
        self.sev: dict[str, tuple[str, str]] = {}
        for nid, imp in br.nodes.items():
            self.sev[nid] = verdict(nid) or (imp.severity, "heuristic")

    # ------------------------------------------------------------------ node facts
    def attrs(self, nid: str) -> dict:
        return self.sg.node(nid) if nid in self.sg else {}

    def layer(self, nid: str) -> str:
        if nid == self.seed:
            return "mutation"
        return _LAYER.get(self.attrs(nid).get("language") or "sql", "tsql")

    def asset_kind(self, nid: str) -> str:
        k = self.attrs(nid).get("kind") or _kind_of(nid)
        return "table" if k == "temp" else k

    def label(self, nid: str) -> str:
        return _short(nid)

    def paths(self) -> Iterable[CascadePath]:
        for imp in self.br.nodes.values():
            yield from imp.paths

    def full(self, p: CascadePath) -> tuple[str, ...]:
        return p.nodes if p.nodes and p.nodes[0] == self.seed else (self.seed, *p.nodes)

    # ------------------------------------------------------------------ visibility
    def radius_visible(self, nid: str) -> bool:
        imp = self.br.nodes[nid]
        return (self.layer(nid) in self.layers and self.sev[nid][0] in self.severities
                and bool({p.kind for p in imp.paths} & self.path_kinds))

    def compute_visibility(self) -> None:
        self.visible: set[str] = {self.seed, *self.blockers}
        self.visible |= {n for n in self.br.nodes if self.radius_visible(n)}
        self.via_hop: dict[str, int] = {}
        if not self.via:
            return
        for p in self.paths():
            nodes = self.full(p)
            for i, n in enumerate(nodes):
                if n == self.seed or n in self.br.nodes:
                    continue
                consumer = next((m for m in nodes[i + 1:] if m in self.br.nodes), None)
                if consumer is None or consumer not in self.visible or self.layer(n) not in self.layers:
                    continue
                hop = self.br.nodes[consumer].hop
                self.via_hop[n] = min(hop, self.via_hop.get(n, hop))
        self.visible |= set(self.via_hop)

    # ------------------------------------------------------------------ edges
    def step_kind(self, path: CascadePath, nodes: tuple[str, ...], i: int) -> tuple[str, str]:
        """(path_kind, edge_kind) of the step nodes[i] → nodes[i + 1]."""
        a, b = nodes[i], nodes[i + 1]
        keys = set(self.sg.g[a][b].keys()) if a in self.sg and b in self.sg and self.sg.g.has_edge(a, b) else set()
        app = sorted(keys & APP_EDGES)
        if app:
            return "app", app[0]
        if "exec_by" in keys:
            return "call", "exec_by"
        if not keys:
            kind = (path.upstream or "schema") if path.kind == "app" else path.kind
            return kind, "exec_by" if kind == "call" else "reads"
        key = sorted(keys)[0]
        if path.kind == "call" and _kind_of(a) == "ocol":        # output parameter / result set → caller
            return "call", key
        if _kind_of(b) == "column" and keys & {"writes", "derives"}:
            return "data", key
        if _kind_of(a) == "column" and a != self.seed:
            return "data", key
        return "schema", key

    def segment(self, path: CascadePath, nodes: tuple[str, ...], i: int, j: int) -> tuple[str, str, int]:
        """(path_kind, edge_kind, index of the deciding step) of the collapsed segment nodes[i..j]."""
        best: tuple[str, str, int] | None = None
        for s in range(i, j):
            kind, ek = self.step_kind(path, nodes, s)
            if best is None or _KIND_RANK[kind] >= _KIND_RANK[best[0]]:     # ties: the last step
                best = (kind, ek, s)
        assert best is not None
        return best

    def _edge_data(self, a: str, b: str, ek: str) -> dict:
        return self.sg.g[a][b].get(ek, {}) if a in self.sg and b in self.sg and self.sg.g.has_edge(a, b) else {}

    def edge_label(self, nodes: tuple[str, ...], kind: str, ek: str, step: int, i: int, j: int) -> str:
        a, b = nodes[step], nodes[step + 1]
        data = self.sg.g[a][b].get(ek, {}) if a in self.sg and self.sg.g.has_edge(a, b) else {}
        lines = sorted(data.get("lines") or ())
        if kind == "app":
            fp = self.attrs(b).get("file_path") or self.attrs(b).get("source_file") or ""
            where = f"{PurePosixPath(fp).name}:{lines[0]}" if lines else PurePosixPath(fp).name
            what = f"{data.get('property')} ({data.get('mapping')})" if ek == "app_maps_entity" and data.get(
                "property") else data.get("api") or ek
            return f"{what} · {where}"
        if kind == "call":
            call = self._edge_data(nodes[i], nodes[j], "exec_by") or (data if ek == "exec_by" else {})
            if call:
                sites = call.get("sites") or []
                caught = bool(sites) and all(s.get("in_try") for s in sites)
                at = sorted(call.get("lines") or ())
                return (f"EXEC line {at[0]}" if at else "EXEC") + (" · in TRY" if caught else "")
            ocol = next((x for x in nodes[i + 1:j + 1] if _kind_of(x) == "ocol"), None)
            if ocol is None:
                return "call"
            if self.attrs(ocol).get("ocol_kind") == "output_param":
                return f"OUTPUT {self.attrs(ocol).get('column') or _short(ocol)}"
            return f"INSERT … EXEC via {_short(ocol)}"
        if kind == "data":
            cols = [x for x in range(1, j + 1) if _kind_of(nodes[x]) == "column"]
            writer = nodes[cols[-1] - 1] if cols else a
            temps = [_short(x) for x in nodes[:j] if _kind_of(x) == "temp"]
            return f"by {_short(writer)}" + (f" via {', '.join(temps)}" if temps else "")
        consumer = nodes[j]
        if consumer in self.br.nodes:
            src = {nodes[step], nodes[j - 1]}
            refs = sorted((r for r in self.br.nodes[consumer].resolved_refs if set(r.get("binds_to") or ()) & src),
                          key=lambda r: (r.get("line") or 0, r.get("text") or ""))
            if refs:
                r = refs[0]
                bind = next(x for x in r["binds_to"] if x in src)
                text = f"{r['text']} → {_short(bind)}" + (f" (line {r['line']})" if r.get("line") else "")
                return text + (f" +{len(refs) - 1}" if len(refs) > 1 else "")
        via = f" via {_short(nodes[j - 1])}" if j - i > 1 else ""
        return (f"{ek} (line {lines[0]})" if lines else ek) + via

    def build_edges(self) -> None:
        self.edges: dict[tuple[str, str, str], dict] = {}
        for p in self.paths():
            nodes = self.full(p)
            vis = [i for i, n in enumerate(nodes) if n in self.visible]
            for i, j in zip(vis, vis[1:]):
                kind, ek, step = self.segment(p, nodes, i, j)
                if kind not in self.path_kinds:
                    continue
                key = (nodes[i], nodes[j], kind)
                w = p.weight
                if key in self.edges:
                    self.edges[key]["weight"] = max(self.edges[key]["weight"], round(w, 6))
                    continue
                self.edges[key] = {"source": nodes[i], "target": nodes[j], "path_kind": kind, "edge_kind": ek,
                                   "label": self.edge_label(nodes, kind, ek, step, i, j), "weight": round(w, 6),
                                   "is_blocker": False}
        for bid, b in self.blockers.items():
            self.edges[(self.seed, bid, "blocker")] = {
                "source": self.seed, "target": bid, "path_kind": "schema", "edge_kind": "blocks",
                "label": b.reason, "weight": 1.0, "is_blocker": True}

    def best_path(self, nid: str) -> list[str]:
        if nid == self.seed:
            return [self.seed]
        if nid in self.blockers:
            return [self.seed, nid]
        if nid in self.br.nodes:
            p = min(self.br.nodes[nid].paths, key=lambda p: (p.hop, len(p.nodes), -p.weight, p.nodes))
            nodes = self.full(p)
            return [n for n in nodes if n in self.visible or n == nid]
        cands = [self.full(p) for p in self.paths() if nid in p.nodes]
        nodes = min(cands, key=lambda ns: (ns.index(nid), ns)) if cands else (self.seed, nid)
        return [n for n in nodes[:nodes.index(nid) + 1] if n in self.visible]

    # ------------------------------------------------------------------ assemble
    def node_doc(self, nid: str) -> dict:
        a = self.attrs(nid)
        imp = self.br.nodes.get(nid)
        if nid == self.seed:
            sev, src, hop = "none", "heuristic", 0
        elif nid in self.blockers:
            sev, src, hop = "blocker", "heuristic", 0
        elif imp is not None:
            (sev, src), hop = self.sev[nid], imp.hop
        else:
            sev, src, hop = "none", "heuristic", self.via_hop.get(nid, 0)
        program = imp is not None and a.get("partition") == "program"
        return {
            "id": nid, "label": self.label(nid), "layer": self.layer(nid), "asset_kind": self.asset_kind(nid),
            "hop": hop, "severity": sev, "severity_source": src, "is_seed": nid == self.seed,
            "is_blocker": nid in self.blockers, "is_via": imp is None and nid != self.seed and nid not in self.blockers,
            "impact_score": round(imp.impact, 6) if imp else 0.0,
            "hits_authority": round(a.get("hits_authority") or 0.0, 6), "hits_hub": round(a.get("hits_hub") or 0.0, 6),
            "_raw_size": (imp.impact if program else a.get("hits_authority") or 0.0),
            "file_path": a.get("file_path") or a.get("source_file"), "start_line": a.get("start_line"),
            "path_kind": imp.path_kind if imp else None, "upstream_kind": imp.upstream_kind if imp else None,
            "flags": sorted(imp.flags) if imp else [], "needs_review": bool(imp and imp.needs_review),
            "best_path": self.best_path(nid),
        }

    def build(self) -> dict:
        self.compute_visibility()
        self.build_edges()
        order = [self.seed, *sorted(self.blockers)]
        order += [n.node_id for n in sorted(self.br.nodes.values(), key=lambda n: (n.hop, -n.impact, n.node_id))
                  if n.node_id in self.visible]
        order += sorted(self.via_hop, key=lambda n: (self.via_hop[n], n))
        nodes = [self.node_doc(n) for n in order]
        raw = [n.pop("_raw_size") for n in nodes]
        lo, hi = (min(raw), max(raw)) if raw else (0.0, 0.0)
        for n, r in zip(nodes, raw):
            n["size"] = round((r - lo) / (hi - lo), 6) if hi > lo else 0.5
        rank = {n: i for i, n in enumerate(order)}
        edges = sorted(self.edges.values(), key=lambda e: (rank[e["source"]], rank[e["target"]], e["path_kind"]))
        for i, e in enumerate(edges):
            e["id"] = f"e{i}"
        by_layer: dict[str, int] = {}
        by_sev: dict[str, int] = {}
        for n in nodes:
            by_layer[n["layer"]] = by_layer.get(n["layer"], 0) + 1
            by_sev[n["severity"]] = by_sev.get(n["severity"], 0) + 1
        return {"event": self.br.event.to_dict(), "nodes": nodes, "edges": edges,
                "counts": {"nodes": len(nodes), "edges": len(edges), "by_layer": by_layer, "by_severity": by_sev}}


def graph_view(sg: SpireGraph, br: BlastRadius, verdict: Verdict | None = None, *,
               layers: Iterable[str] = LAYERS, path_kinds: Iterable[str] = PATH_KINDS,
               severities: Iterable[str] = SEVERITIES, via: bool = False) -> dict[str, Any]:
    view = _View(sg, br, verdict or (lambda _n: None), layers=layers, path_kinds=path_kinds,
                 severities=severities, via=via).build()
    view["mermaid"] = to_mermaid(view)
    return view


# ---------------------------------------------------------------------------------------------- Mermaid
_SHAPES = {
    "table": ('[("', '")]'), "column": ('[("', '")]'), "ocol": ('[("', '")]'), "temp": ('[("', '")]'),
    "view": ('{"', '"}'), "func": ('{"', '"}'),
    "proc": ('{{"', '"}}'), "trigger": ('{{"', '"}}'),
    "constraint": ('>"', '"]'), "synonym": ('(["', '"])'),
}
_LINKS = {"schema": ("--", "-->"), "data": ("-.", ".->"), "call": ("-.", ".->"), "app": ("==", "==>"),
          "blocker": ("--", "--x")}
_LINK_STYLE = {"data": "stroke-dasharray:6 4", "call": "stroke-dasharray:2 3"}
_CLASSDEFS = {
    "seed": "fill:#e8eefc,stroke:#1d4ed8,stroke-width:3px",
    "blocker": "fill:#fde2e2,stroke:#b91c1c,stroke-width:3px,stroke-dasharray:0",
    "hard": "fill:#fde2e2,stroke:#b91c1c",
    "soft": "fill:#fdf0d5,stroke:#b45309",
    "fp": "fill:#eceff3,stroke:#64748b",
    "pending": "fill:#eceff3,stroke:#64748b,stroke-dasharray:4 3",
}
_SEV_CLASS = {"hard": "hard", "soft": "soft", "false_positive": "fp", "pending": "pending", "blocker": "blocker"}
_LANES = (("Seed", lambda h: h == 0), ("Hop 1", lambda h: h == 1), ("Hop 2", lambda h: h == 2),
          ("Hop 3+", lambda h: h >= 3))


def mermaid_text(text: str, limit: int = MERMAID_LABEL_MAX) -> str:
    """A label for inside ``"…"``: truncated; ``"``, ``<``, ``>`` and an entity-like ``#x;`` become Mermaid
    entity codes."""
    t = re.sub(r"\s+", " ", str(text)).strip()
    if len(t) > limit:
        t = t[:limit - 1] + "…"
    t = re.sub(r"#(?=\w*;)", "#35;", t)              # only a '#' that could start an entity code
    return t.replace('"', "#quot;").replace("<", "#lt;").replace(">", "#gt;")


def _node_decl(mid: str, n: dict) -> str:
    if n["layer"] == "csharp":
        return f'{mid}["{mermaid_text("C# " + n["label"])}"]'
    if n["layer"] == "python":
        return f'{mid}(("{mermaid_text("Py " + n["label"])}"))'
    left, right = _SHAPES.get(n["asset_kind"], ('["', '"]'))
    return f"{mid}{left}{mermaid_text(n['label'])}{right}"


def to_mermaid(view: dict) -> str:
    nodes = view["nodes"]
    lines = ["flowchart LR"]
    keep = nodes
    if len(nodes) > MERMAID_MAX_NODES:
        fixed = [n for n in nodes if n["is_seed"] or n["is_blocker"]]
        rest = sorted((n for n in nodes if not (n["is_seed"] or n["is_blocker"])),
                      key=lambda n: (-n["impact_score"], n["id"]))[:max(0, MERMAID_MAX_NODES - len(fixed))]
        ids = {n["id"] for n in fixed + rest}
        keep = [n for n in nodes if n["id"] in ids]
        lines.append(f"%% truncated: {len(nodes) - len(keep)} more nodes")
    mid = {n["id"]: f"n{i}" for i, n in enumerate(keep)}
    for li, (title, test) in enumerate(_LANES):
        members = [n for n in keep if test(n["hop"])]
        if not members:
            continue
        lines.append(f'  subgraph lane{li}["{title}"]')
        lines += [f"    {_node_decl(mid[n['id']], n)}" for n in members]
        lines.append("  end")
    styles: dict[str, list[int]] = {}
    links = 0
    for e in view["edges"]:
        if e["source"] not in mid or e["target"] not in mid:
            continue
        kind = "blocker" if e["is_blocker"] else e["path_kind"]
        start, end = _LINKS[kind]
        label = mermaid_text(e.get("label") or "")
        arrow = f'{start} "{label}" {end}' if label else end
        lines.append(f"  {mid[e['source']]} {arrow} {mid[e['target']]}")
        if kind in _LINK_STYLE:
            styles.setdefault(kind, []).append(links)
        links += 1
    for kind, idx in styles.items():
        lines.append(f"  linkStyle {','.join(map(str, idx))} {_LINK_STYLE[kind]}")
    lines += [f"  classDef {name} {style}" for name, style in _CLASSDEFS.items()]
    for n in keep:
        cls = "seed" if n["is_seed"] else _SEV_CLASS.get(n["severity"])
        if cls:
            lines.append(f"  class {mid[n['id']]} {cls}")
    return "\n".join(lines) + "\n"


__all__ = ["LAYERS", "PATH_KINDS", "SEVERITIES", "graph_view", "mermaid_text", "to_mermaid", "verdict_severity"]
