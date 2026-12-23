"""Ranking (PLAN.md §4.3): HITS over the dependency view, plus Co-HITS (refactored from the prototype).

**Dependency view.** The graph stores provider → consumer. For HITS, edges point from the object that
*depends* to the object it depends on, so programs become hubs and the things they use become authorities:

- ``reads``, ``references``, ``invokes``, ``derives``, ``computes``, ``fires``: reversed (consumer → provider);
- ``has_constraint`` from a column (key / include / ref / expression): reversed — a constraint depends on
  its columns (the same relation the blocker pass uses);
- ``writes``: kept (program → entity: the writer depends on the target's shape);
- ``trigger_exec`` (trigger → proc, §5.3): ignored — the ``exec_by`` it accompanies already gives the call
  relation and its closure;
- ``exec_by`` (callee → caller): reversed to caller → callee, **plus call closure**: a caller also depends
  on everything its callees depend on, weighted ``CALL_DECAY`` per call level. Without it an orchestrating
  proc (``EXEC a; EXEC b``) only points at procs, which have little authority, and gets almost no hub score.

- ``app_maps_entity``, ``app_reads``, ``app_writes``, ``app_calls_proc`` (SQL → app): reversed (app code
  depends on the SQL object), **plus container closure** (§4.3): a ``cs_class`` with ``class_role``
  repository / context / other, or a ``py_module``, also depends on everything its ``app_contains`` members
  depend on, at weight 1.0, so a data-access repository earns hub score for every table its methods touch.
  Without application files none of these edges exist and the view is unchanged.

Other structural edges (``has_column``, table-level ``has_constraint``, ``produces``, ``resolves_to``,
``fk``, ``schema_bound`` — the latter duplicates ``reads``) are left out. Table authority adds its columns'
authority; both vectors are normalized to max = 1.

**Co-HITS** (``cohits_propagate``): the prototype's ``calculate_cohits`` on scipy sparse matrices, with no file
I/O. ``W`` is rows × cols (documents × keywords in the prototype; programs × entities here); the exact
update rule is in the function's docstring.
"""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import scipy.sparse as sp

from spire.graph.model import SpireGraph

REVERSED = frozenset({"reads", "references", "invokes", "derives", "computes", "fires", "exec_by", "has_constraint",
                      "app_maps_entity", "app_reads", "app_writes", "app_calls_proc"})
KEPT = frozenset({"writes"})
DEPENDENCY_KINDS = REVERSED | KEPT
CALL_DECAY = 0.5
CALL_DEPTH = 4
CONTAINER_ROLES = frozenset({"repository", "context", "other"})


# --- HITS ---------------------------------------------------------------------------------------------------
def hits(A: sp.spmatrix | np.ndarray, *, tol: float = 1e-8, max_iter: int = 100) -> tuple[np.ndarray, np.ndarray]:
    """Power iteration on adjacency ``A`` (``A[i, j]`` = weight of i → j). Returns (hubs, authorities),
    each normalized to max = 1. Same fixed point as ``networkx.hits`` (which normalizes to sum = 1)."""
    A = sp.csr_matrix(A, dtype=float)
    n = A.shape[0]
    if n == 0:
        return np.zeros(0), np.zeros(0)
    AT = A.T.tocsr()
    h = np.full(n, 1.0 / n)
    for _ in range(max_iter):
        last = h
        a = AT @ h
        h = A @ a
        m = h.max()
        if m == 0:
            return np.zeros(n), np.zeros(n)
        h = h / m
        if np.abs(h - last).sum() < tol:
            break
    a = AT @ h
    return h / h.max(), (a / a.max() if a.max() > 0 else a)


def dependency_edges(sg: SpireGraph, *, call_closure: bool = True) -> dict[tuple[str, str], float]:
    """``{(dependent, dependency): weight}`` — the dependency view as an edge dict."""
    acc: dict[tuple[str, str], float] = {}

    def put(a: str, b: str, w: float) -> None:
        if a != b:
            acc[(a, b)] = max(acc.get((a, b), 0.0), w)

    for u, v, d in sg.edges_of(*DEPENDENCY_KINDS):
        if d["kind"] == "has_constraint" and d.get("role") == "table":
            continue
        src, dst = (v, u) if d["kind"] in REVERSED else (u, v)
        put(src, dst, float(d.get("weight", 1.0)))
    if call_closure:
        direct = {}
        for (a, b), w in acc.items():
            direct.setdefault(a, {})[b] = w
        callees = {}
        for callee, caller, _ in sg.edges_of("exec_by"):
            callees.setdefault(caller, set()).add(callee)
        for caller in callees:
            frontier, seen, factor = set(callees[caller]), {caller}, CALL_DECAY
            for _ in range(CALL_DEPTH):
                nxt = set()
                for c in sorted(frontier - seen):
                    seen.add(c)
                    for dep, w in direct.get(c, {}).items():
                        if not dep.startswith("proc:"):
                            put(caller, dep, w * factor)
                    nxt |= callees.get(c, set())
                frontier, factor = nxt, factor * CALL_DECAY
    _container_closure(sg, acc, put)
    return acc


def _container_closure(sg: SpireGraph, acc: dict[tuple[str, str], float], put) -> None:
    """A repository / context class or a Python module depends on its members' SQL dependencies (§4.3)."""
    members: dict[str, list[str]] = {}
    for parent, child, _ in sg.edges_of("app_contains"):
        node = sg.node(parent)
        if node["kind"] == "py_module" or (node["kind"] == "cs_class" and (node.get("class_role") or "other")
                                           in CONTAINER_ROLES):
            members.setdefault(parent, []).append(child)
    if not members:
        return
    deps: dict[str, set[str]] = {}
    for (a, b) in acc:
        deps.setdefault(a, set()).add(b)
    for parent, children in sorted(members.items()):
        for child in sorted(children):
            for dep in sorted(deps.get(child, ())):
                if sg.node(dep).get("language") is None:   # SQL dependencies only
                    put(parent, dep, 1.0)


def dependency_view(sg: SpireGraph, *, call_closure: bool = True) -> tuple[sp.csr_matrix, list[str]]:
    ids = sorted(sg.g.nodes)
    idx = {n: i for i, n in enumerate(ids)}
    rows, cols, vals = [], [], []
    acc = {(idx[a], idx[b]): w for (a, b), w in dependency_edges(sg, call_closure=call_closure).items()}
    for (i, j), w in acc.items():
        rows.append(i)
        cols.append(j)
        vals.append(w)
    A = sp.csr_matrix((vals, (rows, cols)), shape=(len(ids), len(ids)))
    return A, ids


def rank_graph(sg: SpireGraph, *, tol: float = 1e-8, max_iter: int = 100) -> dict[str, tuple[float, float]]:
    """HITS on the dependency view; sets ``hits_authority`` / ``hits_hub`` on every node.
    Returns ``{node_id: (authority, hub)}``."""
    A, ids = dependency_view(sg)
    hub, auth = hits(A, tol=tol, max_iter=max_iter)
    auth = auth.copy()
    idx = {n: i for i, n in enumerate(ids)}
    for t in sg.nodes_of("table", "temp"):
        cols = sg.consumers(t, "has_column")
        if cols:
            auth[idx[t]] += sum(auth[idx[c]] for c in cols)
    if auth.max() > 0:
        auth /= auth.max()
    out = {}
    for n, i in idx.items():
        a, h = float(auth[i]), float(hub[i])
        sg.node(n)["hits_authority"] = a
        sg.node(n)["hits_hub"] = h
        out[n] = (a, h)
    return out


# --- Co-HITS ------------------------------------------------------------------------------------------------
def adjacency(rows: Mapping[str, Mapping[str, float]] | Sequence[tuple[str, Mapping[str, float]]]
              ) -> tuple[sp.csr_matrix, list[str], list[str]]:
    """``{row_id: {col: weight}}`` (or ordered pairs) → (W, row ids in input order, col ids sorted).

    Mirrors the prototype's ``convert_json_to_adjacency_matrix`` (documents keep their order, keywords
    are sorted)."""
    items = list(rows.items()) if isinstance(rows, Mapping) else list(rows)
    row_ids = [r for r, _ in items]
    col_ids = sorted({c for _, cs in items for c in cs})
    cidx = {c: j for j, c in enumerate(col_ids)}
    r, c, v = [], [], []
    for i, (_, cs) in enumerate(items):
        for col, w in cs.items():
            r.append(i)
            c.append(cidx[col])
            v.append(float(w))
    return sp.csr_matrix((v, (r, c)), shape=(len(row_ids), len(col_ids))), row_ids, col_ids


def _scale_rows(W: sp.csr_matrix) -> sp.csr_matrix:
    s = np.asarray(W.sum(axis=1)).ravel()
    inv = np.divide(1.0, s, out=np.zeros_like(s), where=s > 0)
    return sp.diags(inv) @ W


def cohits_propagate(W: sp.spmatrix, x0: np.ndarray, y0: np.ndarray, *, lam: float = 0.8,
                     iterations: int = 10) -> tuple[np.ndarray, np.ndarray, list[list[int]]]:
    """Co-HITS (Deng et al., the prototype's equations (3)/(4)) on a rows × cols weight matrix.

    ``W_u`` = row-normalized W (row → col), ``W_v`` = column-normalized W (col → row)::

        x = (1-λ)·x₀ + λ·W_v y      (x_i = Σ_j W[i,j]/colsum_j · y_j)
        y = (1-λ)·y₀ + λ·W_uᵀ x     (y_j = Σ_i W[i,j]/rowsum_i · x_i)

    Returns (x, y, new_active_cols_per_iteration) — the last is the prototype's ``keywordsByIteration``.
    """
    W = sp.csr_matrix(W, dtype=float)
    Wu = _scale_rows(W)                       # rows sum to 1
    Wv = _scale_rows(W.T.tocsr()).T.tocsr()   # columns sum to 1
    x0 = np.asarray(x0, dtype=float)
    y0 = np.asarray(y0, dtype=float)
    x, y = x0.copy(), y0.copy()
    seen = set(np.flatnonzero(y > 0).tolist())
    expansions: list[list[int]] = []
    for _ in range(iterations):
        x = (1 - lam) * x0 + lam * (Wv @ y)
        y = (1 - lam) * y0 + lam * (Wu.T @ x)
        active = set(np.flatnonzero(y > 0).tolist())
        expansions.append(sorted(active - seen))
        seen |= active
    return x, y, expansions


def cohits(rows: Mapping[str, Mapping[str, float]], seeds: Sequence[str], *, lam: float = 0.8,
           iterations: int = 10) -> tuple[dict[str, float], dict[str, float]]:
    """Seeded Co-HITS: ``seeds`` are column ids (case-insensitive) with initial score 1. Returns
    (row scores, col scores) — the prototype's first two return values."""
    W, row_ids, col_ids = adjacency(rows)
    q = {s.lower() for s in seeds}
    y0 = np.array([1.0 if c.lower() in q else 0.0 for c in col_ids])
    x, y, _ = cohits_propagate(W, np.zeros(len(row_ids)), y0, lam=lam, iterations=iterations)
    return dict(zip(row_ids, x.tolist())), dict(zip(col_ids, y.tolist()))


__all__ = ["CALL_DECAY", "DEPENDENCY_KINDS", "adjacency", "dependency_edges", "cohits", "cohits_propagate", "dependency_view", "hits", "rank_graph"]
