"""2D projection of object embeddings for the vector-proximity map (PLAN.md §11.2). numpy only.

- ``normalize``: row-wise L2 normalization (zero rows stay zero).
- ``pca_2d``: SVD of the centred matrix, projected onto the first two components. **Sign convention**: each
  component is flipped so that its largest-absolute loading is positive, so the picture does not mirror
  between runs or platforms. Returns the coordinates and each component's share of the variance.
- ``kmeans``: Lloyd's algorithm with k-means++ seeding from ``numpy.random.default_rng(seed)``, at most
  ``max_iter`` iterations, on the full normalized vectors (not on the 2D projection). Empty clusters are
  re-seeded with the point farthest from its centre. Same inputs → same labels.
- ``choose_k``: ``clamp(round(sqrt(n / 2)), 2, max_k)``, never more than ``n``.
- ``mean_vector``: the mean of an object's chunk vectors, L2-normalized.
- ``build_vector_map``: the ``/vector-map`` payload. Its members are the radius nodes, the blockers and the
  seed's table, plus up to ``related`` nearest neighbours per member, capped at ``limit`` (members first, then
  neighbours by similarity).
  - ``nearest_in_radius`` / ``similarity`` give the closest radius member by cosine.
  - ``semantic_only`` marks a point outside the radius at least ``coupling_threshold`` similar to a radius
    member: a candidate semantic coupling with no AST edge.
  - A cluster's label is the most common table its members read or write, plus their most common object type.
  - Fewer than 3 vectors, or no index at all, gives ``points: []`` and a ``notice``.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Any, Protocol, Sequence

import numpy as np


def normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return np.divide(x, norms, out=np.zeros_like(x), where=norms > 0)


def mean_vector(chunks: Sequence[Sequence[float]]) -> np.ndarray:
    m = np.mean(np.asarray(chunks, dtype=np.float64), axis=0)
    n = np.linalg.norm(m)
    return m / n if n > 0 else m


def pca_2d(x: np.ndarray) -> tuple[np.ndarray, list[float]]:
    """(n × 2 coordinates, explained-variance ratios of the two components)."""
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[0]
    if n == 0:
        return np.zeros((0, 2)), [0.0, 0.0]
    xc = x - x.mean(axis=0)
    _, s, vt = np.linalg.svd(xc, full_matrices=False)
    comps = np.zeros((2, x.shape[1]))
    k = min(2, vt.shape[0])
    comps[:k] = vt[:k]
    for i in range(k):
        j = int(np.argmax(np.abs(comps[i])))
        if comps[i, j] < 0:
            comps[i] = -comps[i]
    coords = xc @ comps.T
    var = s ** 2
    total = float(var.sum())
    ratios = [float(var[i] / total) if total > 0 and i < len(var) else 0.0 for i in range(2)]
    return coords, ratios


def choose_k(n: int, max_k: int = 6) -> int:
    if n <= 1:
        return 1
    return max(1, min(n, max(2, min(max_k, round(math.sqrt(n / 2))))))


def kmeans(x: np.ndarray, k: int, *, seed: int = 42, max_iter: int = 100) -> tuple[np.ndarray, np.ndarray]:
    """(labels, centres). Deterministic for the same ``x``, ``k`` and ``seed``."""
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[0]
    if n == 0:
        return np.zeros(0, dtype=int), np.zeros((0, x.shape[1] if x.ndim == 2 else 0))
    k = max(1, min(k, n))
    rng = np.random.default_rng(seed)
    centres = [x[int(rng.integers(n))]]
    for _ in range(1, k):                                     # k-means++
        d2 = np.min(((x[:, None, :] - np.asarray(centres)[None]) ** 2).sum(-1), axis=1)
        total = d2.sum()
        idx = int(rng.choice(n, p=d2 / total)) if total > 0 else int(rng.integers(n))
        centres.append(x[idx])
    c = np.asarray(centres)
    labels = np.full(n, -1)
    for _ in range(max_iter):
        d = ((x[:, None, :] - c[None]) ** 2).sum(-1)
        new = np.argmin(d, axis=1)
        for j in range(k):
            if not np.any(new == j):                          # re-seed an empty cluster
                far = int(np.argmax(d[np.arange(n), new]))
                new[far] = j
        if np.array_equal(new, labels):
            break
        labels = new
        c = np.asarray([x[labels == j].mean(axis=0) for j in range(k)])
    return labels, c


class VectorSource(Protocol):
    def vectors(self, node_ids: Sequence[str]) -> tuple[dict[str, list[list[float]]], dict[str, dict[str, Any]],
                                                        set[str]]: ...

    def neighbors(self, vector: list[float], *, limit: int, exclude: Sequence[str] = ()) -> list[tuple[str, float]]: ...


_LAYER = {"sql": "tsql", "csharp": "csharp", "python": "python"}


def _empty(event_id: str, notice: str, missing: list[str]) -> dict[str, Any]:
    return {"event_id": event_id, "points": [], "clusters": [], "explained_variance": [0.0, 0.0],
            "missing": missing, "notice": notice}


def build_vector_map(event_id: str, members: list[dict[str, Any]], store: VectorSource, *, related: int = 3,
                     limit: int = 150, coupling_threshold: float = 0.75, max_clusters: int = 6,
                     seed: int = 42) -> dict[str, Any]:
    """``members``: ``{node_id, in_radius, hop, severity, role}`` dicts in priority order (radius nodes first)."""
    meta = {m["node_id"]: m for m in members}
    vecs, payloads, pending = store.vectors(list(meta))
    missing = sorted(n for n in meta if n in pending)
    present = [n for n in meta if n in vecs][:limit]
    if len(present) < 3:
        why = (f"{len(missing)} objects have no embedding yet (Ollama offline?); the map appears once they are "
               "embedded." if missing else "fewer than 3 objects of this radius are in the vector index.")
        return _empty(event_id, why, missing)
    mv = {n: mean_vector(vecs[n]) for n in present}
    # nearest neighbours of each member, best similarity first
    sims: dict[str, float] = {}
    if related > 0:
        for n in present:
            for nid, score in store.neighbors(mv[n].tolist(), limit=related, exclude=list(meta)):
                sims[nid] = max(score, sims.get(nid, -1.0))
    room = max(0, limit - len(present))
    extra = [n for n, _ in sorted(sims.items(), key=lambda x: (-x[1], x[0]))][:room]
    if extra:
        nv, npay, _ = store.vectors(extra)
        payloads.update(npay)
        extra = [n for n in extra if n in nv]
        mv.update({n: mean_vector(nv[n]) for n in extra})
    ids = present + extra
    x = normalize(np.stack([mv[n] for n in ids]))
    coords, ratios = pca_2d(x)
    labels, _ = kmeans(x, choose_k(len(ids), max_clusters), seed=seed)
    radius_idx = [i for i, n in enumerate(ids) if meta.get(n, {}).get("in_radius")]
    sim = x @ x.T
    # scale coordinates to [-1, 1] on the larger axis so the UI can fit them without knowing the spread
    span = float(np.max(np.abs(coords))) if coords.size else 0.0
    scaled = coords / span if span > 0 else coords
    points = []
    for i, n in enumerate(ids):
        m = meta.get(n, {})
        p = payloads.get(n, {})
        near, near_sim = None, None
        cands = [j for j in radius_idx if j != i]
        if cands:
            j = max(cands, key=lambda j: (sim[i, j], -j))
            near, near_sim = ids[j], round(float(sim[i, j]), 6)
        in_radius = bool(m.get("in_radius"))
        points.append({
            "node_id": n, "label": p.get("object_name") or (n.split(":", 1)[-1]),
            "layer": _LAYER.get(p.get("language") or "sql", "tsql"),
            "asset_kind": n.split(":", 1)[0], "object_type": p.get("object_type"),
            "x": round(float(scaled[i, 0]), 6), "y": round(float(scaled[i, 1]), 6), "cluster": int(labels[i]),
            "in_radius": in_radius, "role": m.get("role", "neighbor"), "hop": m.get("hop"),
            "severity": m.get("severity"), "nearest_in_radius": near, "similarity": near_sim,
            "semantic_only": (not in_radius and m.get("role") not in ("seed", "blocker") and near_sim is not None
                              and near_sim >= coupling_threshold),
        })
    clusters = []
    for c in sorted({pt["cluster"] for pt in points}):
        mem = [pt for pt in points if pt["cluster"] == c]
        tables: Counter[str] = Counter()
        types: Counter[str] = Counter()
        for pt in mem:
            pay = payloads.get(pt["node_id"], {})
            tables.update(set(pay.get("reads_tables") or ()) | set(pay.get("writes_tables") or ()))
            if pt["asset_kind"] == "table":
                tables[pt["node_id"].split(":", 1)[1]] += 1
            types[pt["object_type"] or pt["asset_kind"].upper()] += 1
        top_t = min(tables.items(), key=lambda kv: (-kv[1], kv[0]))[0] if tables else None
        top_k = min(types.items(), key=lambda kv: (-kv[1], kv[0]))[0]
        clusters.append({"id": c, "label": " · ".join(x for x in (top_t, top_k) if x), "size": len(mem),
                         "centroid": [round(float(np.mean([pt["x"] for pt in mem])), 6),
                                      round(float(np.mean([pt["y"] for pt in mem])), 6)]})
    notice = (f"{len(missing)} objects have no embedding yet; they appear once Ollama is back."
              if missing else None)
    return {"event_id": event_id, "points": points, "clusters": clusters,
            "explained_variance": [round(r, 6) for r in ratios], "missing": missing, "notice": notice}


__all__ = ["build_vector_map", "choose_k", "kmeans", "mean_vector", "normalize", "pca_2d"]
