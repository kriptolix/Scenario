"""Derived mesh topology: areas, centroids, neighbors, vertex adjacency (spec 8.2, 10.1.4)."""
from __future__ import annotations

import numpy as np

from models.mesh import Mesh


def polygon_area_centroid(pts: np.ndarray) -> tuple[float, np.ndarray]:
    x, y = pts[:, 0], pts[:, 1]
    x1, y1 = np.roll(x, -1), np.roll(y, -1)
    cross = x * y1 - x1 * y
    a = cross.sum() / 2.0
    if abs(a) < 1e-12:
        return 0.0, pts.mean(axis=0)
    cx = ((x + x1) * cross).sum() / (6 * a)
    cy = ((y + y1) * cross).sum() / (6 * a)
    return abs(a), np.array([cx, cy])


def build_topology(mesh: Mesh) -> Mesh:
    n = mesh.n_cells
    areas = np.zeros(n)
    cents = np.zeros((n, 2))
    for i, ring in enumerate(mesh.cells):
        a, c = polygon_area_centroid(mesh.vertices[ring])
        areas[i], cents[i] = a, c
    mesh.areas, mesh.centroids = areas, cents

    edges = mesh.edges
    v0, v1 = edges[:, 0], edges[:, 1]
    lengths = np.hypot(*(mesh.vertices[v0] - mesh.vertices[v1]).T) if len(edges) else np.zeros(0)
    interior = (edges[:, 2] >= 0) & (edges[:, 3] >= 0)
    ratio = float(mesh.params.get("min_shared_edge_ratio", 0.05))
    mean_len = float(lengths.mean()) if len(lengths) else 1.0

    pair_len: dict[tuple[int, int], float] = {}
    pair_edges: dict[tuple[int, int], list[int]] = {}
    for e in np.nonzero(interior)[0]:
        a, b = int(edges[e, 2]), int(edges[e, 3])
        key = (a, b) if a < b else (b, a)
        pair_len[key] = pair_len.get(key, 0.0) + float(lengths[e])
        pair_edges.setdefault(key, []).append(int(e))
    mesh.pair_edges = pair_edges

    adj: list[list[tuple[int, float]]] = [[] for _ in range(n)]
    for (a, b), ln in pair_len.items():
        if ln > ratio * mean_len:            # corner contact does not count as adjacency
            adj[a].append((b, ln))
            adj[b].append((a, ln))
    ptr = np.zeros(n + 1, dtype=np.int64)
    idx, ln_out = [], []
    for c in range(n):
        adj[c].sort()
        ptr[c + 1] = ptr[c] + len(adj[c])
        idx.extend(x for x, _ in adj[c])
        ln_out.extend(l for _, l in adj[c])
    mesh.nbr_ptr = ptr
    mesh.nbr_idx = np.array(idx, dtype=np.int64)
    mesh.nbr_len = np.array(ln_out, dtype=float)

    vc: list[set[int]] = [set() for _ in range(mesh.n_vertices)]
    for i, ring in enumerate(mesh.cells):
        for v in ring:
            vc[int(v)].add(i)
    mesh.vertex_cells = [sorted(s) for s in vc]
    vn: list[set[int]] = [set() for _ in range(mesh.n_vertices)]
    for a, b in zip(v0.tolist(), v1.tolist()):
        vn[a].add(b)
        vn[b].add(a)
    mesh.vertex_nbrs = [sorted(s) for s in vn]
    mesh.edge_lookup = {((a, b) if a < b else (b, a)): i for i, (a, b) in enumerate(zip(v0.tolist(), v1.tolist()))}
    return mesh
