"""Irregular Voronoi mesh generation (spec 10.1)."""
from __future__ import annotations

import numpy as np
from scipy.spatial import Voronoi, cKDTree

from core.mesh.topology import build_topology, polygon_area_centroid
from models.mesh import Mesh


def poisson_disk(width: float, height: float, radius: float, target: int, rng: np.random.Generator,
                 batch: int = 24000) -> np.ndarray:
    """Dart throwing in vectorized batches: every point keeps `radius` distance from all others.

    Stops when `target` points are placed or the domain is jammed (acceptance dries up).
    """
    pts = np.zeros((0, 2))
    r2 = radius * radius
    stale = 0
    while len(pts) < target and stale < 4:
        cand = rng.random((batch, 2)) * (width, height)
        if len(pts):
            d, _ = cKDTree(pts).query(cand, k=1)
            cand = cand[d >= radius]
        if not len(cand):
            stale += 1
            continue
        # resolve conflicts inside the batch greedily in random (= index) order
        pairs = cKDTree(cand).query_pairs(radius, output_type="ndarray")
        if len(pairs):
            nbrs: dict[int, list[int]] = {}
            for a, b in pairs.tolist():
                nbrs.setdefault(a, []).append(b)
                nbrs.setdefault(b, []).append(a)
            dead = np.zeros(len(cand), dtype=bool)
            keep = np.ones(len(cand), dtype=bool)
            for i in sorted(nbrs):
                if dead[i]:
                    keep[i] = False
                    continue
                for j in nbrs[i]:
                    if j > i:
                        dead[j] = True
            cand = cand[keep]
        gained = len(cand)
        stale = stale + 1 if gained < 0.002 * max(len(pts), 100) else 0
        pts = np.vstack([pts, cand])
    return pts[:target]


def _voronoi_bounded(sites: np.ndarray, W: float, H: float):
    """Voronoi diagram with the sites mirrored across the four borders.

    The bisector between a site and its mirror image *is* the border, so every
    original cell is bounded and already clipped to the rectangle.
    """
    n = len(sites)
    mirrors = [np.column_stack([-sites[:, 0], sites[:, 1]]),
               np.column_stack([2 * W - sites[:, 0], sites[:, 1]]),
               np.column_stack([sites[:, 0], -sites[:, 1]]),
               np.column_stack([sites[:, 0], 2 * H - sites[:, 1]])]
    allpts = np.vstack([sites] + mirrors)
    vor = Voronoi(allpts)
    return vor, n


def _cell_rings(vor: Voronoi, n: int, sites: np.ndarray):
    rings = []
    for i in range(n):
        reg = vor.regions[vor.point_region[i]]
        if -1 in reg or len(reg) < 3:
            raise RuntimeError("unbounded Voronoi cell; mirroring failed")
        pts = vor.vertices[reg]
        order = np.argsort(np.arctan2(pts[:, 1] - sites[i, 1], pts[:, 0] - sites[i, 0]))
        rings.append(np.array(reg)[order])
    return rings


def _lloyd(sites: np.ndarray, W: float, H: float, iterations: int) -> np.ndarray:
    for _ in range(iterations):
        vor, n = _voronoi_bounded(sites, W, H)
        rings = _cell_rings(vor, n, sites)
        new = np.empty_like(sites)
        for i, ring in enumerate(rings):
            _, c = polygon_area_centroid(vor.vertices[ring])
            new[i] = c
        sites = np.clip(new, [1e-6, 1e-6], [W - 1e-6, H - 1e-6])
    return sites


def generate_mesh(target_cells: int, rules: dict, rng: np.random.Generator) -> Mesh:
    """Build the mesh for roughly `target_cells` cells (within 2%)."""
    W, H = (float(x) for x in rules["mesh"]["map_size"])
    radius = 0.85 * np.sqrt(W * H / target_cells)
    pts = None
    for attempt in range(5):
        pts = poisson_disk(W, H, radius, int(target_cells * 1.01), rng)
        if abs(len(pts) - target_cells) <= 0.02 * target_cells or len(pts) >= target_cells:
            break
        radius *= 0.97 * np.sqrt(len(pts) / target_cells)       # jammed below target: shrink and retry
    pts = pts[: int(target_cells * 1.02)] if len(pts) > target_cells * 1.02 else pts
    pts = _lloyd(pts, W, H, int(rules["mesh"]["relaxation_iterations"]))
    order = np.lexsort((pts[:, 0], pts[:, 1]))              # by y, then x
    sites = pts[order]

    vor, n = _voronoi_bounded(sites, W, H)
    rings = _cell_rings(vor, n, sites)

    # compact + deduplicate vertices (qhull can return coincident vertices for cocircular sites)
    used = np.unique(np.concatenate(rings))
    raw = vor.vertices[used]
    snapped = raw.copy()
    tol = 1e-6 * max(W, H)
    snapped[np.abs(snapped[:, 0]) < tol, 0] = 0.0
    snapped[np.abs(snapped[:, 0] - W) < tol, 0] = W
    snapped[np.abs(snapped[:, 1]) < tol, 1] = 0.0
    snapped[np.abs(snapped[:, 1] - H) < tol, 1] = H
    keys = np.round(snapped / (1e-5 * max(W, H))).astype(np.int64)
    _, first, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    inverse = inverse.reshape(-1)
    vertices = snapped[first]
    remap = {int(old): int(inverse[k]) for k, old in enumerate(used)}

    cells = []
    for ring in rings:
        r = [remap[int(v)] for v in ring]
        dedup = [r[0]] + [v for k, v in enumerate(r[1:], 1) if v != r[k - 1]]
        if len(dedup) > 1 and dedup[0] == dedup[-1]:
            dedup.pop()
        cells.append(np.array(dedup, dtype=np.int64))

    # edges with both side cells
    sides: dict[tuple[int, int], list[int]] = {}
    for ci, ring in enumerate(cells):
        for k in range(len(ring)):
            a, b = int(ring[k]), int(ring[(k + 1) % len(ring)])
            if a == b:
                continue
            sides.setdefault((a, b) if a < b else (b, a), []).append(ci)
    edge_rows = []
    for (a, b), cs in sorted(sides.items()):
        edge_rows.append((a, b, cs[0], cs[1] if len(cs) > 1 else -1))
    edges = np.array(edge_rows, dtype=np.int64).reshape(-1, 4)

    mesh = Mesh(bounds=(W, H), sites=sites, vertices=vertices, cells=cells, edges=edges,
                params={"target_cells": int(target_cells), "relaxation_iterations": int(rules["mesh"]["relaxation_iterations"]),
                        "min_shared_edge_ratio": float(rules["mesh"]["min_shared_edge_ratio"]),
                        "radius": float(radius)})
    return build_topology(mesh)
