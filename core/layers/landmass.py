"""Layer 1: land and sea (spec 10.2)."""
from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from core.noise import fractal_noise
from geometry.anchors import anchors_of, is_hard, resolve_cells
from models.field import coerce

NAME = "landmass"


def adjacency_matrix(mesh) -> csr_matrix:
    n = mesh.n_cells
    rows = np.repeat(np.arange(n), np.diff(mesh.nbr_ptr))
    return csr_matrix((np.ones(len(rows), dtype=np.int8), (rows, mesh.nbr_idx)), shape=(n, n))


def _components(adj: csr_matrix, mask: np.ndarray):
    """Connected components of the sub-graph induced by `mask`. Returns labels (-1 outside) and sizes."""
    idx = np.nonzero(mask)[0]
    labels = -np.ones(len(mask), dtype=np.int64)
    if not len(idx):
        return labels, np.zeros(0, dtype=np.int64)
    sub = adj[idx][:, idx]
    k, lab = connected_components(sub, directed=False)
    labels[idx] = lab
    return labels, np.bincount(lab, minlength=k)


def _bezier(p: np.ndarray, t: np.ndarray) -> np.ndarray:
    t = t[:, None]
    return ((1 - t) ** 3) * p[0] + 3 * ((1 - t) ** 2) * t * p[1] + 3 * (1 - t) * (t ** 2) * p[2] + (t ** 3) * p[3]


def _seg_distance(pts: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ab = b - a
    t = np.clip(((pts - a) @ ab) / max(float(ab @ ab), 1e-9), 0, 1)
    proj = a + t[:, None] * ab
    return np.hypot(*(pts - proj).T)


def _potential(world, rng, n_main: int, info: dict) -> np.ndarray:
    mesh, R, sc = world.mesh, world.settings.rules["landmass"], world.scenario
    W, H = mesh.bounds
    C = mesh.centroids
    target_area = sc["land_cells"] * mesh.mean_cell_area
    arch = sc["landmass"]["archetype"]
    if arch == "arc":
        # a curved spine across the map: cubic Bezier through random control points
        y = lambda lo, hi: rng.uniform(lo, hi) * H
        ys = [y(0.64, 0.86), y(-0.02, 0.2), y(-0.02, 0.2), y(0.64, 0.86)]   # an arc bowing toward one side of the map
        if rng.random() < 0.5:
            ys = [H - v for v in ys]
        if rng.random() < 0.5:
            ys = ys[::-1]
        ctrl = np.array([[0.08 * W, ys[0]], [0.34 * W, ys[1]], [0.66 * W, ys[2]], [0.92 * W, ys[3]]])
        tt = np.linspace(0, 1, 240)
        spine = _bezier(ctrl, tt)
        seglen = np.hypot(*np.diff(spine, axis=0).T)
        length = float(seglen.sum())
        tree = cKDTree(spine)
        d, k = tree.query(C)
        t = tt[k]
        width = target_area / (length * 1.7)
        profile = 0.55 + 0.45 * np.sin(np.pi * np.clip(t, 0, 1)) ** 0.7
        pot = np.exp(-(d / (width * profile)) ** 2)
        # dips in the noise split the arc into `n_main` islands
        gaps = []
        if n_main > 1:
            for g in range(1, n_main):
                gaps.append(np.clip(g / n_main + rng.uniform(-0.06, 0.06), 0.08, 0.92))
            gw = float(R["gap_width"])
            dip = np.zeros(len(C))
            for tg in gaps:
                dip = np.maximum(dip, np.exp(-((t - tg) / gw) ** 2))
            pot = pot * (1 - float(R["gap_depth"]) * dip)
        info.update(spine=spine[::8].round(3).tolist(), gaps=[float(g) for g in gaps])
    else:
        # The land body is an ellipse that always fits inside the sea margin. A circle sized by area alone is taller than the
        # map for large land fractions, and the margin then slices it flat along the top and bottom.
        margin = float(world.settings.rules["mesh"]["sea_margin_cells"]) * mesh.spacing
        frac = 1.0 if arch == "compact" else 0.62
        body = target_area * frac
        radius = np.sqrt(body / np.pi)
        fit = float(R["margin_fit"])                                   # share of the free half-extent the body may use (noise can push the coast out)
        ry = min(radius, fit * (0.5 * H - margin))
        rx = min(body / (np.pi * ry), fit * (0.5 * W - margin))
        ry = min(body / (np.pi * rx), fit * (0.5 * H - margin))
        reach = 1.28                                                   # the noisy coast can lie this far outside the ellipse
        cx = float(np.clip(0.5 * W + rng.uniform(-0.08, 0.08) * W, margin + reach * rx, W - margin - reach * rx))
        cy = float(np.clip(0.5 * H + rng.uniform(-0.08, 0.08) * H, margin + reach * ry, H - margin - reach * ry))
        warp = fractal_noise(C, rng, wavelength=radius * 1.6, octaves=2)
        r = np.hypot((C[:, 0] - cx) / rx, (C[:, 1] - cy) / ry) / (1 + 0.22 * warp)
        pot = np.exp(-(r ** 2))
        info.update(center=[cx, cy], radius=float(radius), radii=[float(rx), float(ry)])
        if arch == "peninsular":
            lobes = []
            for _ in range(int(rng.integers(R["lobes"][0], R["lobes"][1] + 1))):
                ang = rng.uniform(0, 2 * np.pi)
                length = radius * rng.uniform(1.0, 1.7)
                w = min(radius * rng.uniform(0.28, 0.42), 0.3 * (0.5 * H - margin))
                lo_xy = np.array([margin + reach * w, margin + reach * w])      # a lobe end keeps its whole width inside the margin
                hi_xy = np.array([W, H]) - lo_xy
                a = np.array([cx, cy]) + 0.4 * radius * np.array([np.cos(ang), np.sin(ang)])
                b = np.array([cx, cy]) + length * np.array([np.cos(ang), np.sin(ang)])
                a, b = np.clip(a, lo_xy, hi_xy), np.clip(b, lo_xy, hi_xy)
                pot = np.maximum(pot, 0.95 * np.exp(-(_seg_distance(C, a, b) / max(w, mesh.spacing)) ** 2))
                lobes.append({"a": a.tolist(), "b": b.tolist(), "width": float(w)})
            info["lobes"] = lobes
    noise = fractal_noise(C, rng, wavelength=float(R["noise_scale_cells"]) * mesh.spacing, octaves=4)
    return pot + float(R["noise_amplitude"]) * float(R["coast_roughness"]) * noise


def _fill_inland_seas(adj, land, sea_margin_cells_mask, max_fraction, n_land_ref, min_cells=0):
    sea = ~land
    labels, sizes = _components(adj, sea)
    outer = set(np.unique(labels[sea_margin_cells_mask & sea]).tolist()) - {-1}
    inner = [(int(sizes[c]), c) for c in range(len(sizes)) if c not in outer]
    allowed = max_fraction * n_land_ref
    inner.sort()
    out = land.copy()
    for s_, c in list(inner):                          # small enclosed seas are never kept: they read as lakes
        if s_ < min_cells:
            out[labels == c] = True
            inner.remove((s_, c))
    total = sum(s for s, _ in inner)
    for s, c in inner:                       # fill the smallest first until only the allowed amount remains
        if total <= allowed:
            break
        out[labels == c] = True
        total -= s
    return out


def run(world, rng, ctx) -> dict:
    mesh, S = world.mesh, world.settings
    R, sc = S.rules["landmass"], world.scenario
    W, H = mesh.bounds
    C = mesh.centroids
    n = mesh.n_cells
    adj = adjacency_matrix(mesh)
    mesh.set_scale(sc["land_km2"] / sc["land_cells"])

    lo, hi = sc["landmass"]["main_islands"]
    n_main = int(rng.integers(lo, hi + 1))
    info: dict = {"archetype": sc["landmass"]["archetype"], "main_islands_requested": n_main}
    pot = _potential(world, rng, n_main, info)

    # ---- soft / hard landmass_shape anchors
    hard_force: list[tuple[np.ndarray, bool, str]] = []
    for a in anchors_of(world, "landmass_shape"):
        cells = resolve_cells(world, {**a.properties["location"],
                                      "radius_cells": a.properties["location"].get("radius_cells", a.properties.get("params", {}).get("radius_cells", 5))})
        want_land = a.properties.get("params", {}).get("intent", "land") == "land"
        if is_hard(a):
            hard_force.append((cells, want_land, a.id))
        else:
            c0 = C[cells].mean(axis=0)
            r0 = max(len(cells) ** 0.5 * mesh.spacing, 4 * mesh.spacing)
            pot += (0.6 if want_land else -0.6) * np.exp(-(np.hypot(*(C - c0).T) / r0) ** 2)

    margin = float(R_mesh_margin(S)) * mesh.spacing
    border_dist = np.minimum.reduce([C[:, 0], W - C[:, 0], C[:, 1], H - C[:, 1]])
    in_margin = border_dist < margin
    pot = np.where(in_margin, -np.inf, pot)
    for cells, want_land, _ in hard_force:
        if not want_land:
            pot[cells] = -np.inf

    target = int(sc["land_cells"])
    tol = float(R["area_tolerance"])
    goal = target
    land = np.zeros(n, dtype=bool)
    removed_islands = 0
    filled = 0
    for it in range(10):
        order = np.argsort(-pot, kind="stable")          # equivalent to bisecting the threshold exactly
        land = np.zeros(n, dtype=bool)
        land[order[: max(1, goal)]] = True
        for cells, want_land, _ in hard_force:
            if want_land:
                land[cells] = True
        land &= ~in_margin
        # 1. drop tiny islands
        lab, sizes = _components(adj, land)
        for c, s in enumerate(sizes):
            if s < int(R["min_island_cells"]):
                land[lab == c] = False
        # 2. fill inner seas except the allowed fraction
        before_fill = land.copy()
        land = _fill_inland_seas(adj, land, in_margin, float(R["max_inland_sea_fraction"]), max(target, 1), int(R["min_inland_sea_cells"]))
        filled = int((land & ~before_fill).sum())          # reclaimed enclosed sea: extra land, not part of the area budget
        # 3. cap the area of small islands
        lab, sizes = _components(adj, land)
        orderc = np.argsort(-sizes)
        main = set(orderc[:n_main].tolist())
        small = [(int(sizes[c]), c) for c in orderc if c not in main]
        cap = float(sc["landmass"]["island_fraction_max"]) * land.sum()
        small.sort()                                    # smallest are dropped first
        tot = sum(s for s, _ in small)
        for s, c in small:
            if tot <= cap:
                break
            land[lab == c] = False
            tot -= s
            removed_islands += 1
        count = int(land.sum()) - filled                   # the budget is met by the natural land; filled seas come on top, so the
        if abs(count - target) <= tol * target:            # periphery (islands, peninsulas) is not shaved to pay for them
            break
        goal = max(1, goal + (target - count))
    for cells, want_land, _ in hard_force:
        if want_land:
            land[cells] = True

    # ---- distance to coast (km, negative at sea)
    sea_idx, land_idx = np.nonzero(~land)[0], np.nonzero(land)[0]
    half = 0.5 * mesh.spacing
    coast = np.zeros(n)
    if len(sea_idx) and len(land_idx):
        d_sea = cKDTree(C[sea_idx]).query(C[land_idx])[0]        # land -> nearest sea
        d_land = cKDTree(C[land_idx]).query(C[sea_idx])[0]
        coast[land_idx] = np.maximum(d_sea - half, 0.05 * mesh.spacing) * mesh.km_per_unit
        coast[sea_idx] = -np.maximum(d_land - half, 0.05 * mesh.spacing) * mesh.km_per_unit
    else:
        coast[:] = 1e3 if len(land_idx) else -1e3

    world.fields["land"] = coerce("land", land)
    world.fields["coast_distance_km"] = coerce("coast_distance_km", coast)

    lab, sizes = _components(adj, land)
    big = int((sizes >= 0.05 * land.sum()).sum())
    anchors_rep = []
    for a in anchors_of(world, "landmass_shape"):
        cells = resolve_cells(world, {**a.properties["location"],
                                      "radius_cells": a.properties["location"].get("radius_cells", a.properties.get("params", {}).get("radius_cells", 5))})
        want_land = a.properties.get("params", {}).get("intent", "land") == "land"
        ok = bool(land[cells].mean() >= 0.8) if want_land else bool((~land[cells]).mean() >= 0.8)
        if is_hard(a):
            ok = bool(land[cells].all()) if want_land else bool((~land[cells]).all())
        anchors_rep.append({"id": a.id, "kind": "landmass_shape", "strength": a.properties["strength"],
                            "status": "honored" if ok else "unmet",
                            "reason": None if ok else "landmass constraints (island rules or sea margin) overrode the anchor"})
    ctx["anchors"].extend(anchors_rep)

    return {"land_cells": int(land.sum()), "land_target": target,
            "land_error": float(abs(land.sum() - filled - target) / target), "filled_inland_sea_cells": int(filled), "components": int(len(sizes)),
            "main_islands": big, "removed_islands": removed_islands, "km_per_unit": mesh.km_per_unit,
            "map_total_cells": n, **info}


def R_mesh_margin(settings) -> float:
    return float(settings.rules["mesh"]["sea_margin_cells"])
