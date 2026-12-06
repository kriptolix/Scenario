"""Layer 2: relief (spec 10.3)."""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from core.config import RELIEF_ORDER
from core.noise import fractal_noise
from geometry.anchors import anchors_of, is_hard, resolve_cells
from models.field import coerce

NAME = "relief"


def relief_bounds(settings) -> np.ndarray:
    rc = settings.niche_doc["relief_classes"]
    return np.array([rc[k][0] for k in RELIEF_ORDER[1:]], dtype=float)   # lower edge of hills..high_mountain


def classify(elev: np.ndarray, settings) -> np.ndarray:
    return np.searchsorted(relief_bounds(settings), elev, side="right").astype(np.int8)


def _polyline_distance(pts: np.ndarray, poly: np.ndarray):
    """Distance from points to a polyline, plus the 0..1 position of the closest point along it."""
    a, b = poly[:-1], poly[1:]
    ab = b - a
    seglen = np.hypot(*ab.T)
    cum = np.concatenate([[0], np.cumsum(seglen)])
    best = np.full(len(pts), np.inf)
    pos = np.zeros(len(pts))
    for i in range(len(a)):
        t = np.clip(((pts - a[i]) @ ab[i]) / max(float(ab[i] @ ab[i]), 1e-9), 0, 1)
        proj = a[i] + t[:, None] * ab[i]
        d = np.hypot(*(pts - proj).T)
        better = d < best
        best = np.where(better, d, best)
        pos = np.where(better, (cum[i] + t * seglen[i]) / max(cum[-1], 1e-9), pos)
    return best, pos


def _contour_walk(mesh, coast_field_units, grad, land, rng, length, start, d_target):
    """Polyline parallel to the nearest coast: follows a contour of the coast-distance field."""
    tree = cKDTree(mesh.centroids)
    step = 1.4 * mesh.spacing
    p = start.copy()
    direction = None
    pts = [p.copy()]
    for _ in range(int(length / step)):
        _, i = tree.query(p)
        if not land[i]:
            break
        g = grad[i]
        gn = np.hypot(*g)
        if gn < 1e-9:
            break
        g = g / gn
        perp = np.array([-g[1], g[0]])
        if direction is None:
            direction = perp * (1 if rng.random() < 0.5 else -1)
        if perp @ direction < 0:
            perp = -perp
        pull = np.clip((d_target - coast_field_units[i]) / max(d_target, 1e-9), -1, 1)
        new = perp + 0.6 * pull * g + rng.normal(0, 0.25, 2)
        new /= np.hypot(*new)
        direction = 0.7 * direction + 0.3 * new
        direction /= np.hypot(*direction)
        p = p + direction * step
        pts.append(p.copy())
    return np.array(pts)


def _cell_gradient(mesh, field):
    grad = np.zeros((mesh.n_cells, 2))
    C = mesh.centroids
    for c in range(mesh.n_cells):
        nb = mesh.nbr_idx[mesh.nbr_ptr[c]:mesh.nbr_ptr[c + 1]]
        if len(nb) < 2:
            continue
        d = C[nb] - C[c]
        df = field[nb] - field[c]
        A = d.T @ d + 1e-9 * np.eye(2)
        grad[c] = np.linalg.solve(A, d.T @ df)
    return grad


def _smooth(mesh, values, mask, passes):
    v = values.astype(float).copy()
    ptr, idx = mesh.nbr_ptr, mesh.nbr_idx
    for _ in range(passes):
        new = v.copy()
        for c in np.nonzero(mask)[0]:
            nb = idx[ptr[c]:ptr[c + 1]]
            nb = nb[mask[nb]]
            if len(nb):
                new[c] = 0.5 * v[c] + 0.5 * v[nb].mean()
        v = new
    return v


def run(world, rng, ctx) -> dict:
    mesh, S = world.mesh, world.settings
    R, sc = S.rules["relief"], world.scenario
    C, n = mesh.centroids, mesh.n_cells
    land = world.f("land")
    coast = world.f("coast_distance_km")
    spacing = mesh.spacing
    W, H = mesh.bounds
    max_el = float(R["max_elevation_m"])
    land_info = world.stages["landmass"].report

    # 1. base: gentle ramp with distance from the coast + low-frequency noise
    ramp = np.minimum(float(R["ramp_max_m"]), float(R["coast_ramp_m_per_100km"]) * np.maximum(coast, 0) / 100.0)
    noise = fractal_noise(C, rng, wavelength=float(R["noise"]["scale_cells"]) * spacing, octaves=3)
    elev = 45 + ramp + 0.6 * float(R["noise"]["amplitude_m"]) * noise

    # 2. ranges
    r_count = int(rng.integers(R["ranges"]["count"][0], R["ranges"]["count"][1] + 1))
    lengths = [rng.uniform(*R["ranges"]["length_pct_of_map"]) * W for _ in range(r_count)]
    ranges_meta = []
    arch = sc["landmass"]["archetype"]
    land_idx = np.nonzero(land)[0]
    coast_units = np.where(land, coast / mesh.km_per_unit, 0.0)
    grad = _cell_gradient(mesh, coast_units) if arch != "arc" else None

    polylines: list[np.ndarray] = []
    heights: list[float] = []
    for k in range(r_count):
        if arch == "arc" and land_info.get("spine"):
            spine = np.array(land_info["spine"])
            seg = np.hypot(*np.diff(spine, axis=0).T)
            cum = np.concatenate([[0], np.cumsum(seg)])
            total = cum[-1]
            L = min(lengths[k], 0.85 * total)
            s0 = rng.uniform(0, total - L)
            ss = np.linspace(s0, s0 + L, max(int(L / (1.4 * spacing)), 4))
            line = np.column_stack([np.interp(ss, cum, spine[:, 0]), np.interp(ss, cum, spine[:, 1])])
            normal = np.gradient(line, axis=0)
            normal = np.column_stack([-normal[:, 1], normal[:, 0]])
            normal /= np.maximum(np.hypot(*normal.T)[:, None], 1e-9)
            off = rng.normal(0, 2.0 * spacing) * 0.5 + 2 * spacing * fractal_noise(line, rng, wavelength=10 * spacing, octaves=2)
            line = line + normal * np.asarray(off)[:, None]
        else:
            if not len(land_idx):
                break
            deep = land_idx[(coast_units[land_idx] > 4 * spacing) & (coast_units[land_idx] < 14 * spacing)]
            pool = deep if len(deep) > 10 else land_idx
            start = C[rng.choice(pool)]
            d_target = float(rng.uniform(5, 10) * spacing)
            line = _contour_walk(mesh, coast_units, grad, land, rng, lengths[k], start, d_target)
        if len(line) < 2:
            continue
        polylines.append(line)
        heights.append(float(rng.uniform(*R["ridge_height_m"])))

    # range_at anchors: soft = an extra ridge through the point, hard = also enforced afterwards
    anchor_cells = []
    for a in anchors_of(world, "range_at"):
        cells = resolve_cells(world, {**a.properties["location"], "radius_cells": a.properties["location"].get("radius_cells", 3)})
        c0 = C[cells].mean(axis=0)
        ang = rng.uniform(0, np.pi)
        half = 0.5 * rng.uniform(*R["ranges"]["length_pct_of_map"]) * W
        d = np.array([np.cos(ang), np.sin(ang)]) * half
        ss = np.linspace(-1, 1, max(int(2 * half / (1.4 * spacing)), 4))
        polylines.append(c0 + ss[:, None] * d)
        heights.append(float(R["ridge_height_m"][1]))
        anchor_cells.append((a, cells))

    ridge = np.zeros(n)
    width_cells_range = R["ranges"]["width_cells"]
    for line, h in zip(polylines, heights):
        wc = float(rng.uniform(*width_cells_range))
        dist, pos = _polyline_distance(C, line)
        sigma = wc * spacing / 2.2     # width_cells ~ full width of the range foothills
        taper = np.sin(np.pi * np.clip(pos, 0, 1)) ** 0.5
        wob = 0.8 + 0.2 * fractal_noise(C, rng, wavelength=5 * spacing, octaves=2)
        contrib = h * np.exp(-(dist / sigma) ** 2) * (0.35 + 0.65 * taper) * wob
        ridge = np.maximum(ridge, contrib)
        ranges_meta.append({"polyline": line[::2].round(3).tolist(), "height_m": h, "width_cells": wc})
    elev = elev + ridge

    # 3. volcanoes near ranges: each range may host one cone, capped by `count`
    V = R["volcanic"]
    volcano_cells = np.zeros(n, dtype=bool)
    volcanoes = []
    max_v = int(rng.integers(V["count"][0], V["count"][1] + 1))
    cand = np.nonzero(land & (ridge > 0.3 * (ridge.max() if ridge.max() > 0 else 1)))[0]
    for _ in range(len(polylines)):
        if len(volcanoes) >= max_v or not len(cand):
            break
        if rng.random() < float(V["probability"]):
            c = int(rng.choice(cand))
            rad = float(V["radius_cells"]) * spacing
            d = np.hypot(*(C - C[c]).T)
            inside = (d <= rad) & land
            volcano_cells |= inside
            hgt = float(rng.uniform(*V["height_m"]))
            elev = elev + np.where(inside, hgt * np.clip(1 - d / rad, 0, 1) ** 1.2, 0.0)
            volcanoes.append({"cell": c, "radius_cells": float(V["radius_cells"]), "height_m": hgt})

    # 4. smoothing, clamp
    elev = _smooth(mesh, elev, land, int(R["smoothing_passes"]))
    elev = np.clip(elev, 1, max_el)
    # hard range anchors: make the anchor cells mountains
    anchors_rep = []
    bounds = relief_bounds(S)
    for a, cells in anchor_cells:
        if is_hard(a):
            elev[cells] = np.maximum(elev[cells], bounds[2] + 100)
    sea_deep = np.clip(float(R["sea_floor_m"][0]) + float(R["sea_floor_m"][1] - R["sea_floor_m"][0]) * np.clip(-coast / 600.0, 0, 1),
                       R["sea_floor_m"][1], R["sea_floor_m"][0])
    elev = np.where(land, elev, sea_deep)
    elev = np.round(elev)
    rcls = classify(elev, S)
    for a, cells in anchor_cells:
        ok = bool((rcls[cells] >= RELIEF_ORDER.index("mountain")).mean() >= (1.0 if is_hard(a) else 0.5))
        anchors_rep.append({"id": a.id, "kind": "range_at", "strength": a.properties["strength"],
                            "status": "honored" if ok else "unmet",
                            "reason": None if ok else "the requested cells did not reach mountain relief"})
    ctx["anchors"].extend(anchors_rep)

    # slope: steepest elevation difference to a neighbor, normalized by distance (tangent / slope_ref)
    slope = np.zeros(n)
    for c in range(n):
        nb = mesh.nbr_idx[mesh.nbr_ptr[c]:mesh.nbr_ptr[c + 1]]
        if len(nb) and land[c]:
            nb = nb[land[nb]]
            if len(nb):
                dist_m = np.hypot(*(C[nb] - C[c]).T) * mesh.km_per_unit * 1000.0
                slope[c] = np.max(np.abs(elev[nb] - elev[c]) / dist_m)
    slope = np.clip(slope / float(R["slope_ref"]), 0, 1)

    world.fields["elevation_m"] = coerce("elevation_m", elev)
    world.fields["relief_class"] = coerce("relief_class", rcls)
    world.field_enums["relief_class"] = list(RELIEF_ORDER)
    world.fields["slope"] = coerce("slope", slope)
    world.fields["volcanic"] = coerce("volcanic", volcano_cells)
    cls_counts = {RELIEF_ORDER[i]: int(((rcls == i) & land).sum()) for i in range(len(RELIEF_ORDER))}
    return {"ranges": ranges_meta, "volcanoes": volcanoes, "relief_counts": cls_counts,
            "max_elevation_m": float(elev[land].max()) if land.any() else 0.0}
