"""Layer 7: natural regions (coherent physical units) by agglomerating drainage basin x biome patches.

A region is *not* an administrative division: it is a stretch of land that behaves as one physical unit
(a river basin, a mountain range, a plateau, a coastal strip, an island). Two neighboring patches merge when
they share the drainage basin, climate, relief and biome; ridges and basin divides keep them apart.
"""
from __future__ import annotations

import heapq

import numpy as np

from core.config import RELIEF_ORDER
from core.layers.landmass import _components, adjacency_matrix
from models.field import coerce
from models.region import Region

NAME = "region"


def _initial_segments(world) -> tuple[np.ndarray, int]:
    """Connected patches of equal (basin, biome); lake cells borrow the biome of the land around them."""
    mesh, F = world.mesh, world.fields
    land = F["land"]
    n = mesh.n_cells
    biome = F["biome"].copy()
    nbr = mesh.neighbor_lists()
    changed = True
    while changed:
        changed = False
        for c in np.nonzero(land & (biome < 0))[0].tolist():
            vals = [biome[j] for j in nbr[c] if land[j] and biome[j] >= 0]
            if vals:
                biome[c] = max(set(vals), key=vals.count)
                changed = True
    basin = F["basin_id"]
    key = np.where(land, basin.astype(np.int64) * 1000 + np.maximum(biome, 0), -1)
    seg = -np.ones(n, dtype=np.int64)
    nxt = 0
    for c in np.nonzero(land)[0].tolist():
        if seg[c] >= 0:
            continue
        seg[c] = nxt
        stack = [c]
        while stack:
            x = stack.pop()
            for j in nbr[x]:
                if land[j] and seg[j] < 0 and key[j] == key[c]:
                    seg[j] = nxt
                    stack.append(j)
        nxt += 1
    return seg, nxt


def run(world, rng, ctx) -> dict:
    mesh, S = world.mesh, world.settings
    R = S.rules["region"]
    F = world.fields
    land = F["land"]
    n = mesh.n_cells
    W = R["weights"]
    ridge_step = float(S.rules["derived"]["ridge_step_m"])
    seg, nseg = _initial_segments(world)
    biome_sub = {r.metadata["index"]: r.subtype for r in world.regions_of("biome")}
    temp, precip, elev = F["temp_mean_c"], F["precip_mm"], F["elevation_m"].astype(float)
    lo = lambda a: float(a[land].min())
    rng_t = max(float(temp[land].max() - temp[land].min()), 1e-6)
    rng_p = max(float(precip[land].max() - precip[land].min()), 1e-6)
    rng_e = max(float(elev[land].max() - elev[land].min()), 1e-6)

    # segment statistics
    segs: dict[int, dict] = {}
    for c in np.nonzero(land)[0].tolist():
        d = segs.setdefault(int(seg[c]), {"n": 0, "t": 0.0, "p": 0.0, "e": 0.0, "biome": {}, "basin": {}, "cells": []})
        d["n"] += 1
        d["t"] += temp[c]
        d["p"] += precip[c]
        d["e"] += elev[c]
        b = biome_sub.get(int(F["biome"][c]), "lake")
        d["biome"][b] = d["biome"].get(b, 0) + 1
        bs = int(F["basin_id"][c])
        d["basin"][bs] = d["basin"].get(bs, 0) + 1
        d["cells"].append(c)
    # boundaries between segments: total shared length and the part lying on ridges
    bound: dict[tuple[int, int], list[float]] = {}
    for v0, v1, a, b in mesh.edges.tolist():
        if a < 0 or b < 0 or not (land[a] and land[b]) or seg[a] == seg[b]:
            continue
        key = (int(seg[a]), int(seg[b])) if seg[a] < seg[b] else (int(seg[b]), int(seg[a]))
        ln = float(np.hypot(*(mesh.vertices[v0] - mesh.vertices[v1])))
        e = bound.setdefault(key, [0.0, 0.0])
        e[0] += ln
        if abs(elev[a] - elev[b]) >= ridge_step:
            e[1] += ln
    adj: dict[int, dict[int, list[float]]] = {s: {} for s in segs}
    for (a, b), v in bound.items():
        adj[a][b] = list(v)
        adj[b][a] = list(v)

    def dom(d, key):
        return max(d[key].items(), key=lambda kv: (kv[1], str(kv[0])))[0]

    def dissim(a, b):
        A, B = segs[a], segs[b]
        sh = adj[a][b]
        ridge_share = sh[1] / max(sh[0], 1e-9)
        d = (W["basin"] * (dom(A, "basin") != dom(B, "basin"))
             + W["temp"] * abs(A["t"] / A["n"] - B["t"] / B["n"]) / rng_t
             + W["precip"] * abs(A["p"] / A["n"] - B["p"] / B["n"]) / rng_p
             + W["elevation"] * abs(A["e"] / A["n"] - B["e"] / B["n"]) / rng_e
             + W["biome"] * (dom(A, "biome") != dom(B, "biome"))
             + W["ridge"] * ridge_share)
        w = np.sqrt(A["n"] * B["n"] / (A["n"] + B["n"]))      # Ward-like: small pieces merge first
        return (d + 0.02) * w

    land_total = int(land.sum())
    target = max(1, int(round(land_total / float(R["cells_per_region"]))))
    min_c, max_c = int(R["min_cells"]), int(R["max_cells"])
    ver = {s: 0 for s in segs}
    heap: list = []
    for a in adj:
        for b in adj[a]:
            if a < b:
                heapq.heappush(heap, (dissim(a, b), a, b, ver[a], ver[b]))
    nxt_id = max(segs) + 1
    alive = set(segs)

    def merge(a, b):
        nonlocal nxt_id
        A, B = segs[a], segs[b]
        m = {"n": A["n"] + B["n"], "t": A["t"] + B["t"], "p": A["p"] + B["p"], "e": A["e"] + B["e"],
             "biome": dict(A["biome"]), "basin": dict(A["basin"]), "cells": A["cells"] + B["cells"]}
        for k in ("biome", "basin"):
            for key, v in B[k].items():
                m[k][key] = m[k].get(key, 0) + v
        new = nxt_id
        nxt_id += 1
        segs[new] = m
        ver[new] = 0
        nb: dict[int, list[float]] = {}
        for old in (a, b):
            for other, v in adj[old].items():
                if other in (a, b):
                    continue
                e = nb.setdefault(other, [0.0, 0.0])
                e[0] += v[0]
                e[1] += v[1]
        adj[new] = nb
        for other, v in nb.items():
            adj[other].pop(a, None)
            adj[other].pop(b, None)
            adj[other][new] = list(v)
        for old in (a, b):
            alive.discard(old)
            del adj[old]
            ver[old] = -1
        alive.add(new)
        for other in nb:
            heapq.heappush(heap, (dissim(new, other), min(new, other), max(new, other), ver[min(new, other)], ver[max(new, other)]))
        return new

    def small(s):
        return segs[s]["n"] < min_c

    # phase 1: absorb pieces below the minimum size (most similar neighbor first)
    while True:
        tiny = [s for s in alive if small(s) and adj[s]]
        if not tiny:
            break
        s = min(tiny, key=lambda x: (segs[x]["n"], x))
        best = min(adj[s], key=lambda o: (dissim(s, o), o))
        merge(s, best)
    # phase 2: agglomerate until the target count is reached (never beyond max_cells)
    while len(alive) > target and heap:
        cost, a, b, va, vb = heapq.heappop(heap)
        if ver.get(a, -1) != va or ver.get(b, -1) != vb or a not in alive or b not in alive:
            continue
        if segs[a]["n"] + segs[b]["n"] > max_c:
            continue
        merge(a, b)

    order = sorted(alive, key=lambda s: min(segs[s]["cells"]))
    region_f = -np.ones(n, dtype=np.int32)
    for idx, s in enumerate(order):
        region_f[segs[s]["cells"]] = idx

    # ---- describe each region
    nbr = mesh.neighbor_lists()
    lab_comp, comp_sizes = _components(adjacency_matrix(mesh), land)
    coastal = np.array([land[c] and any(not land[j] for j in nbr[c]) for c in range(n)])
    river_edges = {e: f for f in world.features.values() for e in f.properties["edges"]}
    arch_enum = world.field_enums["climate_archetype"]
    arid = {arch_enum.index(a) for a in ("arid_hot", "arid_cold") if a in arch_enum}
    counts_by_comp: dict[int, int] = {}
    for idx in range(len(order)):
        cs = np.nonzero(region_f == idx)[0]
        counts_by_comp[int(lab_comp[cs[0]])] = counts_by_comp.get(int(lab_comp[cs[0]]), 0) + 1
    sub_counts: dict[str, int] = {}
    for idx, s in enumerate(order):
        cs = np.nonzero(region_f == idx)[0]
        m = len(cs)
        rc = F["relief_class"][cs]
        relief = {RELIEF_ORDER[i]: round(float((rc == i).mean()), 3) for i in range(len(RELIEF_ORDER))}
        biome_comp: dict[str, int] = {}
        for c in cs:
            b = biome_sub.get(int(F["biome"][c]))
            if b:
                biome_comp[b] = biome_comp.get(b, 0) + 1
        tot = max(sum(biome_comp.values()), 1)
        comp = {k: round(v / tot, 3) for k, v in sorted(biome_comp.items(), key=lambda kv: (-kv[1], kv[0]))}
        dom_biome = next(iter(comp), None)
        rivers: dict[str, int] = {}
        cset = set(cs.tolist())
        for e, f in river_edges.items():
            if any(c in cset for c in mesh.edges[e, 2:4] if c >= 0):
                rivers[f.id] = rivers.get(f.id, 0) + 1
        main_river = max(rivers.items(), key=lambda kv: (kv[1], kv[0]))[0] if rivers else None
        coast_share = float(coastal[cs].mean())
        wet = float(F["wetness"][cs].mean())
        arid_share = float(np.isin(F["climate_archetype"][cs], list(arid)).mean()) if arid else 0.0
        high = relief["mountain"] + relief["high_mountain"]
        hl = relief["highland"] + high
        comp_id = int(lab_comp[cs[0]])
        if counts_by_comp[comp_id] == 1 and comp_sizes[comp_id] <= int(R["island_max_cells"]):
            kind = "island"
        elif high >= 0.4:
            kind = "mountains"
        elif wet >= float(R["wetland_wetness"]) or (dom_biome in ("swamp", "peatland", "mangrove") and comp[dom_biome] >= 0.5):
            kind = "wetlands"
        elif arid_share >= 0.5:
            kind = "desert"
        elif hl >= 0.4:
            kind = "highlands"
        elif coast_share >= float(R["coastal_share"]):
            kind = "coast"
        elif main_river and world.features[main_river].properties["max_order"] >= int(R["basin_min_order"]) and relief["lowland"] >= 0.4:
            kind = "river_basin"
        elif relief["hills"] + hl >= 0.4:
            kind = "hills"
        else:
            kind = "lowlands"
        t_mean, p_mean = float(F["temp_mean_c"][cs].mean()), float(F["precip_mm"][cs].mean())
        desc = [("high" if F["elevation_m"][cs].mean() > 800 else "low-lying" if F["elevation_m"][cs].mean() < 200 else "upland"),
                ("frozen" if t_mean < -5 else "cold" if t_mean < 4 else "cool" if t_mean < 12 else "warm" if t_mean < 22 else "hot"),
                ("arid" if p_mean < 300 else "dry" if p_mean < 700 else "humid" if p_mean < 1600 else "very wet")]
        cen = mesh.centroids[cs].mean(axis=0)
        rid = f"region_{idx:02d}"
        sub_counts[kind] = sub_counts.get(kind, 0) + 1
        world.regions[rid] = Region(
            id=rid, type="region", subtype=kind, parent_id=None,
            properties={"character": kind, "descriptors": desc, "dominant_biome": dom_biome, "biome_composition": comp,
                        "relief": relief, "elevation_m_mean": int(F["elevation_m"][cs].mean()),
                        "temp_mean_c": round(t_mean, 1), "precip_mm": int(p_mean), "wetness": round(wet, 3),
                        "coastal_share": round(coast_share, 3), "main_river": main_river,
                        "basins": sorted({int(b) for b in F["basin_id"][cs]})[:8]},
            metadata={"stage": "region", "index": idx, "cells": int(m),
                      "seed_cell": int(cs[np.argmin(np.hypot(*(mesh.centroids[cs] - cen).T))])})
    world.fields["region"] = coerce("region", region_f)
    sizes = np.bincount(region_f[region_f >= 0])
    return {"regions": len(order), "target": target, "min_size": int(sizes.min()), "max_size": int(sizes.max()),
            "kinds": dict(sorted(sub_counts.items())), "initial_patches": nseg}
