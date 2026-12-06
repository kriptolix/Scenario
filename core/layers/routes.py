"""Layer 10: routes (trade roads, roads, sea routes) between settlements.

Land links follow least-cost paths over the mesh (relief, slope, biome difficulty, wet ground, river crossings).
The network is grown greedily: a candidate link is added only when the existing network is much longer than a direct
road would be, so the result is sparse and realistic. Later tiers reuse earlier roads (reuse discount), so roads merge.
Sea routes connect harbors and are what links separate islands.
"""
from __future__ import annotations

import heapq

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from core.config import RELIEF_ORDER
from core.noise import fractal_noise
from models.region import Entity

NAME = "routes"
KIND_ORDER = ("trade_road", "road", "sea_route")


class _Net:
    """Small weighted graph over settlement ids for the detour test."""

    def __init__(self):
        self.adj: dict[str, dict[str, float]] = {}

    def add(self, a, b, cost):
        self.adj.setdefault(a, {})[b] = min(cost, self.adj.get(a, {}).get(b, float("inf")))
        self.adj.setdefault(b, {})[a] = self.adj[a][b]

    def dist(self, a, b, cutoff):
        if a == b:
            return 0.0
        best, heap = {a: 0.0}, [(0.0, a)]
        while heap:
            d, x = heapq.heappop(heap)
            if d > best.get(x, float("inf")) or d > cutoff:
                continue
            if x == b:
                return d
            for y, w in self.adj.get(x, {}).items():
                nd = d + w
                if nd < best.get(y, float("inf")) and nd <= cutoff:
                    best[y] = nd
                    heapq.heappush(heap, (nd, y))
        return float("inf")

    def components(self, nodes):
        parent = {n: n for n in nodes}

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        for a, nb in self.adj.items():
            for b in nb:
                if a in parent and b in parent:
                    parent[find(a)] = find(b)
        return find


def _walk(pred_row, src, dst):
    path, cur = [dst], dst
    guard = len(pred_row) + 2
    while cur != src and guard:
        cur = int(pred_row[cur])
        if cur < 0:
            return None
        path.append(cur)
        guard -= 1
    return path[::-1]


def run(world, rng, ctx) -> dict:
    mesh, S, F = world.mesh, world.settings, world.fields
    cfg = S.rules["routes"]
    n = mesh.n_cells
    C, km = mesh.centroids, mesh.km_per_unit
    km_cell = mesh.spacing * km
    land = F["land"]
    lake = F["lake"] >= 0
    passable = land & ~lake
    sets = sorted(world.points.values(), key=lambda p: p.id)
    report = {"counts": {k: 0 for k in KIND_ORDER}, "total_km": {k: 0.0 for k in KIND_ORDER}}
    if not sets:
        return report
    cell_of = {p.id: int(p.properties["cell"]) for p in sets}
    cat_of = {p.id: p.subtype for p in sets}

    # ---------------------------------------------------------------- terrain cost of one land cell
    biome_diff = {}
    for r in world.regions_of("biome"):
        biome_diff[r.metadata["index"]] = cfg["biome_difficulty"].get((r.properties.get("properties") or {}).get("travel_difficulty", "medium"), 1.25)
    f = np.array([cfg["friction"][k] for k in RELIEF_ORDER])[F["relief_class"]] * (1 + cfg["slope_penalty"] * F["slope"])
    f = f * np.array([biome_diff.get(int(b), 1.25) for b in F["biome"]])
    f = f * np.where(F["wetness"] > cfg["wet_ground"]["wetness"], cfg["wet_ground"]["factor"], 1.0)
    f = f * (1 + float(cfg["jitter"]) * fractal_noise(C, rng, wavelength=6 * mesh.spacing, octaves=2))
    f = np.where(passable, f, np.inf)

    rows = np.repeat(np.arange(n), np.diff(mesh.nbr_ptr))
    cols = mesh.nbr_idx
    m = (rows < cols) & passable[rows] & passable[cols]
    ea, eb = rows[m], cols[m]
    edist = np.hypot(*(C[ea] - C[eb]).T) * km
    river_edge: dict[int, tuple[str, int]] = {}
    for rv in world.features.values():
        for e, o in zip(rv.properties["edges"], rv.properties["order"]):
            river_edge[int(e)] = (rv.id, int(o))
    ccfg = cfg["river_crossing_cells"]
    cross_info: dict[tuple[int, int], tuple[str, int, int]] = {}      # (a, b) -> (river, order, edge id)
    ecross = np.zeros(len(ea))
    for i, (x, y) in enumerate(zip(ea.tolist(), eb.tolist())):
        best = None
        for e in mesh.pair_edges.get((x, y), []):
            if e in river_edge and (best is None or river_edge[e][1] > best[1]):
                best = (river_edge[e][0], river_edge[e][1], e)
        if best:
            cross_info[(x, y)] = best
            o = best[1]
            ecross[i] = (ccfg["order_1"] if o <= 1 else ccfg["order_2"] if o == 2 else ccfg["order_3_plus"]) * km_cell

    def land_graph(disc):
        w = edist * 0.5 * (f[ea] * disc[ea] + f[eb] * disc[eb]) + ecross * np.minimum(disc[ea], disc[eb])
        return csr_matrix((np.concatenate([w, w]), (np.concatenate([ea, eb]), np.concatenate([eb, ea]))), shape=(n, n))

    # sea graph: water cells, a little dearer near the coast
    sea = ~land
    near_land = np.zeros(n, dtype=bool)
    nbl = mesh.neighbor_lists()
    for c in np.nonzero(sea)[0].tolist():
        near_land[c] = any(land[j] for j in nbl[c])
    sm = (rows < cols) & sea[rows] & sea[cols]
    sa, sb = rows[sm], cols[sm]
    sdist = np.hypot(*(C[sa] - C[sb]).T) * km
    sw = sdist * np.where(near_land[sa] | near_land[sb], cfg["sea"]["near_land_factor"], 1.0)
    sea_csr = csr_matrix((np.concatenate([sw, sw]), (np.concatenate([sa, sb]), np.concatenate([sb, sa]))), shape=(n, n))

    # ---------------------------------------------------------------- route bookkeeping
    made: list[dict] = []
    nets = {"land": _Net(), "sea": _Net()}
    linked: set[tuple[str, str, str]] = set()
    disc = np.ones(n)
    biome_sub = {r.metadata["index"]: r.subtype for r in world.regions_of("biome")}
    terr_ids = {r.metadata["index"]: r.id for r in world.territories()}
    ford_max = int(cfg["ford_max_order"])
    pcfg = cfg["pass"]
    min_relief = RELIEF_ORDER.index(pcfg["min_relief"])

    def describe(kind, a, b, cells, eff):
        cells = [int(c) for c in cells]
        length = sum(float(np.hypot(*(C[x] - C[y]))) for x, y in zip(cells, cells[1:])) * km
        crossings, passes = [], []
        if kind != "sea_route":
            for x, y in zip(cells, cells[1:]):
                ci = cross_info.get((x, y) if x < y else (y, x))
                if ci:
                    v0, v1 = mesh.edges[ci[2], :2]
                    mid = (mesh.vertices[v0] + mesh.vertices[v1]) / 2
                    crossings.append({"river": ci[0], "order": ci[1], "kind": "ford" if ci[1] <= ford_max else "bridge",
                                      "position": [round(float(mid[0]), 2), round(float(mid[1]), 2)]})
            z = F["elevation_m"][cells].astype(float)
            w = int(pcfg["window"])
            for i in range(1, len(cells) - 1):
                if F["relief_class"][cells[i]] < min_relief:
                    continue
                lo, hi = max(0, i - w), min(len(cells), i + w + 1)
                if z[i] >= z[lo:hi].max() and z[i] - z[max(0, i - 6):i + 7].min() >= pcfg["min_rise_m"]:
                    passes.append({"cell": cells[i], "elevation_m": int(z[i]),
                                   "position": [round(float(C[cells[i]][0]), 2), round(float(C[cells[i]][1]), 2)]})
            passes = sorted(passes, key=lambda p: -p["elevation_m"])[:int(pcfg["max_per_route"])]
        terr = [int(F["territory"][c]) for c in cells if F["territory"][c] >= 0]
        seq = [t for i, t in enumerate(terr) if i == 0 or t != terr[i - 1]]
        rc = F["relief_class"][cells]
        biomes = sorted({biome_sub[int(F["biome"][c])] for c in cells if F["biome"][c] >= 0 and int(F["biome"][c]) in biome_sub})
        return {"kind": kind, "from": a, "to": b, "cells": cells, "length_km": round(length, 1), "effective_km": round(float(eff), 1),
                "travel_days": round(float(eff) / cfg["speed_km_per_day"][kind], 1), "crossings": crossings, "passes": passes,
                "territories": [terr_ids.get(t) for t in seq], "border_crossings": max(len(seq) - 1, 0),
                "relief_share": {RELIEF_ORDER[i]: round(float((rc == i).mean()), 3) for i in range(len(RELIEF_ORDER)) if (rc == i).any()},
                "biomes": biomes}

    def add_route(kind, a, b, cells, eff, locked_id=None):
        key = (kind, *sorted((a, b)))
        if key in linked:
            return
        linked.add(key)
        made.append({"props": describe(kind, a, b, cells, eff), "locked_id": locked_id})
        nets["sea" if kind == "sea_route" else "land"].add(a, b, eff)

    def grow(kind, node_ids, cost, path_of, graph_name):
        """Greedy spanner: nearest candidates first; keep a link only if the network is clearly longer without it."""
        net = nets[graph_name]
        ratio, k = float(cfg["detour_ratio"][kind]), int(cfg["neighbors"][kind])
        mm = len(node_ids)
        cand = set()
        for i in range(mm):
            order = [j for j in np.argsort(cost[i], kind="stable") if j != i and np.isfinite(cost[i][j])][:k]
            for j in order:
                cand.add((min(i, j), max(i, j)))
        added = 0
        for i, j in sorted(cand, key=lambda t: (cost[t[0]][t[1]], t)):
            a, b = node_ids[i], node_ids[j]
            if (kind, *sorted((a, b))) in linked:
                continue
            c = float(cost[i][j])
            if kind == "sea_route" and nets["land"].dist(a, b, c * float(cfg["sea"]["land_alternative_ratio"])) <= c * float(cfg["sea"]["land_alternative_ratio"]):
                continue                                         # a road is as good: no need for a ship
            if net.dist(a, b, ratio * c) <= ratio * c:
                continue
            path = path_of(i, j)
            if path:
                add_route(kind, a, b, path, c)
                added += 1
        # connectivity: join separate pieces by the cheapest reachable pair
        find = net.components(node_ids)
        pairs = sorted(((float(cost[i][j]), i, j) for i in range(mm) for j in range(i + 1, mm) if np.isfinite(cost[i][j])))
        for c, i, j in pairs:
            a, b = node_ids[i], node_ids[j]
            if find(a) != find(b):
                path = path_of(i, j)
                if path:
                    add_route(kind, a, b, path, c)
                    find = net.components(node_ids)
                    added += 1
        return added

    # ---------------------------------------------------------------- locked routes survive
    lock_report = []
    for lid in ctx.get("locks", []):
        snap = ctx.get("snapshot", {}).get(lid)
        if not snap or snap["entity"].get("type") != "route":
            continue
        pr = snap["entity"]["properties"]
        ok = pr["from"] in cell_of and pr["to"] in cell_of and cell_of[pr["from"]] == pr["cells"][0] and cell_of[pr["to"]] == pr["cells"][-1]
        ok = ok and (all(sea[c] or c in (pr["cells"][0], pr["cells"][-1]) for c in pr["cells"]) if pr["kind"] == "sea_route"
                     else all(passable[c] for c in pr["cells"]))
        if ok:
            add_route(pr["kind"], pr["from"], pr["to"], pr["cells"], pr["effective_km"], lid)
            if pr["kind"] != "sea_route":
                disc[pr["cells"]] = cfg["reuse_discount"]
            lock_report.append({"id": lid, "status": "honored", "reason": None})
        else:
            lock_report.append({"id": lid, "status": "unmet", "reason": "an endpoint moved or the path is no longer valid"})

    # ---------------------------------------------------------------- land tiers
    for kind in ("trade_road", "road"):
        wanted = set(cfg["tiers"][kind])
        ids = [p.id for p in sets if p.subtype in wanted]
        if len(ids) < 2:
            continue
        cells = [cell_of[i] for i in ids]
        D, Pr = dijkstra(land_graph(disc), directed=False, indices=cells, return_predecessors=True)
        cost = np.array([[D[i, cells[j]] for j in range(len(ids))] for i in range(len(ids))])
        grow(kind, ids, cost, lambda i, j: _walk(Pr[i], cells[i], cells[j]), "land")
        for item in made:
            if item["props"]["kind"] == kind:
                disc[item["props"]["cells"]] = cfg["reuse_discount"]

    # ---------------------------------------------------------------- sea routes between harbors
    harbors = [p.id for p in sets if p.properties["harbor"]]
    if len(harbors) >= 2:
        limit = float(cfg["sea"]["max_leg_cells"]) * km_cell * float(cfg["sea"]["near_land_factor"])
        entry = {h: [j for j in nbl[cell_of[h]] if sea[j]] for h in harbors}
        harbors = [h for h in harbors if entry[h]]
        rows_d, rows_p = [], []
        for h in harbors:
            d, pr_, src = dijkstra(sea_csr, directed=False, indices=entry[h], return_predecessors=True, min_only=True, limit=limit)
            rows_d.append(d)
            rows_p.append((pr_, src))
        mm = len(harbors)
        cost = np.full((mm, mm), np.inf)
        best_cell = {}
        for i in range(mm):
            for j in range(mm):
                if i != j:
                    ds = [(rows_d[i][c], c) for c in entry[harbors[j]]]
                    dmin, cmin = min(ds)
                    if np.isfinite(dmin):
                        cost[i][j] = dmin + km_cell
                        best_cell[(i, j)] = cmin

        def sea_path(i, j):
            pr_, src = rows_p[i]
            tail = best_cell[(i, j)]
            path, cur, guard = [tail], tail, n
            while pr_[cur] >= 0 and guard:
                cur = int(pr_[cur])
                path.append(cur)
                guard -= 1
            return [cell_of[harbors[i]]] + path[::-1] + [cell_of[harbors[j]]]
        grow("sea_route", harbors, cost, sea_path, "sea")

    # ---------------------------------------------------------------- entities with stable ids
    order = sorted(range(len(made)), key=lambda i: (KIND_ORDER.index(made[i]["props"]["kind"]), made[i]["props"]["from"], made[i]["props"]["to"]))
    used = {m["locked_id"] for m in made if m["locked_id"]}
    k = 0
    for i in order:
        lid = made[i]["locked_id"]
        if not lid:
            while f"route_{k:03d}" in used:
                k += 1
            lid = f"route_{k:03d}"
            used.add(lid)
        pr = made[i]["props"]
        world.routes[lid] = Entity(id=lid, type="route", subtype=pr["kind"], properties=pr,
                                   metadata={"stage": "routes", "locked": bool(made[i]["locked_id"])})
        report["counts"][pr["kind"]] += 1
        report["total_km"][pr["kind"]] += pr["length_km"]
    ctx["lock_report"].extend(lock_report)

    # ---------------------------------------------------------------- network quality
    allnodes = [p.id for p in sets]
    comb = _Net()
    for rt in world.routes.values():
        comb.add(rt.properties["from"], rt.properties["to"], 1.0)
    find = comb.components(allnodes)
    groups: dict[str, list[str]] = {}
    for sid in allnodes:
        groups.setdefault(find(sid), []).append(sid)
    main = max(groups.values(), key=len)
    unreachable = sorted(s for g in groups.values() if g is not main for s in g)
    deg = [len(comb.adj.get(s, {})) for s in allnodes]
    cr = [c for rt in world.routes.values() for c in rt.properties["crossings"]]
    report["total_km"] = {k_: round(v, 1) for k_, v in report["total_km"].items()}
    report.update({"settlements": len(allnodes), "network_components": len(groups), "unreachable": unreachable,
                   "mean_degree": round(float(np.mean(deg)), 2), "fords": sum(c["kind"] == "ford" for c in cr),
                   "bridges": sum(c["kind"] == "bridge" for c in cr),
                   "passes": sum(len(rt.properties["passes"]) for rt in world.routes.values()),
                   "border_crossings": sum(rt.properties["border_crossings"] for rt in world.routes.values())})
    return report
