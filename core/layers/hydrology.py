"""Layer 4: hydrology (spec 10.5): depression filling, vertex flow, rivers, lakes, basins, wetness."""
from __future__ import annotations

import heapq
from collections import deque

import numpy as np

from core.layers.landmass import _components, adjacency_matrix
from models.field import coerce
from models.region import Feature, Region

NAME = "hydrology"

# Introspection aid for tests and tools: world id -> (receiver per vertex, filled vertex elevation, accumulation).
# Vertex-level flow is derived data and is deliberately not persisted.
LAST_FLOW: dict[str, tuple] = {}


def fill_cells(mesh, elev, land, eps):
    """Priority-flood (epsilon variant) over cells. Sea cells are the outlets."""
    n = mesh.n_cells
    ptr, idx = mesh.nbr_ptr.tolist(), mesh.nbr_idx.tolist()
    filled = elev.astype(float).copy()
    seen = ~land
    heap = []
    for c in np.nonzero(land)[0].tolist():
        if any(not land[j] for j in idx[ptr[c]:ptr[c + 1]]):
            seen[c] = True
            heapq.heappush(heap, (filled[c], c))
    while heap:
        z, c = heapq.heappop(heap)
        for j in idx[ptr[c]:ptr[c + 1]]:
            if not seen[j]:
                seen[j] = True
                filled[j] = max(filled[j], z + eps)
                heapq.heappush(heap, (filled[j], j))
    return filled


def run(world, rng, ctx) -> dict:
    mesh, S = world.mesh, world.settings
    R = S.rules["hydrology"]
    n, V = mesh.n_cells, mesh.n_vertices
    land = world.f("land")
    elev = world.f("elevation_m").astype(float)
    precip = world.f("precip_mm")
    slope = world.f("slope")
    adj = adjacency_matrix(mesh)
    eps = float(R["fill_epsilon_m"])

    # ---------------------------------------------------------------- 1. depressions
    filled = fill_cells(mesh, elev, land, eps)
    depth = np.where(land, filled - elev, 0.0)
    depressed = depth > 0.5
    lab, sizes = _components(adj, depressed)
    lake_field = -np.ones(n, dtype=np.int32)
    endo = np.zeros(n, dtype=bool)
    small_dep = np.zeros(n, dtype=bool)
    lake_defs = []              # (cells, endorheic)
    min_depth = float(R["lake_min_depth_m"])
    # inflow estimate for the saline-lake rule is filled in after accumulation; keep components for now
    comps = []
    for c in range(len(sizes)):
        cells = np.nonzero(lab == c)[0]
        comps.append(cells)

    # ---------------------------------------------------------------- 2. vertex flow
    cell_fill = np.where(land, filled, elev)
    vert_cells = mesh.vertex_cells
    vz = np.array([cell_fill[vc].mean() if vc else 0.0 for vc in vert_cells])
    v_land = np.array([bool(vc) and bool(land[vc].any()) for vc in vert_cells])
    v_sea_adj = np.array([bool(vc) and bool((~land[vc]).any()) for vc in vert_cells])
    outlet = v_land & v_sea_adj
    vn = mesh.vertex_nbrs
    recv = -np.ones(V, dtype=np.int64)
    seen = ~v_land
    heap = []
    for v in np.nonzero(outlet)[0].tolist():
        seen[v] = True
        heapq.heappush(heap, (vz[v], v))
    vz_f = vz.copy()
    pop_order = []
    while heap:
        z, v = heapq.heappop(heap)
        pop_order.append(v)
        for u in vn[v]:
            if not seen[u]:
                seen[u] = True
                vz_f[u] = max(vz[u], z + eps)
                recv[u] = v
                heapq.heappush(heap, (vz_f[u], u))

    # weights: each cell's precipitation (area-scaled) is shared among its vertices
    wv = np.zeros(V)
    area_rel = mesh.areas / mesh.mean_cell_area
    for c in np.nonzero(land)[0].tolist():
        ring = mesh.cells[c]
        share = precip[c] * area_rel[c] / len(ring)
        for v in ring.tolist():
            wv[v] += share

    # closed vertices: touch an endorheic depression (decided below) -> computed after a first pass
    def accumulate(sink_mask):
        acc = wv.copy()
        for v in reversed(pop_order):
            u = recv[v]
            if u >= 0 and not sink_mask[v]:
                acc[u] += acc[v]
        return acc

    acc0 = accumulate(np.zeros(V, dtype=bool))
    land_acc = acc0[v_land]
    thr0 = float(np.quantile(land_acc, float(R["river_threshold_percentile"]))) if len(land_acc) else 0.0

    # classify depressions: lake, endorheic salt flat / saline lake, or just wet ground
    cell_acc0 = np.zeros(n)
    for c in range(n):
        ring = mesh.cells[c]
        cell_acc0[c] = acc0[ring].max()
    lake_id = 0
    cand = []                     # (significance, core cells, endorheic)
    max_cells = int(R["lake_max_cells"])
    for all_cells in comps:
        dmax = float(depth[all_cells].max())
        mean_p = float(precip[all_cells].mean())
        if dmax < min_depth:
            small_dep[all_cells] = True
            continue
        # only the deep core of a broad depression holds water; the shallow rim stays wet ground.
        # A depression that is wide *and* shallow is a river reach, so the core shrinks until it fits `lake_max_cells`.
        ratio = float(R["lake_core_depth_ratio"])
        core = all_cells[depth[all_cells] >= ratio * dmax]
        while len(core) > max_cells and ratio < 0.98:
            ratio = min(ratio + 0.04, 0.98)
            core = all_cells[depth[all_cells] >= ratio * dmax]
        if not len(core):
            core = all_cells[[int(np.argmax(depth[all_cells]))]]
        if len(core) > max_cells:                      # flat bottoms cannot be shrunk by depth: grow outward from the deepest cell
            cs = set(core.tolist())
            start = int(core[np.argmax(depth[core])])
            seen, queue = [start], [start]
            seen_set = {start}
            while queue and len(seen) < max_cells:
                x = queue.pop(0)
                for j in mesh.neighbors(x).tolist():
                    if j in cs and j not in seen_set and len(seen) < max_cells:
                        seen_set.add(j)
                        seen.append(j)
                        queue.append(j)
            core = np.array(sorted(seen), dtype=np.int64)
        small_dep[np.setdiff1d(all_cells, core)] = True
        arid = mean_p < float(R["endorheic_precip_mm"])
        inflow = float(cell_acc0[core].max())
        if arid:
            if len(core) >= int(R["lake_min_cells"]) and inflow >= thr0:
                cand.append((dmax * np.sqrt(len(core)), core, True))     # saline terminal lake
            else:
                endo[core] = True                                         # dry salt flat
        elif len(core) >= int(R["lake_min_cells"]):
            cand.append((dmax * np.sqrt(len(core)), core, False))
        else:
            small_dep[core] = True
    # only the most significant depressions keep a lake: a map full of lakes reads as noise
    cand.sort(key=lambda t: (-t[0], int(t[1][0])))
    keep = int(round(float(R["lake_per_1000_land_cells"]) * land.sum() / 1000.0)) if cand else 0
    keep = max(keep, 1 if cand else 0)
    for sig, core, e in cand[:keep]:
        lake_defs.append((core, e))
    for sig, core, e in cand[keep:]:
        small_dep[core] = True
    for k, (cells, e) in enumerate(lake_defs):
        lake_field[cells] = k
        if e:
            endo[cells] = True
    lake_cell = lake_field >= 0

    # vertices that terminate flow into closed basins
    sink = np.zeros(V, dtype=bool)
    for c in np.nonzero(endo)[0].tolist():
        for v in mesh.cells[c].tolist():
            sink[v] = True
    acc = accumulate(sink)

    LAST_FLOW[world.id] = (recv, vz_f, acc)

    # ---------------------------------------------------------------- 3. rivers
    thr = float(np.quantile(acc[v_land], float(R["river_threshold_percentile"]))) if v_land.any() else 0.0
    edges = mesh.edges
    in_river = (acc >= thr) & v_land & ~outlet_only_mask(outlet, recv)
    lake_edge_cache: dict[int, bool] = {}

    def edge_id(a, b):
        return mesh.edge_lookup[(a, b) if a < b else (b, a)]

    def is_lake_edge(e):
        a, b = int(edges[e, 2]), int(edges[e, 3])
        return bool(lake_cell[a]) or (b >= 0 and bool(lake_cell[b]))

    def construct(in_river):
        children: dict[int, list[int]] = {}
        nxt = {}                                                       # vertex -> downstream vertex along a kept river edge
        terminal_kind: dict[int, str] = {}
        for v in np.nonzero(in_river)[0].tolist():
            u = int(recv[v])
            if sink[v]:
                terminal_kind[v] = "endorheic"
            elif u < 0:
                terminal_kind[v] = "sea"
            else:
                e = edge_id(v, u)
                if is_lake_edge(e):
                    terminal_kind[v] = "lake"
                elif in_river[u]:
                    nxt[v] = u
                    children.setdefault(u, []).append(v)
                else:
                    terminal_kind[v] = "sea" if outlet[u] else "lake"      # reached the shore of a sea/lake vertex outside R
                    nxt[v] = u                                             # keep the final edge so the river reaches the water
        order = {}
        for v in reversed(pop_order):                                  # upstream first
            if v not in nxt and v not in terminal_kind:
                continue
            ch = children.get(v, [])
            if not ch:
                order[v] = 1
            else:
                m = max(order[c] for c in ch)
                order[v] = m + 1 if sum(1 for c in ch if order[c] == m) >= 2 else m

        rivers: list[dict] = []
        roots = [v for v in terminal_kind]
        stack = [(t, None) for t in sorted(roots, key=lambda x: -acc[x])]
        seen_river_v = set()

        def upstream_path(v_end):
            path = [v_end]
            cur = v_end
            while children.get(cur):
                main = max(children[cur], key=lambda c: (acc[c], -c))
                path.append(main)
                cur = main
            path.reverse()                                             # source -> end
            return path

        while stack:
            v_end, join = stack.pop(0)
            path = upstream_path(v_end)
            for x in path:
                for ch in children.get(x, []):
                    if ch not in path[:path.index(x) + 1] and ch != (path[path.index(x) - 1] if path.index(x) > 0 else None):
                        stack.append((ch, x))
            verts = path + ([nxt[v_end]] if join is not None or (v_end in nxt and v_end not in terminal_kind) else [])
            if v_end in nxt and v_end in terminal_kind:
                verts = path + [nxt[v_end]]
            if len(verts) < 2:
                continue
            e_ids = [edge_id(verts[i], verts[i + 1]) for i in range(len(verts) - 1)]
            mouth = terminal_kind.get(v_end, "river") if join is None else "river"
            if join is not None:
                mouth = "river"
            rivers.append({"verts": verts, "edges": e_ids, "orders": [int(order[v]) for v in verts[:-1]],
                           "mouth": mouth, "join_vertex": join if join is not None else None,
                           "terminal": verts[-1], "acc": float(acc[verts[-2]] if len(verts) > 1 else acc[verts[0]])})
        # id rivers by decreasing discharge
        rivers.sort(key=lambda r: (-r["acc"], r["verts"][0]))
        vertex_to_river = {}
        for k, r in enumerate(rivers):
            for v in r["verts"][:-1]:
                vertex_to_river.setdefault(v, k)
        return rivers, order, vertex_to_river, children, terminal_kind

    min_edges = int(R["min_river_edges"])
    in_river = in_river.copy()
    rivers, order, vertex_to_river, children, terminal_kind = construct(in_river)
    for _ in range(3):                       # drop fragments (2 km streams) that carry no tributary
        drop = []
        for r in rivers:
            if len(r["edges"]) >= min_edges:
                continue
            body = r["verts"][:-1] if r["mouth"] == "river" else r["verts"]
            main_up = {r["verts"][i - 1] for i in range(1, len(r["verts"]))}
            if any(len(children.get(x, [])) > 1 for x in body) or any(
                    c not in main_up for x in body for c in children.get(x, [])):
                continue
            drop.extend(body)
        if not drop:
            break
        for v in drop:
            in_river[v] = False
        rivers, order, vertex_to_river, children, terminal_kind = construct(in_river)
    mouth_vertices = []

    # ---------------------------------------------------------------- 4. basins (labeled by outlet)
    root_of = np.full(V, -1, dtype=np.int64)
    for v in pop_order:
        u = recv[v]
        root_of[v] = v if (u < 0 or sink[v]) else root_of[u]
    sig_roots = sorted({int(r) for r in root_of[v_land] if r >= 0 and acc[r] >= thr}, key=lambda r: -acc[r])
    root_label = {r: i for i, r in enumerate(sig_roots)}
    basin = -np.ones(n, dtype=np.int32)
    for c in np.nonzero(land)[0].tolist():
        ring = mesh.cells[c]
        best = int(ring[np.argmax(acc[ring])])
        basin[c] = root_label.get(int(root_of[best]), -1)
    nxt_label = len(sig_roots)
    # unlabeled land cells join the nearest labeled basin; fully unlabeled components get their own basin
    q = deque(np.nonzero(basin >= 0)[0].tolist())
    ptr_l, idx_l = mesh.nbr_ptr.tolist(), mesh.nbr_idx.tolist()
    while q:
        c = q.popleft()
        for j in idx_l[ptr_l[c]:ptr_l[c + 1]]:
            if land[j] and basin[j] < 0:
                basin[j] = basin[c]
                q.append(j)
    for c in np.nonzero(land & (basin < 0))[0].tolist():
        if basin[c] >= 0:
            continue
        comp = [c]
        basin[c] = nxt_label
        dq = deque([c])
        while dq:
            x = dq.popleft()
            for j in idx_l[ptr_l[x]:ptr_l[x + 1]]:
                if land[j] and basin[j] < 0:
                    basin[j] = nxt_label
                    dq.append(j)
        nxt_label += 1

    # river features
    km = mesh.km_per_unit
    for k, r in enumerate(rivers):
        rid = f"river_{k + 1:03d}"
        length = sum(mesh.edge_length(e) for e in r["edges"]) * km
        src_v = r["verts"][0]
        src_kind = "lake" if any(lake_cell[c] for c in vert_cells[src_v]) else "spring"
        cells0 = [c for c in vert_cells[src_v] if land[c]]
        b = int(basin[cells0[0]]) if cells0 else -1
        joins = None
        if r["mouth"] == "river" and r["terminal"] in vertex_to_river:
            joins = f"river_{vertex_to_river[r['terminal']] + 1:03d}"
        if r["mouth"] in ("sea", "lake", "endorheic"):
            mouth_vertices.append(r["verts"][-1])
        world.features[rid] = Feature(
            id=rid, type="river", subtype="river",
            properties={"edges": [int(e) for e in r["edges"]], "order": r["orders"], "max_order": int(max(r["orders"])),
                        "source": src_kind, "mouth": r["mouth"], "joins": joins, "length_km": round(length, 2),
                        "basin_id": b},
            metadata={"stage": "hydrology", "source_vertex": int(src_v), "mouth_vertex": int(r["verts"][-1])})

    # a river that enters a lake and the one that leaves it are the same river system
    def lake_of(v):
        return next((int(lake_field[c]) for c in vert_cells[v] if lake_field[c] >= 0), None)
    for f in world.features.values():
        f.properties.update(continues_as=None, continues_from=[], through_lake=None)
    inflow, outflow = {}, {}
    for rid, f in world.features.items():
        if f.properties["mouth"] == "lake" and lake_of(f.metadata["mouth_vertex"]) is not None:
            inflow.setdefault(lake_of(f.metadata["mouth_vertex"]), []).append(rid)
        if f.properties["source"] == "lake" and lake_of(f.metadata["source_vertex"]) is not None:
            outflow.setdefault(lake_of(f.metadata["source_vertex"]), []).append(rid)
    for L, outs in sorted(outflow.items()):
        main_out = max(sorted(outs), key=lambda r: world.features[r].properties["length_km"])
        ins = sorted(inflow.get(L, []))
        for rid in ins:
            world.features[rid].properties["continues_as"] = main_out
            world.features[rid].properties["through_lake"] = f"lake_{L:03d}"
        world.features[main_out].properties["continues_from"] = ins
        world.features[main_out].properties["through_lake"] = f"lake_{L:03d}"
    for rid, f in world.features.items():
        total, cur, seen = f.properties["length_km"], f, {rid}
        while cur.properties["continues_as"] and cur.properties["continues_as"] not in seen:
            seen.add(cur.properties["continues_as"])
            cur = world.features[cur.properties["continues_as"]]
            total += cur.properties["length_km"]
        f.properties["system_length_km"] = round(total, 2)

    # ---------------------------------------------------------------- 5. wetness
    cell_acc = np.zeros(n)
    for c in range(n):
        cell_acc[c] = acc[mesh.cells[c]].max()
    p99 = float(np.quantile(cell_acc[land], 0.99)) if land.any() else 1.0
    med = float(np.median(cell_acc[land])) if land.any() else 0.0
    flow_n = np.clip((np.log1p(cell_acc) - np.log1p(med)) / max(np.log1p(p99) - np.log1p(med), 1e-9), 0, 1)
    flat = np.clip(1 - slope / float(R["flatness_slope_ref"]), 0, 1)
    lo, hi = world.settings.rules["climate"]["precip_range_mm"]
    rain_n = np.clip((precip - lo) / (hi - lo), 0, 1)
    ww = R["wetness_weights"]
    wet = ww["flow"] * flow_n + ww["flatness"] * flat + ww["rain"] * rain_n
    wet = wet + float(R["depression_wetness_boost"]) * small_dep
    near = np.zeros(n, dtype=bool)
    for c in np.nonzero(lake_cell)[0].tolist():
        near[idx_l[ptr_l[c]:ptr_l[c + 1]]] = True
    for v in mouth_vertices:
        near[vert_cells[v]] = True
    wet = wet + float(R["near_water_wetness_boost"]) * near
    wet = np.where(lake_cell, 1.0, wet)
    wet = np.where(land, np.clip(wet, 0, 1), 0.0)

    # lake regions
    for k, (cells, e) in enumerate(lake_defs):
        lid = f"lake_{k:03d}"
        low = int(cells[np.argmin(elev[cells])])
        world.regions[lid] = Region(
            id=lid, type="lake", subtype="lake",
            properties={"endorheic": bool(e), "surface_elevation_m": float(filled[cells].max()),
                        "max_depth_m": float(depth[cells].max())},
            metadata={"stage": "hydrology", "index": k, "seed_cell": low, "cells": int(len(cells))})
    world.fields["flow_accum"] = coerce("flow_accum", cell_acc)
    world.fields["basin_id"] = coerce("basin_id", np.where(land, basin, -1))
    world.fields["wetness"] = coerce("wetness", wet)
    world.fields["endorheic"] = coerce("endorheic", endo)
    world.fields["lake"] = coerce("lake", lake_field)
    # keep vertex-level flow for derived queries (not authoritative): downstream receiver per vertex
    world.metadata.setdefault("hydrology", {})["river_threshold"] = thr
    return {"rivers": len(rivers), "lakes": len(lake_defs), "endorheic_cells": int(endo.sum()),
            "basins": int(basin.max() + 1) if land.any() else 0, "river_threshold": thr,
            "total_river_km": float(sum(f.properties["length_km"] for f in world.features.values())),
            "max_order": int(max([f.properties["max_order"] for f in world.features.values()] or [0])),
            "small_depression_cells": int(small_dep.sum())}


def outlet_only_mask(outlet, recv):
    """Outlet vertices (touching the sea) are valid river mouths: keep them in the river set."""
    return np.zeros(len(outlet), dtype=bool)
