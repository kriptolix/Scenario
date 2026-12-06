"""Derived geography (spec 8.7 and 12): computed on demand from fields and labels, cached in memory
and never persisted. The context export is the contract with narrative layers."""
from __future__ import annotations

import json
from typing import Any

import numpy as np
from shapely.geometry import Polygon
from shapely.ops import polylabel, unary_union

from core.config import RELIEF_ORDER, localized
from models.region import Entity

_CACHE: dict[tuple, Any] = {}


def _memo(world, key, fn):
    k = (world.id, world.version, key)
    if k not in _CACHE:
        if len(_CACHE) > 400:
            _CACHE.clear()
        _CACHE[k] = fn()
    return _CACHE[k]


# ---------------------------------------------------------------- region <-> cells
def label_field(world, region) -> tuple[np.ndarray, int]:
    idx = int(region.metadata["index"])
    if region.type == "biome":
        return world.f("biome"), idx
    if region.type == "lake":
        return world.f("lake"), idx
    if region.type in ("territory", "region"):
        return world.f(region.type), idx
    raise KeyError(region.type)


def region_cells(world, region) -> np.ndarray:
    fld, idx = label_field(world, region)
    return np.nonzero(fld == idx)[0]


def level_of(region) -> str:
    return region.type


def _level_field(world, level: str) -> np.ndarray:
    return {"biome": world.f("biome"), "lake": world.f("lake"), "territory": world.f("territory"),
            "region": world.f("region")}[level]


def _index_to_id(world, level: str) -> dict[int, str]:
    return {r.metadata["index"]: r.id for r in world.regions.values() if r.type == level}


# ---------------------------------------------------------------- borders
def border_table(world, level: str) -> dict:
    """Per label pair: shared boundary length (km) by border kind; per label: coastline length."""
    def build():
        mesh = world.mesh
        lab = _level_field(world, level)
        land, elev, bio = world.f("land"), world.f("elevation_m"), world.f("biome")
        river = {e for f in world.features.values() for e in f.properties["edges"]}
        step = float(world.settings.rules["derived"]["ridge_step_m"])
        km = mesh.km_per_unit
        pair: dict[tuple[int, int], dict[str, float]] = {}
        coast: dict[int, float] = {}
        outer: dict[int, float] = {}
        for e, (v0, v1, a, b) in enumerate(mesh.edges.tolist()):
            if a < 0 or b < 0:
                continue
            ln = float(np.hypot(*(mesh.vertices[v0] - mesh.vertices[v1]))) * km
            la, lb = int(lab[a]), int(lab[b])
            if land[a] != land[b]:
                c = a if land[a] else b
                if lab[c] >= 0:
                    coast[int(lab[c])] = coast.get(int(lab[c]), 0.0) + ln
                continue
            if la == lb or (la < 0 and lb < 0):
                continue
            if la < 0 or lb < 0:
                x = la if la >= 0 else lb
                outer[x] = outer.get(x, 0.0) + ln
                continue
            if e in river:
                kind = "river"
            elif abs(elev[a] - elev[b]) >= step:
                kind = "ridge"
            elif level != "biome" and bio[a] != bio[b]:
                kind = "biome_edge"
            else:
                kind = "arbitrary" if level != "biome" else "biome_edge"
            key = (la, lb) if la < lb else (lb, la)
            d = pair.setdefault(key, {})
            d[kind] = d.get(kind, 0.0) + ln
        return {"pair": pair, "coast": coast, "outer": outer}
    return _memo(world, ("border", level), build)


# ---------------------------------------------------------------- geometry
def union_polygon(world, cells: np.ndarray):
    mesh = world.mesh
    polys = [Polygon(mesh.vertices[mesh.cells[c]]) for c in cells.tolist()]
    return unary_union([p.buffer(0) for p in polys])


def _perimeter_km(world, geom) -> float:
    return float(geom.boundary.length) * world.mesh.km_per_unit


def _largest(geom):
    return max(geom.geoms, key=lambda g: g.area) if geom.geom_type == "MultiPolygon" else geom


def region_derived(world, region: Entity) -> dict:
    def build():
        mesh, F = world.mesh, world.fields
        cells = region_cells(world, region)
        level = level_of(region)
        km = mesh.km_per_unit
        land_total = int(F["land"].sum())
        out: dict[str, Any] = {}
        if not len(cells):
            return {"area_cells": 0}
        area_km2 = float(mesh.areas[cells].sum()) * km * km
        out["area_cells"] = int(len(cells))
        out["area_km2"] = round(area_km2, 1)
        out["share_of_land"] = round(len(cells) / max(land_total, 1), 4)
        cen = mesh.centroids[cells].mean(axis=0)
        out["centroid"] = [round(float(cen[0]), 2), round(float(cen[1]), 2)]
        geom = union_polygon(world, cells)
        try:
            ap = polylabel(_largest(geom), tolerance=mesh.spacing * 0.25)
            out["anchor_point"] = [round(ap.x, 2), round(ap.y, 2)]
        except Exception:
            out["anchor_point"] = out["centroid"]
        per = _perimeter_km(world, geom)
        out["perimeter_km"] = round(per, 1)
        out["compactness"] = round(float(4 * np.pi * area_km2 / max(per * per, 1e-9)), 3)
        pts = mesh.centroids[cells]
        if len(pts) > 2:
            ev = np.sort(np.linalg.eigvalsh(np.cov(pts.T)))
            out["elongation"] = round(float(np.sqrt(max(ev[1], 1e-9) / max(ev[0], 1e-9))), 3)
        else:
            out["elongation"] = 1.0
        W, H = mesh.bounds
        g = int(world.settings.rules["derived"]["position_grid"])
        lc = mesh.centroids[F["land"]]
        lo, hi = lc.min(axis=0), lc.max(axis=0)
        rel = (cen - lo) / np.maximum(hi - lo, 1e-9)
        names_y, names_x = ["north", "", "south"], ["west", "", "east"]
        iy, ix = min(int(rel[1] * g), g - 1), min(int(rel[0] * g), g - 1)
        out["position"] = ("-".join(x for x in (names_y[iy], names_x[ix]) if x)) or "center"
        # physical statistics
        land_c = cells[F["land"][cells]]
        if len(land_c):
            out["elevation_m"] = {"min": int(F["elevation_m"][land_c].min()), "mean": int(F["elevation_m"][land_c].mean()),
                                  "max": int(F["elevation_m"][land_c].max())}
            out["climate"] = {"temp_mean_c": round(float(F["temp_mean_c"][land_c].mean()), 1),
                              "precip_mm": int(F["precip_mm"][land_c].mean()),
                              "dry_months": round(float(F["dry_months"][land_c].mean()), 1)}
            out["distance_to_coast_km"] = {"min": round(float(F["coast_distance_km"][land_c].min()), 1),
                                           "mean": round(float(F["coast_distance_km"][land_c].mean()), 1)}
        bt = border_table(world, level)
        idx = int(region.metadata["index"])
        id_of = _index_to_id(world, level)
        neigh, kinds = [], {}
        for (la, lb), d in sorted(bt["pair"].items()):
            if idx in (la, lb):
                other = lb if la == idx else la
                tot = sum(d.values())
                neigh.append({"id": id_of.get(other, str(other)), "shared_km": round(tot, 1),
                              "kinds": {k: round(v, 1) for k, v in sorted(d.items())}})
                for k, v in d.items():
                    kinds[k] = kinds.get(k, 0.0) + v
        neigh.sort(key=lambda x: (-x["shared_km"], x["id"]))
        out["neighbors"] = neigh
        out["border_kinds_km"] = {k: round(v, 1) for k, v in sorted(kinds.items())}
        out["coastline_km"] = round(bt["coast"].get(idx, 0.0), 1)
        # enclaves: regions of this level whose only neighbor is this one
        enclaves = []
        for (la, lb) in bt["pair"]:
            for me, other in ((la, lb), (lb, la)):
                if other == idx:
                    others = {x for (p, q) in bt["pair"] for x in (p, q) if me in (p, q) and x != me}
                    if others == {idx} and bt["coast"].get(me, 0.0) == 0 and bt["outer"].get(me, 0.0) == 0:
                        enclaves.append(id_of.get(me, str(me)))
        out["enclaves"] = sorted(set(enclaves))
        # rivers
        cs = set(cells.tolist())
        rivers = []
        for f in world.features.values():
            n_in = sum(1 for e in f.properties["edges"] if any((c in cs) for c in mesh.edges[e, 2:4] if c >= 0))
            if n_in:
                rivers.append((f.id, n_in))
        out["rivers"] = {"count": len(rivers), "ids": [r for r, _ in sorted(rivers)],
                         "length_km": round(sum(
                             mesh.edge_length(e) * km for f in world.features.values() for e in f.properties["edges"]
                             if any((c in cs) for c in mesh.edges[e, 2:4] if c >= 0)), 1)}
        out["lakes"] = sorted({f"lake_{int(l):03d}" for l in F["lake"][cells] if l >= 0})
        if region.type in ("territory", "region"):
            comp: dict[str, int] = {}
            tbl = _index_to_id(world, "biome")
            for b in F["biome"][land_c]:
                if b >= 0:
                    sub = world.regions[tbl[int(b)]].subtype
                    comp[sub] = comp.get(sub, 0) + 1
            out["biome_composition"] = {k: round(v / len(land_c), 3) for k, v in sorted(comp.items())}
            seat = region.properties.get("seat") if region.type == "territory" else None
            if seat is not None:
                out["seat"] = {"cell": int(seat), "centroid": [round(float(mesh.centroids[seat][0]), 2), round(float(mesh.centroids[seat][1]), 2)]}
        return out
    return _memo(world, ("region", region.id), build)


# ---------------------------------------------------------------- context export
def _round(o):
    if isinstance(o, float):
        return round(o, 3)
    if isinstance(o, dict):
        return {k: _round(v) for k, v in sorted(o.items())}
    if isinstance(o, (list, tuple)):
        return [_round(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return round(float(o), 3)
    return o


def _biome_context(world, region) -> dict:
    p = region.properties
    return {"id": region.id, "biome": region.subtype, "name": localized(p.get("name", region.subtype)),
            "description": p.get("description"), "sensory_flavor": p.get("sensory_flavor", []),
            "climate_archetype": p.get("climate_archetype"), "typical_primary_economy": p.get("typical_primary_economy", []),
            "travel_difficulty": (p.get("properties") or {}).get("travel_difficulty"), "fauna": p.get("fauna", []),
            "generation_affinities": p.get("generation_affinities", {})}


def cell_context(world, c: int) -> dict:
    mesh, F = world.mesh, world.fields
    c = int(c)
    enums = world.field_enums
    ctx: dict[str, Any] = {"kind": "cell", "cell": c,
                           "position": [float(mesh.centroids[c][0]), float(mesh.centroids[c][1])],
                           "land": bool(F["land"][c])}
    phys = {"elevation_m": int(F["elevation_m"][c]), "relief_class": enums["relief_class"][int(F["relief_class"][c])],
            "slope": float(F["slope"][c]), "volcanic": bool(F["volcanic"][c]),
            "distance_to_coast_km": float(F["coast_distance_km"][c])}
    if F["land"][c]:
        amp = float(F["temp_amplitude_c"][c])
        mean = float(F["temp_mean_c"][c])
        phys.update({"temp_mean_c": mean, "temp_coldest_month_c": mean - amp / 2, "temp_warmest_month_c": mean + amp / 2,
                     "precip_mm": float(F["precip_mm"][c]), "dry_months": int(F["dry_months"][c]),
                     "rain_regime": enums["rain_regime"][int(F["rain_regime"][c])],
                     "climate_archetype": enums["climate_archetype"][int(F["climate_archetype"][c])],
                     "wetness": float(F["wetness"][c]), "basin_id": int(F["basin_id"][c]),
                     "endorheic": bool(F["endorheic"][c])})
        phys["coastal"] = any(not F["land"][j] for j in mesh.neighbors(c))
    ctx["physical"] = phys
    rivers = sorted({f.id for f in world.features.values() for e in f.properties["edges"]
                     if c in mesh.edges[e, 2:4]})
    ctx["rivers"] = rivers
    tbl_b = _index_to_id(world, "biome")
    b = int(F["biome"][c])
    ctx["biome_region"] = tbl_b.get(b) if b >= 0 else None
    if b >= 0:
        ctx["biome"] = _biome_context(world, world.regions[tbl_b[b]])
    here = [p.id for p in world.points.values() if p.properties["cell"] == c]
    ctx["settlement"] = here[0] if here else None
    ctx["routes"] = sorted(r.id for r in world.routes.values() if c in r.properties["cells"])
    lk = int(F["lake"][c])
    ctx["lake"] = f"lake_{lk:03d}" if lk >= 0 else None
    ctx["territory"] = _index_to_id(world, "territory").get(int(F["territory"][c]))
    ctx["region"] = _index_to_id(world, "region").get(int(F["region"][c]))
    ctx["neighbor_biomes"] = sorted({tbl_b.get(int(F["biome"][j])) for j in mesh.neighbors(c) if F["biome"][j] >= 0} - {None})
    return _round(ctx)


def entity_context(world, entity_id: str) -> dict:
    if entity_id.startswith("cell_"):
        return cell_context(world, int(entity_id.split("_")[1]))
    ent = world.regions.get(entity_id) or world.features.get(entity_id) or world.points.get(entity_id) or world.routes.get(entity_id)
    if ent is None:
        raise KeyError(entity_id)
    base: dict[str, Any] = {"kind": ent.type, "id": ent.id, "subtype": ent.subtype, "narrative": json.loads(json.dumps(ent.narrative))}
    mesh = world.mesh
    if ent.type == "route":
        pr = ent.properties
        ends = {k: {"id": pr[k], "category": world.points[pr[k]].subtype, "population": world.points[pr[k]].properties["population"]} for k in ("from", "to")}
        base["route"] = {"kind": ent.subtype, "from": ends["from"], "to": ends["to"], "length_km": pr["length_km"],
                         "effective_km": pr["effective_km"], "travel_days": pr["travel_days"],
                         "terrain_difficulty": round(pr["effective_km"] / max(pr["length_km"], 1e-9), 2),
                         "crossings": pr["crossings"], "passes": pr["passes"], "territories": pr["territories"],
                         "border_crossings": pr["border_crossings"], "relief_share": pr["relief_share"], "biomes": pr["biomes"]}
        return _round(base)
    if ent.type == "settlement":
        p = dict(ent.properties)
        base["settlement"] = {k: p[k] for k in ("population", "site_score", "coastal", "harbor", "river", "elevation_m", "biome",
                                                "territory", "region", "resources", "site_reasons", "titles", "cell", "position")}
        base["settlement"]["cell_context"] = cell_context(world, int(p["cell"]))
        base["settlement"]["routes"] = sorted(
            ({"id": r.id, "kind": r.subtype, "to": r.properties["to"] if r.properties["from"] == ent.id else r.properties["from"],
              "travel_days": r.properties["travel_days"]} for r in world.routes.values() if ent.id in (r.properties["from"], r.properties["to"])),
            key=lambda x: (x["travel_days"], x["id"]))
        return _round(base)
    if ent.type == "river":
        km = mesh.km_per_unit
        p = ent.properties
        base.update({"order_max": p["max_order"], "length_km": p["length_km"], "source": p["source"], "mouth": p["mouth"],
                     "joins": p.get("joins"), "basin_id": p["basin_id"], "segments": len(p["edges"])})
        cells = sorted({int(c) for e in p["edges"] for c in mesh.edges[e, 2:4] if c >= 0})
        tb = _index_to_id(world, "biome")
        base["biomes_crossed"] = sorted({world.regions[tb[int(world.f("biome")[c])]].subtype for c in cells if world.f("biome")[c] >= 0})
        base["territories_crossed"] = sorted({_index_to_id(world, "territory").get(int(world.f("territory")[c])) for c in cells} - {None})
        return _round(base)
    d = region_derived(world, ent)
    base["derived"] = d
    base["physical"] = {k: d[k] for k in ("elevation_m", "climate", "distance_to_coast_km", "coastline_km", "rivers", "lakes") if k in d}
    if ent.type == "biome":
        base["biome"] = _biome_context(world, ent)
        base["biome_properties"] = {k: v for k, v in ent.properties.items() if k not in ("name", "name_text")}
    elif ent.type == "territory":
        base["territory"] = {"seat": d.get("seat"),
                             "biome_composition": d.get("biome_composition"), "neighbors": d["neighbors"],
                             "border_kinds_km": d["border_kinds_km"], "enclaves": d["enclaves"],
                             }
        base["territory"]["regions_touched"] = region_overlap(world, ent)
        sett = settlements_in(world, ent)
        base["territory"]["settlements"] = sett
        base["territory"]["routes"] = routes_in(world, ent)
    elif ent.type == "region":
        base["region"] = {"character": ent.properties.get("character"), "descriptors": ent.properties.get("descriptors"),
                          "dominant_biome": ent.properties.get("dominant_biome"), "biome_composition": ent.properties.get("biome_composition"),
                          "relief": ent.properties.get("relief"), "main_river": ent.properties.get("main_river"),
                          "coastal_share": ent.properties.get("coastal_share"), "neighbors": d["neighbors"],
                          "border_kinds_km": d["border_kinds_km"], "territories_overlapping": territory_overlap(world, ent),
                          "settlements": settlements_in(world, ent)}
    elif ent.type == "lake":
        base["lake"] = {"endorheic": ent.properties.get("endorheic"), "surface_elevation_m": ent.properties.get("surface_elevation_m"),
                        "max_depth_m": ent.properties.get("max_depth_m")}
    return _round(base)


def routes_in(world, terr) -> dict:
    """Routes that pass through a territory and how many cross its border."""
    cells = set(region_cells(world, terr).tolist())
    by_kind: dict[str, int] = {}
    crossing = 0
    km = 0.0
    for r in world.routes.values():
        inside = [c in cells for c in r.properties["cells"]]
        if any(inside):
            by_kind[r.subtype] = by_kind.get(r.subtype, 0) + 1
            crossing += any(inside) and not all(inside)
            km += r.properties["length_km"] * sum(inside) / len(inside)
    return {"count": sum(by_kind.values()), "by_kind": dict(sorted(by_kind.items())), "crossing_the_border": int(crossing), "approx_km": round(km, 1)}


def region_overlap(world, terr) -> list[dict]:
    """Natural regions a territory touches, with the share of the territory in each."""
    cells = region_cells(world, terr)
    reg = world.f("region")[cells]
    ids = _index_to_id(world, "region")
    out = [{"id": ids.get(int(r)), "share": round(float((reg == r).mean()), 3)} for r in np.unique(reg) if r >= 0]
    return sorted(out, key=lambda x: (-x["share"], x["id"] or ""))


def territory_overlap(world, reg) -> list[dict]:
    cells = region_cells(world, reg)
    t = world.f("territory")[cells]
    ids = _index_to_id(world, "territory")
    out = [{"id": ids.get(int(r)), "share": round(float((t == r).mean()), 3)} for r in np.unique(t) if r >= 0]
    return sorted(out, key=lambda x: (-x["share"], x["id"] or ""))


def settlements_in(world, ent) -> dict:
    """Settlement summary of a territory or region: counts by category, population, title holder, largest places."""
    key = ent.type                                         # "territory" or "region"
    mine = [p for p in world.points.values() if p.properties.get(key) == ent.id]
    cats: dict[str, int] = {}
    for p in mine:
        cats[p.subtype] = cats.get(p.subtype, 0) + 1
    title = "territory_capital" if key == "territory" else "region_center"
    holder = [p.id for p in mine if any(t["title"] == title and t.get(key) == ent.id for t in p.properties["titles"])]
    biggest = sorted(mine, key=lambda p: (-p.properties["population"], p.id))[:5]
    return {"counts": dict(sorted(cats.items())), "population": int(sum(p.properties["population"] for p in mine)),
            "capital" if key == "territory" else "center": holder[0] if holder else None,
            "harbors": sum(1 for p in mine if p.properties["harbor"]),
            "largest": [{"id": p.id, "category": p.subtype, "population": p.properties["population"]} for p in biggest]}


def context_json(world, entity_id: str) -> str:
    """Deterministic serialization of the context export."""
    return json.dumps(entity_context(world, entity_id), sort_keys=True, ensure_ascii=False)


# ---------------------------------------------------------------- world context and relations (inputs for narrative layers)
def world_context(world) -> dict:
    """Global facts about the world, small and deterministic."""
    F, mesh = world.fields, world.mesh
    land = F["land"]
    nland = int(land.sum())
    biome_share: dict[str, float] = {}
    tbl = {r.metadata["index"]: r.subtype for r in world.regions_of("biome")}
    for b in F["biome"][land]:
        if b >= 0:
            biome_share[tbl[int(b)]] = biome_share.get(tbl[int(b)], 0) + 1
    enums = world.field_enums
    rc = F["relief_class"][land]
    from core.config import RELIEF_ORDER
    cats: dict[str, int] = {}
    for p in world.points.values():
        cats[p.subtype] = cats.get(p.subtype, 0) + 1
    out = {
        "scenario": {k: world.scenario[k] for k in ("name", "land_km2", "latitude", "rain_regime")} | {"archetype": world.scenario["landmass"]["archetype"],
                                                                                                    "wind": world.scenario["wind"]["prevailing"]},
        "finalized": bool(world.frozen),
        "land": {"cells": nland, "area_km2": round(nland * world.scenario["land_km2"] / world.scenario["land_cells"]), "islands": int(
            len(__import__("core.layers.landmass", fromlist=["x"])._components(__import__("core.layers.landmass", fromlist=["x"]).adjacency_matrix(mesh), land)[1]))},
        "climate": {"temp_c": [round(float(F["temp_mean_c"][land].min()), 1), round(float(F["temp_mean_c"][land].mean()), 1), round(float(F["temp_mean_c"][land].max()), 1)],
                    "precip_mm_mean": int(F["precip_mm"][land].mean()), "dry_months_mean": round(float(F["dry_months"][land].mean()), 1)},
        "relief": {RELIEF_ORDER[i]: round(float((rc == i).mean()), 3) for i in range(len(RELIEF_ORDER))},
        "biomes": {k: round(v / max(sum(biome_share.values()), 1), 3) for k, v in sorted(biome_share.items(), key=lambda kv: (-kv[1], kv[0]))},
        "counts": {"territories": len(world.territories()), "regions": len(world.natural_regions()), "rivers": len(world.features),
                   "lakes": len(world.regions_of("lake")), "settlements": dict(sorted(cats.items())), "routes": len(world.routes)},
        "longest_rivers": [{"id": r.id, "length_km": r.properties["system_length_km"]} for r in sorted(
            world.features.values(), key=lambda r: (-r.properties["system_length_km"], r.id))[:5]],
        "narrative": {"tags": world.settings.narrative_rules["tags"], "stages": {k: v.status for k, v in world.narrative_stages.items()}},
    }
    return _round(out)


def relations(world) -> dict:
    """Who touches whom: the graph narrative layers use to keep content consistent across entities."""
    tid = _index_to_id(world, "territory")
    rid = _index_to_id(world, "region")
    adj = []
    for (a, b), kinds in sorted(border_table(world, "territory")["pair"].items()):
        adj.append({"a": tid.get(a), "b": tid.get(b), "shared_km": round(sum(kinds.values()), 1), "kinds": {k: round(v, 1) for k, v in sorted(kinds.items())}})
    overlap = []
    land = world.f("land")
    pair: dict[tuple[int, int], int] = {}
    for t, r in zip(world.f("territory")[land], world.f("region")[land]):
        if t >= 0 and r >= 0:
            pair[(int(t), int(r))] = pair.get((int(t), int(r)), 0) + 1
    for (t, r), n in sorted(pair.items()):
        overlap.append({"territory": tid[t], "region": rid[r], "cells": n})
    hierarchy = {}
    for t in world.territories():
        mine = [p for p in world.points.values() if p.properties.get("territory") == t.id]
        cap = next((p.id for p in mine if any(x["title"] == "territory_capital" for x in p.properties["titles"])), None)
        hierarchy[t.id] = {"capital": cap, "settlements": sorted(p.id for p in mine)}
    centers = {p.properties.get("region"): p.id for p in world.points.values() if any(x["title"] == "region_center" for x in p.properties["titles"])}
    return _round({
        "territory_adjacency": adj, "region_territory_overlap": overlap, "territory_hierarchy": hierarchy,
        "region_centers": dict(sorted(centers.items())),
        "routes": [{"id": r.id, "kind": r.subtype, "from": r.properties["from"], "to": r.properties["to"], "travel_days": r.properties["travel_days"],
                    "territories": r.properties["territories"]} for r in sorted(world.routes.values(), key=lambda r: r.id)],
        "river_systems": [{"id": r.id, "continues_as": r.properties.get("continues_as"), "through_lake": r.properties.get("through_lake")}
                          for r in sorted(world.features.values(), key=lambda r: r.id) if r.properties.get("continues_as")],
    })
