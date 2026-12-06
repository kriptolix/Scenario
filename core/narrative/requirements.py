"""Requirements and conditions of the name origins (name_origins.yaml `needs` and `boost`).

Each function takes the entity's Facts and returns either a bool or a list of candidates
`{"score": float, "ref": {...}}`. A non-empty list means "satisfied, and here is what the origin can point at":
a river that exists, a mountain that is really nearby. The generator draws the concrete reference among the best candidates.
"""
from __future__ import annotations

import json

import numpy as np

from core.config import RELIEF_ORDER
from core.narrative.index import Facts, compass, jr

REG: dict = {}


def req(*names):
    def deco(fn):
        for n in names:
            REG[n] = fn
        return fn
    return deco


def _rank(cands, n=8):
    cands = sorted(cands, key=lambda c: (-round(c["score"], 6), json.dumps(c["ref"], sort_keys=True)))
    return cands[:n]


def _near_key(F: Facts, cell: int) -> float:
    d = float(np.hypot(*(F.W.C[cell] - F.center))) / max(F.W.spacing, 1e-9)
    return 1.0 / (1.0 + 0.15 * d)


def _land_in_area(F, mask):
    return [int(c) for c in F.area_land if mask[c]]


# ====================================================================== geography references
@req("near_mountain")
def near_mountain(F):
    W, th = F.W, F.W.th
    out = []
    reg_cells: dict[int, int] = {}
    for r in W.F["region"][F.area_land]:
        if r >= 0:
            reg_cells[int(r)] = reg_cells.get(int(r), 0) + 1
    for idx, n in reg_cells.items():
        reg = W.region_by_idx[idx]
        if reg.subtype == "mountains":
            out.append({"score": 2.0 + n / max(len(F.area_land), 1), "ref": {"type": "region", "id": reg.id, "character": "mountains"}})
    elev = W.F["elevation_m"]
    peaks = []
    for c in F.area_land.tolist():
        if elev[c] >= th["mountain_elevation_m"] and all(elev[j] <= elev[c] for j in W.nbl[c] if W.land[j]):
            peaks.append(c)
    peaks.sort(key=lambda c: -elev[c])
    for c in peaks[:3]:
        out.append({"score": 1.0 + elev[c] / 4000.0 + _near_key(F, c), "ref": {"type": "landmark", "kind": "peak", "cell": c, "position": W.pos(c), "elevation_m": int(elev[c])}})
    return _rank(out)


@req("near_river")
def near_river(F):
    W = F.W
    cnt: dict[str, tuple[int, int]] = {}
    for c in F.area_land.tolist():
        for rid, o in W.river_of_cell.get(c, {}).items():
            n, m = cnt.get(rid, (0, 0))
            cnt[rid] = (n + 1, max(m, o))
    out = []
    for rid, (n, o) in cnt.items():
        rv = W.world.features[rid]
        out.append({"score": o * 1.5 + min(n, 20) / 10 + rv.properties["length_km"] / 400.0, "ref": {"type": "river", "id": rid, "order": rv.properties["max_order"]}})
    return _rank(out)


@req("near_lake")
def near_lake(F):
    W = F.W
    cnt: dict[int, int] = {}
    for c in F.area_land.tolist():
        if W.F["lake"][c] >= 0:
            cnt[int(W.F["lake"][c])] = cnt.get(int(W.F["lake"][c]), 0) + 1
        for j in W.nbl[c]:
            if W.F["lake"][j] >= 0:
                cnt[int(W.F["lake"][j])] = cnt.get(int(W.F["lake"][j]), 0) + 1
    return _rank([{"score": 1.0 + n / 10, "ref": {"type": "lake", "id": W.lake_id[i]}} for i, n in cnt.items() if i in W.lake_id])


@req("near_forest")
def near_forest(F):
    W = F.W
    out = []
    for b, n in F.biome_counts.items():
        reg = W.biome_by_idx[b]
        if reg.subtype in W.groups["forest"]:
            out.append({"score": n / max(len(F.area_land), 1) * 3 + 0.1, "ref": {"type": "biome", "id": reg.id, "biome": reg.subtype}})
    return _rank(out)


@req("near_swamp")
def near_swamp(F):
    W = F.W
    out = []
    for b, n in F.biome_counts.items():
        reg = W.biome_by_idx[b]
        if reg.subtype in W.groups["swamp"]:
            out.append({"score": n / max(len(F.area_land), 1) * 3 + 0.1, "ref": {"type": "biome", "id": reg.id, "biome": reg.subtype}})
    return _rank(out)


@req("near_valley")
def near_valley(F):
    W = F.W
    depth = W.valley_depth
    out = []
    for c in F.area_land.tolist():
        if depth[c] >= W.th["valley_depth_m"] and W.F["relief_class"][c] <= 1 and not W.lake[c]:
            out.append((depth[c] + (60 if c in W.river_of_cell else 0), c))
    out.sort(reverse=True)
    return [{"score": 1.0 + d / 500 + _near_key(F, c), "ref": {"type": "landmark", "kind": "valley", "cell": c, "position": W.pos(c)}} for d, c in out[:3]]


@req("near_plain")
def near_plain(F):
    W = F.W
    out = []
    reg_cells: dict[int, int] = {}
    for r in W.F["region"][F.area_land]:
        if r >= 0:
            reg_cells[int(r)] = reg_cells.get(int(r), 0) + 1
    for idx, n in reg_cells.items():
        reg = W.region_by_idx[idx]
        if reg.subtype in ("lowlands", "river_basin") and n >= 6:
            out.append({"score": 1.0 + n / max(len(F.area_land), 1) * 2, "ref": {"type": "region", "id": reg.id, "character": reg.subtype}})
    for b, n in F.biome_counts.items():
        reg = W.biome_by_idx[b]
        if reg.subtype in ("grassland", "steppe", "savanna") and n >= 8:
            out.append({"score": 0.8 + n / max(len(F.area_land), 1), "ref": {"type": "biome", "id": reg.id, "biome": reg.subtype}})
    return _rank(out)


@req("near_gorge")
def near_gorge(F):
    W = F.W
    out = []
    for c in F.area_land.tolist():
        if c in W.pass_cells:
            rid, ps = W.pass_cells[c]
            out.append({"score": 2.0 + _near_key(F, c), "ref": {"type": "route", "id": rid, "feature": "pass", "cell": c, "position": ps["position"]}})
    slope = W.F["slope"]
    for c in F.area_land.tolist():
        if c in W.river_of_cell and slope[c] >= 0.3 and W.F["relief_class"][c] >= 2:
            out.append({"score": 1.0 + slope[c] + _near_key(F, c), "ref": {"type": "landmark", "kind": "gorge", "cell": c, "position": W.pos(c), "river": next(iter(W.river_of_cell[c]))}})
    return _rank(out, 5)


@req("near_waterfall")
def near_waterfall(F):
    W = F.W
    out = []
    for c in F.area_land.tolist():
        if c in W.waterfall:
            rid, drop = W.waterfall[c]
            out.append({"score": 1.0 + drop / 400 + _near_key(F, c), "ref": {"type": "landmark", "kind": "waterfall", "cell": c, "position": W.pos(c), "river": rid, "drop_m": int(drop)}})
    return _rank(out, 4)


def _sparse(F, kind, eligible):
    W = F.W
    cfg = W.rules["landmarks"][kind]
    min_rel = RELIEF_ORDER.index(cfg["min_relief"])
    out = []
    for c in F.area_land.tolist():
        if W.F["relief_class"][c] >= min_rel and not W.lake[c] and (c * 2654435761) % int(cfg["modulo"]) == 0 and eligible(c):
            out.append({"score": 1.0 + _near_key(F, c), "ref": {"type": "landmark", "kind": kind, "cell": c, "position": W.pos(c)}})
    return _rank(out, 4)


@req("near_cave")
def near_cave(F):
    W = F.W
    rough = W.groups["rough"] | W.groups["forest"]
    return _sparse(F, "cave", lambda c: W.biome_by_idx.get(int(W.F["biome"][c])) is not None and W.biome_by_idx[int(W.F["biome"][c])].subtype in rough)


@req("near_rock_formation")
def near_rock(F):
    W = F.W
    ok = W.groups["rough"] | W.groups["desert"]
    return _sparse(F, "rock_formation", lambda c: W.biome_by_idx.get(int(W.F["biome"][c])) is not None and W.biome_by_idx[int(W.F["biome"][c])].subtype in ok)


@req("near_island")
def near_island(F):
    W = F.W
    if W.land_tree is None:
        return []
    own = {int(W.comp[c]) for c in F.core_land.tolist()}
    reach = float(W.rules["influence"]["island_search_cells"]) * W.spacing
    idxs = W.land_tree.query_ball_point(F.center, reach)
    best: dict[int, tuple[float, int]] = {}
    for i in idxs:
        c = int(W.land_idx[i])
        comp = int(W.comp[c])
        if comp in own or comp < 0:
            continue
        d = float(np.hypot(*(W.C[c] - F.center)))
        if comp not in best or d < best[comp][0]:
            best[comp] = (d, c)
    out = []
    for comp, (d, c) in best.items():
        size = int(W.comp_sizes[comp])
        out.append({"score": 1.0 + 1.0 / (1 + d / W.spacing) + (0.3 if size < 400 else 0), "ref": {"type": "landmark", "kind": "island", "cell": c, "position": W.pos(c), "size_cells": size}})
    return _rank(out, 4)


@req("near_peninsula")
def near_peninsula(F):
    W = F.W
    thr = W.th["peninsula_sea_fraction"]
    out = [(W.sea_frac[c], c) for c in F.area_land.tolist() if W.coastal[c] and W.sea_frac[c] >= thr]
    out.sort(reverse=True)
    return [{"score": 1.0 + f + _near_key(F, c), "ref": {"type": "landmark", "kind": "peninsula", "cell": c, "position": W.pos(c)}} for f, c in out[:3]]


@req("near_spring")
def near_spring(F):
    W = F.W
    out = []
    for r in W.world.features.values():
        if r.properties["source"] != "spring":
            continue
        for c in W.mesh.vertex_cells[r.metadata["source_vertex"]]:
            if c in F.area_set and W.land[c]:
                out.append({"score": 1.0 + r.properties["max_order"] * 0.3 + _near_key(F, c), "ref": {"type": "landmark", "kind": "spring", "cell": int(c), "position": W.pos(c), "river": r.id}})
                break
    return _rank(out, 4)


@req("near_hot_springs")
def near_hot_springs(F):
    W = F.W
    vol = W.F["volcanic"]
    out = [{"score": 1.0 + _near_key(F, c), "ref": {"type": "landmark", "kind": "hot_springs", "cell": c, "position": W.pos(c)}}
           for c in F.area_land.tolist() if vol[c]]
    if not out:
        for b, n in F.biome_counts.items():
            reg = W.biome_by_idx[b]
            if reg.subtype == "volcanic_region":
                out.append({"score": 1.0, "ref": {"type": "biome", "id": reg.id, "biome": reg.subtype}})
    return _rank(out, 3)


@req("near_coast")
def near_coast(F):
    W = F.W
    cells = [c for c in F.area_land.tolist() if W.coastal[c]]
    if not cells:
        return []
    cells.sort(key=lambda c: -_near_key(F, c))
    c = cells[0]
    return [{"score": 1.0 + len(cells) / max(len(F.area_land), 1), "ref": {"type": "landmark", "kind": "coast", "cell": c, "position": W.pos(c)}}]


@req("near_volcano")
def near_volcano(F):
    W = F.W
    out = []
    reach = int(W.rules["influence"][F.etype]) + int(W.rules["influence"]["volcano_extra_rings"])
    wide = set(W.expand(F.core, reach).tolist())
    for v in W.volcanoes:
        if int(v["cell"]) in wide:
            out.append({"score": 2.0 + _near_key(F, int(v["cell"])), "ref": {"type": "landmark", "kind": "volcano", "cell": int(v["cell"]), "position": W.pos(int(v["cell"])), "height_m": int(v["height_m"])}})
    for b, n in F.biome_counts.items():
        reg = W.biome_by_idx[b]
        if reg.subtype == "volcanic_region":
            out.append({"score": 1.0, "ref": {"type": "biome", "id": reg.id, "biome": reg.subtype}})
    return _rank(out, 3)


@req("near_canyon")
def near_canyon(F):
    W = F.W
    ok = W.groups["canyon_country"]
    out = []
    for c in F.area_land.tolist():
        b = W.biome_by_idx.get(int(W.F["biome"][c]))
        if b is not None and b.subtype in ok and c in W.river_of_cell:
            out.append({"score": 1.0 + _near_key(F, c), "ref": {"type": "landmark", "kind": "canyon", "cell": c, "position": W.pos(c), "river": next(iter(W.river_of_cell[c]))}})
    return _rank(out, 3)


@req("near_pass")
def near_pass(F):
    W = F.W
    out = []
    for c in F.area_land.tolist():
        if c in W.pass_cells:
            rid, ps = W.pass_cells[c]
            out.append({"score": 1.5 + ps["elevation_m"] / 3000 + _near_key(F, c), "ref": {"type": "route", "id": rid, "feature": "pass", "cell": c, "position": ps["position"], "elevation_m": ps["elevation_m"]}})
    return _rank(out, 3)


def _crossings(F, bridge_only=False):
    W = F.W
    out = []
    for rid, cr, c in W.crossings:
        if c in F.area_set and (not bridge_only or cr["kind"] == "bridge"):
            own = 0.8 if (F.etype == "route" and F.e.id == rid) else 0.0
            out.append({"score": 1.0 + cr["order"] * 0.4 + own + _near_key(F, c), "ref": {"type": "route", "id": rid, "feature": cr["kind"], "river": cr["river"], "position": cr["position"]}})
    return _rank(out, 4)


@req("near_crossing")
def near_crossing(F):
    return _crossings(F)


@req("has_bridge")
def has_bridge(F):
    return _crossings(F, bridge_only=True)


@req("near_water")
def near_water(F):
    out = near_river(F)[:2] + near_lake(F)[:2] + near_coast(F)
    return _rank(out, 5)


@req("waters_nearby")
def waters_nearby(F):
    return near_water(F) or ([{"score": 1.0, "ref": {"type": "landmark", "kind": "sea", "position": [jr(F.center[0]), jr(F.center[1])]}}] if F.is_sea_route else [])


@req("fresh_water_source")
def fresh_water_source(F):
    return _rank(near_spring(F) + near_lake(F), 4)


# ====================================================================== biome / flora / fauna
@req("has_biome")
def has_biome(F):
    W = F.W
    out = []
    for b, n in F.biome_counts.items():
        reg = W.biome_by_idx[b]
        out.append({"score": n / max(len(F.area_land), 1), "ref": {"type": "biome", "id": reg.id, "biome": reg.subtype, "color": reg.properties.get("color")}})
    return _rank(out, 4)


def _fauna(F, only=None):
    W = F.W
    out: dict[str, dict] = {}
    for sub, share in F.biome_subtype_share.items():
        for tok in W.settings_biomes[sub].get("fauna", []):
            if only is not None and tok not in only:
                continue
            d = out.setdefault(tok, {"score": 0.0, "ref": {"type": "species", "kind": "fauna", "token": tok, "biome": sub}})
            d["score"] += share
    return _rank(list(out.values()), 6)


@req("fauna_here")
def fauna_here(F):
    return _fauna(F)


@req("dangerous_fauna")
def dangerous_fauna(F):
    return _fauna(F, set(F.W.fauna_rules["dangerous"]))


@req("pastoral")
def pastoral(F):
    g = F.res("game")
    if (len(g) and float(g.mean()) >= F.W.th["pastoral"]) or F.group_share("grass") >= 0.4:
        c = _fauna(F, set(F.W.fauna_rules["domesticable"]))
        return c or [{"score": 1.0, "ref": {"type": "economy", "activity": "herding"}}]
    return []


def _flora(F, kind):
    out = []
    for sub, share in sorted(F.biome_subtype_share.items(), key=lambda kv: -kv[1])[:3]:
        out.append({"score": share + 0.05, "ref": {"type": "flora", "kind": kind, "biome": sub}})
    return out


@req("timber_rich")
def timber_rich(F):
    t = F.res("timber")
    return _flora(F, "tree") if len(t) and float(t.mean()) >= F.W.th["timber_rich"] else []


@req("vegetated")
def vegetated(F):
    t, s = F.res("timber"), F.res("fertile_land")
    if len(t) and (float(t.mean()) >= F.W.th["vegetated_timber"] or float(s.mean()) >= 0.1):
        return _flora(F, "plant")
    return []


@req("fruitful")
def fruitful(F):
    if F.temp >= F.W.th["fruitful_temp_c"] and fertile(F):
        return _flora(F, "fruit")
    return []


# ====================================================================== economy
def _econ(F, activity):
    return [{"score": 1.0, "ref": {"type": "economy", "activity": activity}}]


@req("fertile")
def fertile(F):
    a = F.res("fertile_land")
    return _econ(F, "agriculture") if len(a) and float(a.mean()) >= F.W.th["fertile"] else []


@req("ore_rich")
def ore_rich(F):
    a = F.res("ore")
    if len(a) and float(np.percentile(a, 90)) >= F.W.th["ore_rich"]:
        return [{"score": 1.0, "ref": {"type": "resource", "kind": "ore", "richness": jr(np.percentile(a, 90))}}]
    return []


@req("mining")
def mining(F):
    ins = F.settlements_inside()
    if any(p.properties.get("origin") == "mining" or p.properties.get("economy", {}).get("primary") == "mining" for p in ins):
        return _econ(F, "mining")
    return _econ(F, "mining") if (F.etype != "settlement" and ore_rich(F) and F.etype != "route") else []


@req("fishing_waters")
def fishing_waters(F):
    f = F.W.F["res_fish"][F.area]
    return [{"score": 1.0, "ref": {"type": "economy", "activity": "fishing"}}] if len(f) and float(np.percentile(f, 75)) >= F.W.th["fishing"] else []


@req("has_economy")
def has_economy(F):
    ins = F.settlements_inside()
    prim: dict[str, int] = {}
    for p in ins:
        k = p.properties.get("economy", {}).get("primary")
        if k:
            prim[k] = prim.get(k, 0) + 1
    if not prim:
        return []
    top = max(prim.items(), key=lambda kv: (kv[1], kv[0]))[0]
    return _econ(F, top)


@req("irrigable")
def irrigable(F):
    if fertile(F) and (dry(F) or near_river(F)):
        return _econ(F, "irrigation")
    return []


@req("water_scarce")
def water_scarce(F):
    return fresh_water_source(F) + near_river(F)[:1] if dry(F) else []


@req("on_road")
def on_road(F):
    rts = [r for r in F.routes_touching() if r.subtype != "sea_route"]
    return [{"score": 1.0, "ref": {"type": "route", "id": r.id, "feature": r.subtype}} for r in rts[:3]]


@req("on_trade_route", "trade_road")
def on_trade_route(F):
    rts = [r for r in F.routes_touching() if r.subtype in ("trade_road", "road")]
    if F.etype == "route" and F.e.subtype == "sea_route":
        rts = [F.e]
    rts.sort(key=lambda r: (r.subtype != "trade_road", r.id))
    return [{"score": 2.0 if r.subtype == "trade_road" else 1.0, "ref": {"type": "route", "id": r.id, "feature": r.subtype}} for r in rts[:3]]


@req("route_junction")
def route_junction(F):
    W = F.W
    if F.etype == "settlement":
        n = sum(1 for r in W.routes_of.get(F.e.id, []) if r.subtype != "sea_route")
        return [{"score": 1.0 + n / 4, "ref": {"type": "settlement", "id": F.e.id, "roads": n}}] if n >= 3 else []
    if F.etype == "route":
        out = []
        for end in ("from", "to"):
            sid = F.e.properties[end]
            n = sum(1 for r in W.routes_of.get(sid, []) if r.subtype != "sea_route")
            if n >= 3:
                out.append({"score": 1.0 + n / 4, "ref": {"type": "settlement", "id": sid, "roads": n}})
        return out
    return []


@req("route_heading")
def route_heading(F):
    if F.etype != "route":
        return []
    c = F.e.properties["cells"]
    d = F.W.C[c[-1]] - F.W.C[c[0]]
    return [{"score": 1.0, "ref": {"type": "direction", "value": compass(d[0], d[1]), "from": F.e.properties["from"], "to": F.e.properties["to"]}}]


@req("commercial_port")
def commercial_port(F):
    for p in F.settlements_inside():
        pr = p.properties
        if pr["harbor"] and (p.subtype in ("city", "metropolis") or pr.get("origin") == "harbor"):
            return [{"score": 1.0, "ref": {"type": "settlement", "id": p.id}}]
    return []


# ====================================================================== settlement rank conditions
def _cat_at_least(F, cats):
    return any(p.subtype in cats for p in F.settlements_inside())


@req("city_or_larger")
def city_or_larger(F): return _cat_at_least(F, ("city", "metropolis"))


@req("town_or_larger")
def town_or_larger(F): return _cat_at_least(F, ("town", "city", "metropolis"))


@req("palace_site")
def palace_site(F):
    return any(any(t["title"] == "territory_capital" for t in p.properties.get("titles", [])) or p.subtype == "metropolis" for p in F.settlements_inside())


@req("capital_elsewhere")
def capital_elsewhere(F):
    if F.etype != "settlement":
        return []
    W = F.W
    tid = F.e.properties.get("territory")
    cap = W.capital_of.get(tid)
    if not cap or cap == F.e.id:
        return []
    d = float(np.hypot(*(W.C[W.world.points[cap].properties["cell"]] - W.C[F.e.properties["cell"]]))) * W.km
    return [{"score": 1.0, "ref": {"type": "settlement", "id": cap, "distance_km": int(round(d, -1)), "role": "territory_capital"}}]


# ====================================================================== territory relations
def _direction_to(F, tid):
    W = F.W
    t = W.world.regions[tid]
    cells = W.cells_of(t)
    d = W.C[cells].mean(axis=0) - F.center
    return compass(d[0], d[1])


def _neighbors(F):
    """Other territories within reach: present in the neighborhood, or adjacent to the entity's own territory."""
    W = F.W
    own = F.own_territory
    found: dict[str, float] = {}
    tot = max(len(F.area_land), 1)
    for idx, n in F.territories_in_area.items():
        t = W.territory_by_idx[idx]
        if own is None or t.id != own.id:
            found[t.id] = found.get(t.id, 0) + 1.0 + n / tot
    if own is not None:
        oi = own.metadata["index"]
        for (a, b), kinds in W.territory_pairs().items():
            if oi in (a, b):
                other = W.territory_by_idx[b if a == oi else a].id
                found.setdefault(other, 0.0)
                found[other] += 0.3 + min(sum(kinds.values()) / 200.0, 1.0)
    return found


@req("has_neighbor_territory", "has_neighbor")
def has_neighbor_territory(F):
    nb = _neighbors(F)
    return _rank([{"score": s, "ref": {"type": "territory", "id": tid, "direction": _direction_to(F, tid)}} for tid, s in nb.items()], 4)


@req("border")
def border(F):
    W = F.W
    own = F.own_territory
    if F.etype == "territory":
        return has_neighbor_territory(F)
    tot = max(len(F.area_land), 1)
    others = {W.territory_by_idx[i].id: n for i, n in F.territories_in_area.items()
              if own is None or W.territory_by_idx[i].id != own.id}
    return _rank([{"score": 1.0 + n / tot, "ref": {"type": "territory", "id": t, "direction": _direction_to(F, t)}}
                  for t, n in sorted(others.items())], 3)


@req("border_or_neighbor")
def border_or_neighbor(F):
    return border(F) or has_neighbor_territory(F)


@req("coastal_or_border")
def coastal_or_border(F):
    return coastal(F) or border(F)


@req("natural_border")
def natural_border(F):
    W = F.W
    own = F.own_territory
    if own is None:
        return []
    oi = own.metadata["index"]
    present = set(F.territories_in_area) | {oi}
    out = []
    for (a, b), kinds in W.territory_pairs().items():
        if oi in (a, b) and (F.etype == "territory" or (a in present and b in present)):
            tot = sum(kinds.values())
            nat = kinds.get("river", 0) + kinds.get("ridge", 0)
            if tot > 0 and nat / tot >= 0.5:
                kind = "river" if kinds.get("river", 0) >= kinds.get("ridge", 0) else "ridge"
                other = W.territory_by_idx[b if a == oi else a].id
                out.append({"score": nat / tot + tot / 300.0, "ref": {"type": "border", "kind": kind, "between": [own.id, other]}})
    return _rank(out, 3)


@req("central")
def central(F):
    W = F.W
    diag = float(np.hypot(*W.mesh.bounds))
    return [{"score": 1.0, "ref": {"type": "position", "kind": "center_of_known_land"}}] if float(np.hypot(*(F.center - W.land_center))) <= W.th["central_fraction"] * diag * 0.5 else []


@req("between_features")
def between_features(F):
    kinds = {}
    for name, fn in (("river", near_river), ("mountain", near_mountain), ("lake", near_lake), ("coast", near_coast)):
        c = fn(F)
        if c:
            kinds[name] = c[0]
    if len(kinds) < 2:
        return []
    names = sorted(kinds, key=lambda k: -kinds[k]["score"])[:2]
    return [{"score": 1.0 + kinds[names[0]]["score"] * 0.1, "ref": {"type": "between", "a": kinds[names[0]]["ref"], "b": kinds[names[1]]["ref"]}}]


@req("biome_border")
def biome_border(F):
    share = sorted(F.biome_subtype_share.items(), key=lambda kv: -kv[1])
    thr = F.W.th["biome_border_share"]
    big = [(s, v) for s, v in share if v >= thr]
    if len(big) < 2:
        return []
    ids = {}
    for b in F.biome_counts:
        reg = F.W.biome_by_idx[b]
        ids.setdefault(reg.subtype, reg.id)
    return [{"score": 1.0 + big[1][1], "ref": {"type": "biome_border", "a": {"biome": big[0][0], "id": ids[big[0][0]]}, "b": {"biome": big[1][0], "id": ids[big[1][0]]}}}]


@req("viewpoint")
def viewpoint(F):
    W = F.W
    elev = W.F["elevation_m"]
    base = float(np.mean(elev[F.area_land])) if len(F.area_land) else 0.0
    best = None
    for c in F.area_land.tolist():
        if W.F["relief_class"][c] >= W.hills and elev[c] >= base + W.th["viewpoint_rise_m"] and (best is None or elev[c] > elev[best]):
            best = c
    return [{"score": 1.0 + (elev[best] - base) / 1000, "ref": {"type": "landmark", "kind": "viewpoint", "cell": best, "position": W.pos(best), "elevation_m": int(elev[best])}}] if best is not None else []


# ====================================================================== plain conditions
@req("coastal")
def coastal(F):
    W = F.W
    if F.is_sea_route:
        return True
    if F.etype == "settlement":
        return bool(F.e.properties["coastal"])
    cells = F.core_land if F.etype != "route" else F.core_land
    share = float(np.mean(W.coastal[cells])) if len(cells) else 0.0
    return share >= (0.05 if F.etype in ("territory", "region") else 0.01)


@req("coastal_or_island")
def coastal_or_island(F):
    return coastal(F) and (bool(near_island(F)) or any(int(F.W.comp_sizes[int(F.W.comp[c])]) <= 600 for c in F.core_land.tolist()[:1]))


@req("on_river")
def on_river(F):
    if F.etype == "settlement":
        return bool(F.e.properties.get("river")) or F.e.properties["cell"] in F.W.river_of_cell
    return False


@req("mountainous")
def mountainous(F):
    W = F.W
    rs = F.relief_share
    share = rs.get("mountain", 0) + rs.get("high_mountain", 0)
    if F.etype == "settlement":
        area = W.F["relief_class"][F.area_land]
        share = float(np.mean(area >= RELIEF_ORDER.index("mountain"))) if len(area) else 0.0
    return share >= W.th["mountainous_share"]


@req("forested")
def forested(F): return F.group_share("forest") >= F.W.th["forest_share"]


@req("desert")
def desert(F): return F.group_share("desert") >= 0.4


@req("flat")
def flat(F): return F.slope <= F.W.th["flat_slope"] and F.relief_share.get("lowland", 0) >= 0.5


@req("high_altitude")
def high_altitude(F):
    if F.elev >= F.W.th["high_altitude_m"]:
        return [{"score": 1.0, "ref": {"type": "value", "kind": "altitude_m", "value": int(round(F.elev, -1))}}]
    return []


@req("cold")
def cold(F): return F.temp <= F.W.th["cold_temp_c"]


@req("freezing")
def freezing(F): return F.temp <= F.W.th["freezing_temp_c"] or F.group_share("polar") >= 0.5


@req("snowy")
def snowy(F): return freezing(F) or (cold(F) and (F.elev >= F.W.th["high_altitude_m"] or F.precip >= F.W.th["humid_precip_mm"]))


@req("dry")
def dry(F): return F.dry_months >= F.W.th["dry_months"] or (0 < F.precip < F.W.th["dry_precip_mm"])


@req("wet")
def wet(F): return F.precip >= F.W.th["wet_precip_mm"]


@req("high_latitude")
def high_latitude(F): return abs(F.latitude) >= F.W.th["high_latitude"]


@req("seasonal")
def seasonal(F): return F.amplitude >= F.W.th["seasonal_amplitude_c"]


@req("stormy")
def stormy(F):
    s = F.W.th["stormy"]
    return F.precip >= s["precip_mm"] and F.temp >= s["temp_c"]


@req("windy")
def windy(F): return coastal(F) or bool(high_altitude(F)) or (flat(F) and dry(F))


@req("foggy")
def foggy(F): return F.precip >= F.W.th["humid_precip_mm"] and bool(near_water(F) or near_valley(F))


@req("wet_ground")
def wet_ground(F): return F.wetness >= F.W.th["wet_ground_wetness"]


@req("flood_prone")
def flood_prone(F):
    th = F.W.th["big_river_order"]
    c = [x for x in near_river(F) if x["ref"]["order"] >= th]
    return c or near_lake(F)


@req("seismic")
def seismic(F): return _rank(near_mountain(F) + near_volcano(F), 3)


@req("hidden_passage")
def hidden_passage(F): return _rank(near_cave(F) + near_mountain(F), 3)


@req("echo_site")
def echo_site(F): return _rank(near_valley(F) + near_cave(F), 3) or mountainous(F)


@req("far_view")
def far_view(F): return viewpoint(F) or mountainous(F) or bool(high_altitude(F))


@req("horizon_shape")
def horizon_shape(F): return flat(F) or coastal(F) or mountainous(F)


@req("odor_source")
def odor_source(F):
    out = near_swamp(F)[:1]
    if coastal(F):
        out += near_coast(F)
    if float(np.max(F.res("salt"), initial=0)) >= 0.4:
        out.append({"score": 1.0, "ref": {"type": "resource", "kind": "salt"}})
    out += near_volcano(F)[:1]
    return _rank(out, 4)


@req("sound_source")
def sound_source(F):
    out = [c for c in near_river(F) if c["ref"]["order"] >= 2][:1] + near_waterfall(F)[:1] + near_coast(F)
    if windy(F):
        out.append({"score": 0.6, "ref": {"type": "weather", "kind": "wind"}})
    return _rank(out, 4)
