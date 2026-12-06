"""Layer 9: settlements by size (metropolis, city, town); harbor is an attribute; titles: territory capital, region center."""
from __future__ import annotations

import numpy as np

from core.config import RELIEF_ORDER
from geometry.anchors import anchors_of, is_hard, resolve_cells
from models.region import Entity

NAME = "settlement"
CATEGORIES = ("metropolis", "city", "town")
RES_NAMES = ("fertile_land", "timber", "game", "fish", "ore", "salt")


def site_features(world) -> dict:
    """Everything a site is judged on, as arrays over cells."""
    mesh, F, S = world.mesh, world.fields, world.settings
    cfg = S.rules["settlement"]
    n = mesh.n_cells
    land = F["land"]
    lake = F["lake"] >= 0
    solid = land & ~lake
    nbr = mesh.neighbor_lists()
    river_cell = np.zeros(n, dtype=bool)
    river_of = {}
    mouth = np.zeros(n, dtype=bool)
    confl = np.zeros(n, dtype=bool)
    deg: dict[int, int] = {}
    for f in sorted(world.features.values(), key=lambda f: f.id):
        for e in f.properties["edges"]:
            for c in mesh.edges[e, 2:4]:
                if c >= 0:
                    river_cell[c] = True
                    prev = river_of.get(int(c))
                    if prev is None or world.features[prev].properties["max_order"] < f.properties["max_order"]:
                        river_of[int(c)] = f.id
            for v in mesh.edges[e, :2]:
                deg[int(v)] = deg.get(int(v), 0) + 1
        if f.properties["mouth"] == "sea":
            mouth[mesh.vertex_cells[f.metadata["mouth_vertex"]]] = True
    for v, d in deg.items():
        if d >= 3:
            confl[mesh.vertex_cells[v]] = True
    near_river, near_lake = river_cell.copy(), lake.copy()
    coastal = np.zeros(n, dtype=bool)
    sea_frac = np.zeros(n)
    for c in np.nonzero(land)[0].tolist():
        nb = nbr[c]
        for j in nb:
            near_river[c] |= river_cell[j]
            near_lake[c] |= lake[j]
        ns = sum(1 for j in nb if not land[j])
        coastal[c] = ns > 0
        sea_frac[c] = ns / max(len(nb), 1)
    WA = cfg["water_access"]
    wa = np.full(n, WA["none"])
    wa = np.where(coastal, WA["coast"], wa)
    wa = np.where(near_river, WA["near_river"], wa)
    wa = np.where(near_lake, WA["lake"], wa)
    wa = np.where(river_cell, WA["river"], wa)
    res = {k: F["res_" + k] for k in RES_NAMES}
    # resource diversity: the three best resources within one ring, averaged over the ring
    ring = np.zeros((n, len(RES_NAMES)))
    for c in np.nonzero(solid)[0].tolist():
        idx = [c] + nbr[c]
        for i, k in enumerate(RES_NAMES):
            ring[c, i] = float(np.mean(res[k][idx]))
    div = np.clip(np.sort(ring, axis=1)[:, -3:].sum(axis=1) / 2.0, 0, 1)
    ideal = cfg["harbor"]["ideal_sea_fraction"]
    hq = np.where(coastal, np.clip(1 - np.abs(sea_frac - ideal) / ideal, 0, 1) * (0.6 + 0.4 * res["fish"]), 0.0)
    defense = np.where(F["relief_class"] == RELIEF_ORDER.index("hills"), 1.0,
                       np.where(F["relief_class"] == RELIEF_ORDER.index("highland"), 0.6, 0.0))
    W = cfg["score_weights"]
    score = (W["soil"] * res["fertile_land"] + W["water"] * wa + W["diversity"] * div + W["harbor"] * hq
             + W["confluence"] * confl + W["river_mouth"] * mouth + W["defense"] * defense + W["fish"] * res["fish"]
             + W["ore"] * ring[:, RES_NAMES.index("ore")])
    hab = np.clip((F["temp_mean_c"] + 8) / 16, 0.1, 1.0) * np.clip(0.35 + F["precip_mm"] / 400.0, 0.35, 1.0)
    score = score * hab * (1 - 0.7 * F["slope"]) * np.where(F["wetness"] > 0.85, 0.4, 1.0) \
        * np.where(F["relief_class"] >= RELIEF_ORDER.index("mountain"), 0.5, 1.0)
    score = np.where(solid, score, 0.0)
    return {"score": score, "wa": wa, "hq": hq, "coastal": coastal, "river_cell": river_cell, "river_of": river_of,
            "mouth": mouth, "confl": confl, "near_lake": near_lake, "defense": defense, "ring": ring, "solid": solid,
            "div": div, "nbr": nbr}


def run(world, rng, ctx) -> dict:
    mesh, S, F = world.mesh, world.settings, world.fields
    cfg = S.rules["settlement"]
    n = mesh.n_cells
    C, sp = mesh.centroids, mesh.spacing
    land_total = int(F["land"].sum())
    ft = site_features(world)
    score, solid, hq, coastal = ft["score"], ft["solid"], ft["hq"], ft["coastal"]
    min_score, power = float(cfg["min_score"]), float(cfg["selection_power"])
    territory_f, region_f = F["territory"], F["region"]
    spacing = {c: v * sp for c, v in cfg["spacing_cells"].items()}
    counts = {c: int(round(v * land_total / 1000.0)) for c, v in cfg["per_1000_land_cells"].items()}

    dmin_any = np.full(n, np.inf)
    dmin_harbor = np.full(n, np.inf)
    placed: list[dict] = []
    relaxed = 0
    forced_sites: list[int] = []
    boost = np.ones(n)
    forced: list[tuple[object, int]] = []
    anchor_reports = []
    for a in anchors_of(world, "capital_at"):
        cs = resolve_cells(world, a.properties["location"])
        if not len(cs) or not solid[int(cs[0])]:
            anchor_reports.append({"id": a.id, "kind": "capital_title", "strength": a.properties["strength"],
                                   "status": "unmet", "reason": "location cannot hold a settlement"})
            continue
        c0 = int(cs[0])
        if is_hard(a):
            forced.append((a, c0))
        else:
            boost *= 1 + 4 * np.exp(-(np.hypot(*(C - C[c0]).T) / (6 * sp)) ** 2)

    def has_harbor(cell: int, cat: str) -> bool:
        good = bool(coastal[cell] and hq[cell] >= cfg["harbor"]["min_quality"])
        big = bool(coastal[cell] and cfg["coastal_city_harbor"] and cat in ("metropolis", "city"))
        return good or big

    def place(cell: int, cat: str, locked_id: str | None = None, origin: str = "general", rank: float | None = None):
        placed.append({"cell": int(cell), "category": cat, "locked_id": locked_id, "origin": origin,
                       "rank": float(score[cell] if rank is None else rank)})
        d = np.hypot(*(C - C[cell]).T)
        np.minimum(dmin_any, d, out=dmin_any)
        if origin == "harbor" or has_harbor(cell, cat):
            np.minimum(dmin_harbor, d, out=dmin_harbor)

    def draw(mask: np.ndarray, weights: np.ndarray) -> int | None:
        p = np.where(mask, np.maximum(weights, 0.0) ** power * boost, 0.0)
        if p.sum() <= 0:
            return None
        return int(rng.choice(n, p=p / p.sum()))

    def pick(cat: str, extra_mask: np.ndarray | None = None, weights: np.ndarray | None = None, relax_to: float = 0.4,
             min_s: float | None = None):
        """Weighted draw of a site that keeps its category spacing; spacing is relaxed step by step if needed."""
        nonlocal relaxed
        w = score if weights is None else weights
        factor = 1.0
        while factor >= relax_to:
            mask = solid & (score >= (min_score if min_s is None else min_s)) & (dmin_any >= spacing[cat] * factor)
            if cat == "harbor_town":
                mask &= (dmin_harbor >= spacing["harbor_town"] * factor) & (dmin_any >= 3 * sp * factor)
            if extra_mask is not None:
                mask &= extra_mask
            c = draw(mask, w)
            if c is not None:
                if factor < 1.0:
                    relaxed += 1
                return c
            factor *= 0.8
        return None

    # ---- locked settlements first, then hard capital anchors
    lock_report = []
    for lid in ctx.get("locks", []):
        snap = ctx.get("snapshot", {}).get(lid)
        if not snap or snap["entity"].get("type") != "settlement":
            continue
        ent = snap["entity"]
        c = int(ent["properties"]["cell"])
        if solid[c] and dmin_any[c] >= 0.5 * sp:
            place(c, ent["subtype"], lid, ent["properties"].get("origin", "general"))
            lock_report.append({"id": lid, "status": "honored", "reason": None})
        else:
            lock_report.append({"id": lid, "status": "unmet", "reason": "the site is no longer valid"})
    forced_capital: dict[int, int] = {}
    for a, c0 in forced:
        if dmin_any[c0] < 0.5 * sp:
            anchor_reports.append({"id": a.id, "kind": "capital_title", "strength": "hard", "status": "unmet",
                                   "reason": "a locked settlement already occupies the site"})
            continue
        place(c0, "metropolis")
        forced_capital[int(territory_f[c0])] = len(placed) - 1

    # ---- metropolises: at least one per territory, then up to the budget
    territories = sorted({int(r) for r in territory_f[F["land"]] if r >= 0})
    regions = sorted({int(r) for r in region_f[F["land"]] if r >= 0})
    have = lambda cat, mask: sum(1 for p in placed if p["category"] == cat and mask[p["cell"]])
    for r in territories:
        need = int(cfg["min_per_territory"].get("metropolis", 0))
        while have("metropolis", territory_f == r) < need:
            c = pick("metropolis", territory_f == r)
            if c is None:                                   # barren or cramped territory: its best free cell becomes the metropolis
                free = (territory_f == r) & solid & (dmin_any >= 0.5 * sp)
                if not free.any():
                    break
                c = int(np.argmax(np.where(free, score, -1.0)))
                forced_sites.append(c)
            place(c, "metropolis")
    while sum(1 for p in placed if p["category"] == "metropolis") < counts["metropolis"]:
        c = pick("metropolis")
        if c is None:
            break
        place(c, "metropolis")
    while sum(1 for p in placed if p["category"] == "city") < counts["city"]:
        c = pick("city")
        if c is None:
            break
        place(c, "city")
    # ---- every region gets at least `min_per_region` towns or larger
    need_reg = int(cfg["min_per_region"].get("town", 0))
    for r in regions:
        mask = region_f == r
        while sum(1 for p in placed if mask[p["cell"]]) < need_reg:
            c = pick("town", mask, relax_to=0.15)
            if c is None:                                   # barren or cramped region: take its best free cell anyway
                free = mask & solid & (dmin_any >= 0.5 * sp)
                if not free.any():
                    break
                c = int(np.argmax(np.where(free, score, -1.0)))
                forced_sites.append(c)
            place(c, "town")
    while sum(1 for p in placed if p["category"] == "town") < counts["town"]:
        c = pick("town")
        if c is None:
            break
        place(c, "town")
    # ---- harbor towns: sheltered coasts with good fishing and trade (a port is an attribute, not a size)
    fish = F["res_fish"]
    harbor_score = np.where(coastal & (hq >= cfg["harbor"]["min_quality"]), 0.6 * hq + 0.25 * score + 0.15 * fish, 0.0)
    n_harbor = 0
    while n_harbor < counts["harbor_town"]:
        c = pick("harbor_town", coastal, weights=harbor_score)
        if c is None:
            break
        place(c, "town", origin="harbor", rank=float(harbor_score[c]))
        n_harbor += 1
    # ---- mining towns: ore-rich ground is settled even where the soil is poor
    MI = cfg["mining"]
    ore_ring = ft["ring"][:, RES_NAMES.index("ore")]
    access = 1 - F["slope"]
    mining_w = np.where(solid & (ore_ring >= MI["min_ore"]) & (access >= MI["min_access"]), ore_ring * (0.4 + 0.6 * access), 0.0)
    n_mining = 0
    while n_mining < counts["mining_town"]:
        c = pick("mining_town", None, weights=mining_w, min_s=float(MI["min_score"]))
        if c is None or mining_w[c] <= 0:
            break
        place(c, "town", origin="mining", rank=float(mining_w[c]))
        n_mining += 1

    # ---- populations: the position inside the category range follows the site score
    pop = np.zeros(len(placed))
    for cat in CATEGORIES:
        idx = [i for i, p in enumerate(placed) if p["category"] == cat]
        if not idx:
            continue
        order = sorted(idx, key=lambda i: (placed[i]["rank"], placed[i]["cell"]))
        lo, hi = cfg["population"][cat]
        for rank, i in enumerate(order):
            q = rank / max(len(order) - 1, 1)
            pos = np.clip(0.1 + 0.75 * q + 0.15 * rng.random(), 0, 1)
            pop[i] = lo * (hi / lo) ** pos

    # ---- stable ids: locked settlements keep theirs; the rest are numbered by category then size
    order_all = sorted(range(len(placed)), key=lambda i: (CATEGORIES.index(placed[i]["category"]), -pop[i], placed[i]["cell"]))
    used = {p["locked_id"] for p in placed if p["locked_id"]}
    ids, k = {}, 0
    for i in order_all:
        if placed[i]["locked_id"]:
            ids[i] = placed[i]["locked_id"]
            continue
        while f"settlement_{k:03d}" in used:
            k += 1
        ids[i] = f"settlement_{k:03d}"
        used.add(ids[i])
    id_to_cat = {}
    territory_ids = {r.metadata["index"]: r.id for r in world.territories("territory")}
    region_ids = {r.metadata["index"]: r.id for r in world.natural_regions()}
    biome_sub = {r.metadata["index"]: r.subtype for r in world.regions_of("biome")}
    nbr = ft["nbr"]
    min_res = float(cfg["resource_report_min"])
    rings = int(cfg["resource_radius_rings"])
    def economy(p, reach, c):
        """Primary and secondary activity from what is within reach; a mining or harbor origin decides the primary one."""
        w = {"agriculture": reach.get("fertile_land", 0.0), "logging": reach.get("timber", 0.0) * 0.8,
             "herding": reach.get("game", 0.0) * 0.7, "mining": reach.get("ore", 0.0) * 1.1,
             "salt_works": reach.get("salt", 0.0) * 1.1,
             "fishing": reach.get("fish", 0.0) * (1.0 if coastal[c] or ft["near_lake"][c] else 0.3)}
        if has_harbor(c, p["category"]) or ft["confl"][c]:
            w["trade"] = 0.45 + 0.1 * (p["category"] != "town")
        order = sorted(w.items(), key=lambda kv: (-kv[1], kv[0]))
        primary = {"mining": "mining", "harbor": "trade" if p["category"] != "town" else "fishing"}.get(p["origin"], order[0][0])
        if p["origin"] == "harbor" and w.get("fishing", 0) < 0.2:
            primary = "trade"
        return {"primary": primary, "secondary": [k for k, v in order if k != primary and v >= 0.3][:2]}

    for i in order_all:
        p = placed[i]
        c = p["cell"]
        area = {c}
        frontier = {c}
        for _ in range(rings):
            frontier = {j for x in frontier for j in nbr[x]} - area
            area |= frontier
        area = sorted(area)
        reach = {}
        near = [c] + list(nbr[c])
        for rname in RES_NAMES:
            # deposits are local: judge each resource by its better reading, the wide area or the immediate surroundings
            v = max(float(np.mean(F["res_" + rname][area])), float(np.mean(F["res_" + rname][near])))
            if v >= min_res:
                reach[rname] = round(v, 3)
        reasons = []
        if ft["confl"][c]:
            reasons.append("river_confluence")
        if ft["mouth"][c]:
            reasons.append("river_mouth")
        elif ft["river_cell"][c]:
            reasons.append("river")
        if ft["near_lake"][c]:
            reasons.append("lake")
        if coastal[c] and hq[c] >= cfg["harbor"]["min_quality"]:
            reasons.append("sheltered_harbor")
        elif coastal[c]:
            reasons.append("coast")
        if p["origin"] == "mining" or reach.get("ore", 0) >= 0.45:
            reasons.append("ore_deposit")
        if reach.get("salt", 0) >= 0.45:
            reasons.append("salt_source")
        if ft["defense"][c] >= 1:
            reasons.append("defensible_hills")
        reasons += [f"{r}_nearby" for r in reach]
        sid = ids[i]
        id_to_cat[sid] = p["category"]
        world.points[sid] = Entity(
            id=sid, type="settlement", subtype=p["category"],
            properties={"cell": c, "position": [round(float(C[c][0]), 3), round(float(C[c][1]), 3)],
                        "population": int(round(pop[i], -1)), "site_score": round(float(score[c]), 3),
                        "coastal": bool(coastal[c]), "harbor": has_harbor(c, p["category"]),
                        "harbor_quality": round(float(hq[c]), 3), "origin": p["origin"], "economy": economy(p, reach, c),
                        "river": ft["river_of"].get(c), "elevation_m": int(F["elevation_m"][c]),
                        "biome": biome_sub.get(int(F["biome"][c])), "territory": territory_ids.get(int(territory_f[c])),
                        "region": region_ids.get(int(region_f[c])), "resources": reach, "site_reasons": reasons,
                        "titles": []},
            metadata={"stage": "settlement", "locked": bool(p["locked_id"])})

    # ---- titles: lottery for capitals among the metropolises of each territory; regional seats by region
    by_territory: dict[str, list[str]] = {}
    by_region: dict[str, list[str]] = {}
    for sid, e in world.points.items():
        by_territory.setdefault(e.properties["territory"], []).append(sid)
        by_region.setdefault(e.properties["region"], []).append(sid)
    capitals: dict[str, str] = {}
    tier_order = ["metropolis", "city", "town"]

    def lottery(sids: list[str]) -> str:
        w = np.array([max(world.points[s].properties["site_score"], 1e-6) * float(boost[world.points[s].properties["cell"]]) for s in sids])
        return sids[int(rng.choice(len(sids), p=w / w.sum()))]

    for rid in sorted(k for k in by_territory if k is not None):
        pool = sorted(by_territory[rid])
        idx_r = [i for i, r in territory_ids.items() if r == rid][0]
        if idx_r in forced_capital:
            capitals[rid] = ids[forced_capital[idx_r]]
        else:
            for tier in tier_order:
                cand = [s for s in pool if world.points[s].subtype == tier]
                if cand:
                    capitals[rid] = lottery(cand)       # lottery among the largest category present (metropolises normally)
                    break
        world.points[capitals[rid]].properties["titles"].append({"title": "territory_capital", "territory": rid})
    cap_set = set(capitals.values())
    for gid in sorted(k for k in by_region if k is not None):
        pool = sorted(by_region[gid])
        caps_here = [s for s in pool if s in cap_set]
        if caps_here:
            seat = caps_here[0]                                # a capital that lies in the region is its natural center
        else:
            seat = None
            for tier in tier_order:
                cand = [s for s in pool if world.points[s].subtype == tier]
                if cand:
                    seat = lottery(cand)
                    break
        if seat:
            world.points[seat].properties["titles"].append({"title": "region_center", "region": gid})

    for a, c0 in forced:
        sid = ids[forced_capital[int(territory_f[c0])]] if int(territory_f[c0]) in forced_capital else None
        ok = sid is not None and capitals.get(world.points[sid].properties["territory"]) == sid
        anchor_reports.append({"id": a.id, "kind": "capital_title", "strength": "hard", "status": "honored" if ok else "unmet",
                               "reason": None if ok else "the forced settlement did not become capital", "settlement": sid})
    ctx["anchors"].extend(anchor_reports)
    ctx["lock_report"].extend(lock_report)
    cat_counts = {c: sum(1 for e in world.points.values() if e.subtype == c) for c in CATEGORIES}
    origins = {o: sum(1 for e in world.points.values() if e.properties["origin"] == o) for o in ("general", "harbor", "mining")}
    return {"counts": cat_counts, "origins": origins, "targets": counts,
            "population_total": int(sum(e.properties["population"] for e in world.points.values())),
            "capitals": capitals, "spacing_relaxed": relaxed, "forced_sites": len(forced_sites),
            "harbors": sum(1 for e in world.points.values() if e.properties["harbor"]),
            "regions_without_settlement": [region_ids[r] for r in regions if region_ids[r] not in by_region]}
