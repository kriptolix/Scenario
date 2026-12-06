"""Layer N1: origin of names for territories, regions, settlements and routes.

The generator does not invent names (that is left to the user): it draws *why* a place has the name it has, from the catalogue in
name_origins.yaml. What is eligible and how likely each origin is comes from the deterministic world: an origin that points at a
mountain only exists where a mountain really is nearby, and the concrete mountain is recorded as the reference.
"""
from __future__ import annotations

import json

import numpy as np

from core.narrative.index import Facts, WorldIndex
from core.narrative.requirements import REG

ORDER = ("territory", "region", "settlement", "route")
FIELD = "name_origin"


def _ref_key(ref: dict):
    return (ref.get("type"), ref.get("id") or ref.get("cell") or ref.get("token") or ref.get("kind") or json.dumps(ref, sort_keys=True))


def _origins(settings, enabled_tags):
    doc = settings.name_origins
    cats = doc["categories"]
    out = []
    for it in doc["items"]:
        cat = cats[it["category"]]
        tags = set(cat.get("tags", [])) | set(it.get("tags", []))
        if any(not enabled_tags.get(t, False) for t in tags):
            continue
        boosts = []
        for b in it.get("boost", []):
            name, _, f = str(b).partition("*")
            boosts.append((name, float(f)))
        out.append({"id": it["id"], "category": it["category"], "text": it["text"], "types": set(it.get("for") or cat["for"]),
                    "needs": list(it.get("needs", [])), "boost": boosts, "sea": bool(it.get("sea")), "weight": float(it.get("weight", 1.0))})
    return out


def entities_in_order(world):
    return {"territory": world.territories(), "region": world.natural_regions(),
            "settlement": sorted(world.points.values(), key=lambda e: e.id),
            "route": sorted(world.routes.values(), key=lambda e: e.id)}


def generate_names(world, rng, tags: dict | None = None) -> dict:
    S = world.settings
    rules = S.narrative_rules
    enabled = {**rules["tags"], **(tags or {})}
    items = _origins(S, enabled)
    W = WorldIndex(world)
    div = rules["diversity"]
    cw = rules["category_weights"]
    topk = int(rules["reference_choice"]["top_candidates"])
    use_origin: dict[tuple, int] = {}
    use_cat: dict[tuple, int] = {}
    use_ref: dict[tuple, int] = {}
    chosen = skipped_locked = 0
    stats = {"by_category": {}, "by_type": {t: 0 for t in ORDER}, "fallbacks": 0, "refs": {}, "eligible_mean": {}}
    elig_counts: dict[str, list[int]] = {t: [] for t in ORDER}
    for etype, ents in entities_in_order(world).items():
        for ent in ents:
            if FIELD in (ent.narrative.get("_locked") or []):
                skipped_locked += 1
                continue
            F = Facts(W, ent)
            cache: dict[str, object] = {}

            def res(name):
                if name not in cache:
                    cache[name] = REG[name](F)
                return cache[name]

            eligible = []
            for it in items:
                if etype not in it["types"] or (F.is_sea_route and not it["sea"]):
                    continue
                refs, ok = None, True
                for n in it["needs"]:
                    r = res(n)
                    if not r:
                        ok = False
                        break
                    if isinstance(r, list) and refs is None:
                        refs = r
                if not ok:
                    continue
                if refs is not None:
                    refs = [c for c in refs if use_ref.get((etype, _ref_key(c["ref"])), 0) < int(div["max_reference_uses"])]
                    if not refs:
                        continue
                w = it["weight"] * float(cw[etype][it["category"]])
                for name, factor in it["boost"]:
                    if res(name):
                        w *= factor
                w *= float(div["origin_reuse_penalty"]) ** use_origin.get((etype, it["id"]), 0)
                w *= float(div["category_reuse_penalty"]) ** use_cat.get((etype, it["category"]), 0)
                if refs:
                    best = refs[0]
                    w *= float(div["reference_reuse_penalty"]) ** use_ref.get((etype, _ref_key(best["ref"])), 0)
                eligible.append((w, it, refs))
            elig_counts[etype].append(len(eligible))
            if not eligible:                                   # cannot happen with the shipped catalogue (generic origins always fit)
                stats["fallbacks"] += 1
                ent.narrative.pop(FIELD, None)
                continue
            weights = np.array([max(e[0], 1e-9) for e in eligible])
            idx = int(rng.choice(len(eligible), p=weights / weights.sum()))
            _, it, refs = eligible[idx]
            ref = None
            if refs:
                top = refs[:topk]
                sc = np.array([max(c["score"], 1e-6) for c in top])
                ref = top[int(rng.choice(len(top), p=sc / sc.sum()))]["ref"]
                use_ref[(etype, _ref_key(ref))] = use_ref.get((etype, _ref_key(ref)), 0) + 1
            use_origin[(etype, it["id"])] = use_origin.get((etype, it["id"]), 0) + 1
            use_cat[(etype, it["category"])] = use_cat.get((etype, it["category"]), 0) + 1
            ent.narrative[FIELD] = {"id": it["id"], "category": it["category"], "text": it["text"], "reference": ref}
            ent.narrative.setdefault("name", None)
            chosen += 1
            stats["by_type"][etype] += 1
            stats["by_category"][it["category"]] = stats["by_category"].get(it["category"], 0) + 1
            if ref:
                stats["refs"][ref["type"]] = stats["refs"].get(ref["type"], 0) + 1
    stats["eligible_mean"] = {t: round(float(np.mean(v)), 1) if v else 0 for t, v in elig_counts.items()}
    stats.update({"named": chosen, "skipped_locked": skipped_locked, "origins_in_catalogue": len(items),
                  "tags": enabled})
    return stats
