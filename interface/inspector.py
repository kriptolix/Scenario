"""Entity inspection, validated edits and layer payloads for the interface (no web framework here)."""
from __future__ import annotations

import json
import re
from typing import Any

import numpy as np

from core import derived
from core.config import RELIEF_ORDER, localized
from models.region import Entity

PROTECTED = {"id", "type", "subtype", "parent_id", "geometry", "cells", "mesh", "edges_geometry"}
SAVE_NAME = re.compile(r"^[A-Za-z0-9_\-]{1,64}$")


class EditError(ValueError):
    pass


def display_name(world, ent: Entity) -> str:
    given = ent.narrative.get("name") if hasattr(ent, "narrative") else None
    if given:
        return str(given)
    return default_name(world, ent)


def default_name(world, ent: Entity) -> str:
    if ent.type == "biome":
        return f"{localized(ent.properties.get('name', ent.subtype))} ({ent.id})"
    if ent.type == "territory":
        return f"Territory {ent.metadata.get('index', '')}".strip()
    if ent.type == "region":
        return f"{ent.subtype.replace('_', ' ').capitalize()} {ent.metadata.get('index', '')}".strip()
    if ent.type == "lake":
        return f"Lake {ent.metadata.get('index', '')}"
    if ent.type == "river":
        return f"River {ent.id.split('_')[1]}"
    if ent.type == "settlement":
        return f"{ent.subtype.capitalize()} {ent.id.split('_')[1]}"
    if ent.type == "route":
        return f"{ent.subtype.replace('_', ' ').capitalize()} {ent.id.split('_')[1]}"
    return ent.id


def list_entities(world) -> list[dict]:
    out = []
    for e in list(world.regions.values()) + list(world.features.values()) + list(world.points.values()) + list(world.routes.values()):
        d = {"id": e.id, "type": e.type, "subtype": e.subtype, "name": display_name(world, e)}
        if e.type == "river":
            d["length_km"] = e.properties.get("length_km")
        elif e.type == "settlement":
            d["population"] = e.properties.get("population")
        elif e.type == "route":
            d["length_km"] = e.properties.get("length_km")
        else:
            d["cells"] = e.metadata.get("cells")
        out.append(d)
    return sorted(out, key=lambda d: (d["type"], d["id"]))


def get_entity(world, entity_id: str) -> dict:
    if entity_id.startswith("cell_"):
        c = int(entity_id.split("_")[1])
        if not 0 <= c < world.mesh.n_cells:
            raise KeyError(entity_id)
        ctx = derived.cell_context(world, c)
        return {"id": entity_id, "type": "cell", "subtype": "cell", "properties": ctx.get("physical", {}),
                "metadata": {}, "derived": ctx}
    ent = world.regions.get(entity_id) or world.features.get(entity_id) or world.points.get(entity_id) or world.routes.get(entity_id)
    if ent is None:
        raise KeyError(entity_id)
    d = ent.to_dict()
    d["name"] = display_name(world, ent)
    d["editable"] = ["narrative"] if world.frozen else ["properties", "metadata", "narrative"]
    d["frozen"] = bool(world.frozen)
    d["derived"] = derived.entity_context(world, entity_id)
    return d


def _check_json(value: Any, what: str):
    if not isinstance(value, dict):
        raise EditError(f"{what} must be a JSON object")
    try:
        json.dumps(value)
    except (TypeError, ValueError) as exc:
        raise EditError(f"{what} is not valid JSON: {exc}") from exc


NARRATIVE_FIELDS = ("name", "name_origin", "_locked")


def _check_narrative(world, narr) -> dict:
    """Narrative content is free-form JSON, except for the fields the engine itself relies on."""
    _check_json(narr, "narrative")
    name = narr.get("name")
    if name is not None and (not isinstance(name, str) or len(name) > 120):
        raise EditError("narrative.name must be text of at most 120 characters, or null")
    locked = narr.get("_locked", [])
    if not isinstance(locked, list) or any(not isinstance(x, str) for x in locked):
        raise EditError("narrative._locked must be a list of field names")
    o = narr.get("name_origin")
    if o is not None:
        known = {it["id"] for it in world.settings.name_origins["items"]}
        if not isinstance(o, dict) or o.get("id") not in known:
            raise EditError("narrative.name_origin.id must be an id from the name origin catalogue")
    return narr


def patch_entity(world, entity_id: str, body: dict) -> dict:
    ent = world.regions.get(entity_id) or world.features.get(entity_id) or world.points.get(entity_id) or world.routes.get(entity_id)
    if ent is None:
        raise KeyError(entity_id)
    bad = [k for k in body if k in PROTECTED]
    if bad:
        raise EditError(f"protected fields cannot be edited: {', '.join(sorted(bad))}")
    unknown = [k for k in body if k not in ("properties", "metadata", "narrative")]
    if unknown:
        raise EditError(f"only 'properties', 'metadata' and 'narrative' can be edited, got: {', '.join(sorted(unknown))}")
    if "narrative" in body:
        new_narr = _check_narrative(world, body["narrative"])
    if world.frozen and ("properties" in body or "metadata" in body):
        raise EditError("this world is finalized: only narrative content can be edited")
    new_props = body.get("properties", ent.properties)
    new_meta = body.get("metadata", ent.metadata)
    _check_json(new_props, "properties")
    _check_json(new_meta, "metadata")
    if ent.type == "river" and new_props.get("edges") != ent.properties.get("edges"):
        raise EditError("river geometry (properties.edges) is protected")
    if ent.type == "route":
        for k in ("cells", "from", "to", "kind"):
            if new_props.get(k) != ent.properties.get(k):
                raise EditError(f"properties.{k} is geometry and is protected")
    if ent.type == "settlement":
        for k in ("cell", "position"):
            if new_props.get(k) != ent.properties.get(k):
                raise EditError(f"properties.{k} is geometry and is protected")
    if ent.type == "territory":
        seat = new_props.get("seat")
        if seat is not None:
            from core.derived import region_cells
            if int(seat) not in set(region_cells(world, ent).tolist()):
                raise EditError("seat must be a cell inside the territory")
    if ent.type in ("biome", "territory", "lake", "region"):
        for k in ("index", "stage"):
            if k in ent.metadata and new_meta.get(k) != ent.metadata[k]:
                raise EditError(f"metadata.{k} is generated geometry bookkeeping and is protected")
    ent.properties, ent.metadata = new_props, new_meta
    if "narrative" in body:
        ent.narrative = new_narr
    world.touch()
    return get_entity(world, entity_id)


# ------------------------------------------------------------------ layer payloads
def mesh_payload(world) -> dict:
    m = world.mesh
    return {"bounds": list(m.bounds), "km_per_unit": m.km_per_unit,
            "vertices": np.round(m.vertices, 2).reshape(-1).tolist(),
            "cells": [c.tolist() for c in m.cells], "sites": np.round(m.sites, 3).reshape(-1).tolist()}


def _hillshade(world) -> np.ndarray:
    def build():
        from core.layers.relief import _cell_gradient
        m = world.mesh
        g = _cell_gradient(m, world.f("elevation_m").astype(float))
        g = g / (m.spacing * m.km_per_unit * 1000.0)              # metres per metre
        light = np.array([-1.0, -1.0]) / np.sqrt(2)
        s = np.tanh(-(g @ light) * 6.0)
        return np.where(world.f("land"), 0.5 + 0.5 * s, 0.5)
    return derived._memo(world, "hillshade", build)


def _labels(world, level: str) -> list[dict]:
    out = []
    for r in world.regions.values():
        lvl = derived.level_of(r)
        if lvl != level:
            continue
        d = derived.region_derived(world, r)
        if not d.get("area_cells"):
            continue
        x, y = d["anchor_point"]
        out.append({"id": r.id, "name": display_name(world, r), "x": x, "y": y, "area_cells": d["area_cells"], "level": lvl})
    return out


def layer_payload(world, name: str) -> dict:
    F, m = world.fields, world.mesh
    r1 = lambda a, k=1: np.round(np.asarray(a, dtype=float), k).tolist()
    if name == "land":
        return {"land": F["land"].astype(int).tolist(), "coast_distance_km": r1(F["coast_distance_km"])}
    if name == "relief":
        return {"elevation_m": F["elevation_m"].tolist(), "relief_class": F["relief_class"].tolist(),
                "classes": list(RELIEF_ORDER), "shade": r1(_hillshade(world), 3), "slope": r1(F["slope"], 3),
                "volcanic": F["volcanic"].astype(int).tolist()}
    if name == "temperature":
        return {"temp_mean_c": r1(F["temp_mean_c"]), "temp_amplitude_c": r1(F["temp_amplitude_c"])}
    if name == "precipitation":
        return {"precip_mm": r1(F["precip_mm"], 0), "dry_months": F["dry_months"].tolist()}
    if name == "resources":
        return {k: r1(F["res_" + k], 2) for k in ("ore", "timber", "game", "fish", "salt", "fertile_land")}
    if name == "routes":
        out = []
        for rt in sorted(world.routes.values(), key=lambda r: r.id):
            pr = rt.properties
            out.append({"id": rt.id, "kind": rt.subtype, "from": pr["from"], "to": pr["to"], "travel_days": pr["travel_days"],
                        "points": [[round(float(m.centroids[c][0]), 2), round(float(m.centroids[c][1]), 2)] for c in pr["cells"]],
                        "crossings": [{"x": c["position"][0], "y": c["position"][1], "kind": c["kind"]} for c in pr["crossings"]],
                        "passes": [{"x": q["position"][0], "y": q["position"][1]} for q in pr["passes"]]})
        return {"routes": out}
    if name == "settlements":
        caps = {t["territory"]: p.id for p in world.points.values() for t in p.properties["titles"] if t["title"] == "territory_capital"}
        return {"settlements": [{"id": p.id, "category": p.subtype, "x": p.properties["position"][0], "y": p.properties["position"][1],
                                 "cell": p.properties["cell"], "population": p.properties["population"], "harbor": p.properties["harbor"],
                                 "capital": any(t["title"] == "territory_capital" for t in p.properties["titles"]),
                                 "center": any(t["title"] == "region_center" for t in p.properties["titles"])}
                                for p in sorted(world.points.values(), key=lambda p: p.id)]}
    if name == "hydrology":
        rivers = []
        for f in world.features.values():
            pts = []
            for i, e in enumerate(f.properties["edges"]):
                a, b = int(m.edges[e, 0]), int(m.edges[e, 1])
                if not pts:
                    pts.append(a)
                    pts.append(b)
                else:
                    last = pts[-1]
                    pts.append(b if a == last else a)
            rivers.append({"id": f.id, "order": f.properties["order"], "max_order": f.properties["max_order"],
                           "points": [[round(float(m.vertices[v][0]), 2), round(float(m.vertices[v][1]), 2)] for v in pts]})
        return {"rivers": rivers, "lake": F["lake"].tolist(), "wetness": r1(F["wetness"], 2),
                "endorheic": F["endorheic"].astype(int).tolist()}
    if name == "biome":
        pal = {r.metadata["index"]: {"id": r.id, "biome": r.subtype, "color": r.properties.get("color", "#888888"),
                                     "name": localized(r.properties.get("name", r.subtype))} for r in world.regions_of("biome")}
        return {"biome": F["biome"].tolist(), "palette": {str(k): v for k, v in pal.items()}}
    if name == "territory":
        return {"territory": F["territory"].tolist(),
                "territories": {r.id: {"index": r.metadata["index"], "seat": r.properties.get("seat")} for r in world.regions_of("territory")},
                "labels": _labels(world, "territory")}
    if name == "regions":
        return {"region": F["region"].tolist(),
                "regions": {r.id: {"index": r.metadata["index"], "character": r.subtype} for r in world.regions_of("region")},
                "labels": _labels(world, "region")}
    if name == "borders":
        out = []
        for level in ("territory", "region"):
            lab = F[level]
            for e, (v0, v1, a, b) in enumerate(m.edges.tolist()):
                if a < 0 or b < 0 or not (F["land"][a] and F["land"][b]) or lab[a] == lab[b]:
                    continue
                if lab[a] < 0 or lab[b] < 0:
                    continue
                kind = _edge_kind(world, e, a, b, level)
                out.append([round(float(m.vertices[v0][0]), 2), round(float(m.vertices[v0][1]), 2),
                            round(float(m.vertices[v1][0]), 2), round(float(m.vertices[v1][1]), 2), kind, level])
        return {"edges": out, "kinds": ["river", "ridge", "biome_edge", "arbitrary"]}
    if name == "mesh":
        return mesh_payload(world)
    raise KeyError(name)


def _edge_kind(world, e, a, b, level) -> str:
    F = world.fields
    river = derived._memo(world, "river_edges", lambda: {x for f in world.features.values() for x in f.properties["edges"]})
    if e in river:
        return "river"
    if abs(int(F["elevation_m"][a]) - int(F["elevation_m"][b])) >= float(world.settings.rules["derived"]["ridge_step_m"]):
        return "ridge"
    if F["biome"][a] != F["biome"][b]:
        return "biome_edge"
    return "arbitrary"


LAYERS = ["land", "relief", "temperature", "precipitation", "hydrology", "biome", "resources", "regions", "territory", "borders", "settlements", "routes", "mesh"]


def world_summary(world) -> dict:
    land = world.fields.get("land")
    return {"id": world.id, "name": world.name, "seed": world.seed, "scenario": world.scenario,
            "schema_version": world.schema_version,
            "stages": {k: {"status": v.status, "seed": v.seed, "input_hash": v.input_hash,
                           "report": _light_report(v.report)} for k, v in world.stages.items()},
            "cells": world.mesh.n_cells if world.mesh else 0, "land_cells": int(land.sum()) if land is not None else 0,
            "counts": {"biomes": len(world.regions_of("biome")), "lakes": len(world.regions_of("lake")),
                       "territories": len(world.territories()), "regions": len(world.natural_regions()),
                       "rivers": len(world.features), "settlements": len(world.points), "routes": len(world.routes)},
            "frozen": bool(world.frozen), "frozen_info": world.frozen_info,
            "narrative_stages": {k: {"status": v.status, "seed": v.seed, "report": _light_report(v.report)} for k, v in world.narrative_stages.items()},
            "last_run": world.metadata.get("last_run"), "anchors": [a.to_dict() for a in world.anchors]}


def _light_report(rep: dict) -> dict:
    """Drop bulky geometry (spines, ranges, solver event logs) from the summary."""
    skip = {"spine", "ranges", "lobes", "events", "volcanoes"}
    out = {}
    for k, v in rep.items():
        if k in skip:
            continue
        if isinstance(v, dict):
            v = _light_report(v)
        out[k] = v
    return out
