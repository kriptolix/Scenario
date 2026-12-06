"""JSON -> World with validation before anything is built (spec 14)."""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np

from core.config import Settings
from models.mesh import Mesh
from models.region import Anchor, Entity, Feature, Region
from models.world import StageRecord, World
from persistence.migrations import SchemaError, migrate
from persistence.serializer import FIELD_KEYS, MESH_KEYS, TOP_KEYS, WORLD_KEYS, decode_field


class LoadError(ValueError):
    pass


def read_document(path: str | Path) -> dict:
    raw = Path(path).read_bytes()
    if raw[:2] == b"\x1f\x8b":
        try:
            raw = gzip.decompress(raw)
        except Exception as exc:
            raise LoadError(f"corrupt gzip file: {exc}") from exc
    try:
        doc = json.loads(raw.decode("utf-8"))
    except Exception as exc:
        raise LoadError(f"not a valid world file: {exc}") from exc
    if not isinstance(doc, dict):
        raise LoadError("not a valid world file: top level must be an object")
    return doc


def validate_document(doc: dict) -> list[str]:
    """Structural checks that do not need the world to be built. Returns every problem found."""
    P: list[str] = []
    for sec in ("schema_version", "world", "settings", "stages", "mesh", "fields", "regions", "features", "anchors"):
        if sec not in doc:
            P.append(f"missing required section '{sec}'")
    if P:
        return P
    mesh = doc["mesh"]
    if mesh is None:
        return P + ["mesh section is empty"]
    for k in MESH_KEYS:
        if k not in mesh:
            P.append(f"mesh is missing '{k}'")
    if P:
        return P
    n = len(mesh["cells"])
    nv = len(mesh["vertices"])
    if len(mesh["sites"]) != n:
        P.append(f"mesh has {len(mesh['sites'])} sites for {n} cells")
    for i, ring in enumerate(mesh["cells"]):
        if any((not isinstance(v, int)) or v < 0 or v >= nv for v in ring):
            P.append(f"cell {i} references a missing vertex")
            break
    for name, f in doc["fields"].items():
        if f.get("length") != n:
            P.append(f"field '{name}' has length {f.get('length')}, expected {n}")
        for k in ("encoding", "data"):
            if k not in f:
                P.append(f"field '{name}' is missing '{k}'")
    ids: set[str] = set()
    for section in ("regions", "features", "points", "routes"):
        for rid, r in doc.get(section, {}).items():
            if rid != r.get("id"):
                P.append(f"{section} key '{rid}' does not match its id '{r.get('id')}'")
            if r.get("id") in ids:
                P.append(f"duplicate id '{r.get('id')}'")
            ids.add(r.get("id"))
            for k in ("id", "type", "subtype"):
                if k not in r:
                    P.append(f"{section} '{rid}' is missing '{k}'")
    if P:
        return P
    # indices must exist
    counts = {"biome": 0, "lake": 0, "territory": 0, "region": 0}
    for r in doc["regions"].values():
        key = r["type"]
        if key in counts:
            counts[key] += 1
    checks = {"biome": "biome", "lake": "lake", "territory": "territory", "region": "region"}
    for fname, key in checks.items():
        if fname in doc["fields"]:
            arr, _ = decode_field(doc["fields"][fname])
            if len(arr) and (arr.max() >= counts[key] or arr.min() < -1):
                P.append(f"field '{fname}' references a {key} that does not exist")
    for r in doc["regions"].values():
        pid = r.get("parent_id")
        if pid is not None and pid not in doc["regions"]:
            P.append(f"region '{r['id']}' has missing parent '{pid}'")
    ncell = len(mesh["cells"])
    for pt in doc.get("points", {}).values():
        c = pt.get("properties", {}).get("cell")
        if not isinstance(c, int) or not 0 <= c < ncell:
            P.append(f"settlement '{pt.get('id')}' references a missing cell")
    for rt in doc.get("routes", {}).values():
        pr = rt.get("properties", {})
        if any((not isinstance(c, int)) or not 0 <= c < ncell for c in pr.get("cells", [])):
            P.append(f"route '{rt.get('id')}' references a missing cell")
        for end in ("from", "to"):
            if pr.get(end) not in doc.get("points", {}):
                P.append(f"route '{rt.get('id')}' connects a missing settlement '{pr.get(end)}'")
    for f in doc["features"].values():
        ne = len(mesh["edges"])
        if any(e < 0 or e >= ne for e in f.get("properties", {}).get("edges", [])):
            P.append(f"feature '{f['id']}' references a missing edge")
    return P


def _biome_connectivity(world: World) -> list[str]:
    if "biome" not in world.fields:
        return []
    from core.layers.landmass import _components, adjacency_matrix
    adj = adjacency_matrix(world.mesh)
    bio = world.fields["biome"]
    P = []
    for r in world.regions_of("biome"):
        mask = bio == r.metadata["index"]
        _, sizes = _components(adj, mask)
        if len(sizes) > 1:
            P.append(f"biome region '{r.id}' is not connected")
    return P


def world_from_dict(doc: dict) -> World:
    try:
        doc = migrate(doc)
    except SchemaError as exc:
        raise LoadError(str(exc)) from exc
    problems = validate_document(doc)
    if problems:
        raise LoadError("invalid world file:\n  - " + "\n  - ".join(problems))
    settings = Settings.from_snapshot(doc["settings"])
    wsec = doc["world"]
    mesh_doc = doc["mesh"]
    mesh = Mesh.from_dict(mesh_doc)
    scenario = wsec["scenario"]
    mesh.set_scale(scenario["land_km2"] / scenario["land_cells"])
    w = World(id=wsec["id"], name=wsec["name"], seed=int(wsec["seed"]), scenario=scenario, settings=settings,
              schema_version=doc["schema_version"], mesh=mesh, metadata=dict(wsec.get("metadata", {})),
              seed_overrides={k: int(v) for k, v in wsec.get("seed_overrides", {}).items()},
              frozen=bool(wsec.get("frozen", False)), frozen_info=dict(wsec.get("frozen_info", {})))
    w.narrative_stages = {k: StageRecord.from_dict(v) for k, v in doc.get("narrative_stages", {}).items()}
    w.stages = {k: StageRecord.from_dict(v) for k, v in doc["stages"].items()}
    for name, fd in doc["fields"].items():
        arr, enum = decode_field(fd)
        w.fields[name] = arr
        if enum:
            w.field_enums[name] = list(enum)
        extra = {k: v for k, v in fd.items() if k not in FIELD_KEYS}
        if extra:
            w.section_extra[f"field:{name}"] = extra
    w.regions = {k: Region.from_dict(v) for k, v in doc["regions"].items()}
    w.features = {k: Feature.from_dict(v) for k, v in doc["features"].items()}
    w.points = {k: Entity.from_dict(v) for k, v in doc.get("points", {}).items()}
    w.routes = {k: Entity.from_dict(v) for k, v in doc.get("routes", {}).items()}
    from core.config import STAGES
    for st in STAGES:                                   # files written before a stage existed show it as pending
        w.stages.setdefault(st, StageRecord(st))
    w.anchors = [Anchor.from_dict(a) for a in doc["anchors"]]
    w.extra = {k: v for k, v in doc.items() if k not in TOP_KEYS}
    wx = {k: v for k, v in wsec.items() if k not in WORLD_KEYS}
    if wx:
        w.section_extra["world"] = wx
    mx = {k: v for k, v in mesh_doc.items() if k not in MESH_KEYS}
    if mx:
        w.section_extra["mesh"] = mx
    problems = _biome_connectivity(w)
    if w.frozen:                                         # a finalized world must still match what was finalized
        from core.pipeline import verify_frozen
        problems += verify_frozen(w)
    if problems:
        raise LoadError("invalid world file:\n  - " + "\n  - ".join(problems))
    return w


def load_world(path: str | Path) -> World:
    return world_from_dict(read_document(path))
