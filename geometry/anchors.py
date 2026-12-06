"""Resolve anchor locations to mesh cells (spec 10.8)."""
from __future__ import annotations

import numpy as np

from models.region import Anchor


def resolve_cells(world, location: dict) -> np.ndarray:
    """A location is {"cell": i} | {"x":, "y":[, "radius_cells":]} | {"region": id}."""
    mesh = world.mesh
    if "cell" in location:
        return np.array([int(location["cell"])], dtype=np.int64)
    if "region" in location:
        rid = location["region"]
        reg = world.regions.get(rid)
        if reg is None:
            return np.zeros(0, dtype=np.int64)
        from core.derived import region_cells
        return region_cells(world, reg)
    if "x" in location and "y" in location:
        pt = np.array([float(location["x"]), float(location["y"])])
        d = np.hypot(*(mesh.centroids - pt).T)
        rad = float(location.get("radius_cells", 0)) * mesh.spacing
        if rad <= 0:
            return np.array([int(d.argmin())], dtype=np.int64)
        sel = np.nonzero(d <= rad)[0]
        return sel if len(sel) else np.array([int(d.argmin())], dtype=np.int64)
    return np.zeros(0, dtype=np.int64)


def anchors_of(world, kind: str) -> list[Anchor]:
    return [a for a in world.anchors if a.properties.get("kind") == kind]


def is_hard(anchor: Anchor) -> bool:
    return anchor.properties.get("strength", "soft") == "hard"


def validate_anchor(a: dict) -> list[str]:
    P = []
    if a.get("kind") not in ("landmass_shape", "range_at", "capital_at"):
        P.append(f"unsupported anchor kind '{a.get('kind')}' (phase 1: landmass_shape, range_at, capital_at)")
    if a.get("strength", "soft") not in ("soft", "hard"):
        P.append("anchor strength must be 'soft' or 'hard'")
    if not isinstance(a.get("location"), dict) or not a["location"]:
        P.append("anchor needs a location ({cell} | {x, y} | {region})")
    return P


def make_anchors(specs: list[dict]) -> list[Anchor]:
    out = []
    for i, s in enumerate(specs or []):
        problems = validate_anchor(s)
        if problems:
            raise ValueError("; ".join(problems))
        out.append(Anchor(id=s.get("id", f"anchor_{i + 1:02d}"), type="anchor", subtype=s["kind"],
                          properties={"kind": s["kind"], "location": s["location"],
                                      "strength": s.get("strength", "soft"), "params": s.get("params", {})},
                          metadata={}))
    return out
