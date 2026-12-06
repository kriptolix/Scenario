"""World -> JSON (spec 14). Mesh stored in full; categorical arrays run-length encoded; floats quantized."""
from __future__ import annotations

import gzip
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from models.field import FIELD_SPECS
from models.world import SCHEMA_VERSION, World

WORLD_KEYS = ("id", "name", "seed", "scenario", "metadata", "seed_overrides", "frozen", "frozen_info")
TOP_KEYS = ("schema_version", "world", "settings", "stages", "mesh", "fields", "regions", "features", "anchors", "points", "routes", "narrative_stages")
MESH_KEYS = ("bounds", "sites", "vertices", "cells", "edges", "params")
FIELD_KEYS = ("dtype", "kind", "encoding", "scale", "enum", "length", "data")


def _native(o: Any):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"cannot serialize {type(o).__name__}")


def rle_encode(arr: np.ndarray) -> list:
    a = np.asarray(arr).reshape(-1)
    if not len(a):
        return []
    change = np.nonzero(a[1:] != a[:-1])[0] + 1
    starts = np.concatenate([[0], change])
    counts = np.diff(np.concatenate([starts, [len(a)]]))
    vals = a[starts]
    out: list = []
    for v, c in zip(vals.tolist(), counts.tolist()):
        out.extend([v, c])
    return out


def rle_decode(data: list, dtype) -> np.ndarray:
    if not data:
        return np.zeros(0, dtype=dtype)
    vals = np.array(data[0::2])
    counts = np.array(data[1::2], dtype=np.int64)
    return np.repeat(vals, counts).astype(dtype)


def encode_field(name: str, arr: np.ndarray, enum: list[str] | None, extra: dict | None) -> dict:
    spec = FIELD_SPECS.get(name)
    a = np.asarray(arr)
    d: dict[str, Any] = {"length": int(len(a))}
    if spec is not None and spec.kind == "float":
        scale = spec.scale
        q = np.round(a / scale).astype(np.int64)
        d.update(dtype="float64", kind="float", encoding="quantized", scale=scale, data=q.tolist())
    elif a.dtype.kind == "f":                      # unknown float array: keep every bit
        d.update(dtype=str(a.dtype), kind="float", encoding="raw", data=a.tolist())
    else:
        kind = "bool" if a.dtype == bool else ("enum" if enum else "int")
        d.update(dtype=str(a.dtype), kind=kind, encoding="rle", data=rle_encode(a.astype(np.int64) if a.dtype == bool else a))
    if enum:
        d["enum"] = list(enum)
    d.update(extra or {})
    return d


def decode_field(d: dict) -> tuple[np.ndarray, list[str] | None]:
    enc = d["encoding"]
    if enc == "quantized":
        arr = np.array(d["data"], dtype=np.int64).astype(np.float64) * d["scale"]
    elif enc == "raw":
        arr = np.array(d["data"], dtype=d.get("dtype", "float64"))
    elif enc == "rle":
        dt = d.get("dtype", "int64")
        arr = rle_decode(d["data"], np.int64).astype(bool if dt == "bool" else dt)
    else:
        raise ValueError(f"unknown field encoding '{enc}'")
    return arr, d.get("enum")


def world_to_dict(world: World) -> dict:
    sx = world.section_extra
    wsec = {"id": world.id, "name": world.name, "seed": world.seed, "scenario": world.scenario,
            "metadata": world.metadata, "seed_overrides": world.seed_overrides,
            "frozen": world.frozen, "frozen_info": world.frozen_info}
    wsec.update(sx.get("world", {}))
    mesh = world.mesh.to_dict() if world.mesh is not None else None
    if mesh is not None:
        mesh.update(sx.get("mesh", {}))
    fields = {}
    for name in sorted(world.fields):
        fields[name] = encode_field(name, world.fields[name], world.field_enums.get(name), sx.get(f"field:{name}"))
    doc = {"schema_version": world.schema_version, "world": wsec, "settings": world.settings.snapshot(),
           "stages": {k: v.to_dict() for k, v in world.stages.items()}, "mesh": mesh, "fields": fields,
           "regions": {k: v.to_dict() for k, v in sorted(world.regions.items())},
           "features": {k: v.to_dict() for k, v in sorted(world.features.items())},
           "points": {k: v.to_dict() for k, v in sorted(world.points.items())},
           "routes": {k: v.to_dict() for k, v in sorted(world.routes.items())},
           "anchors": [a.to_dict() for a in world.anchors],
           "narrative_stages": {k: v.to_dict() for k, v in world.narrative_stages.items()}}
    doc.update(world.extra)
    return json.loads(json.dumps(doc, default=_native))       # plain JSON types only


def dumps(doc: dict) -> bytes:
    return json.dumps(doc, default=_native, separators=(",", ":")).encode("utf-8")


def save_world(world: World, path: str | Path, compress: bool | None = None) -> Path:
    """Atomic write: temp file in the same directory, then rename."""
    path = Path(path)
    if compress is None:
        compress = path.suffix == ".gz"
    payload = dumps(world_to_dict(world))
    if compress:
        payload = gzip.compress(payload, compresslevel=6, mtime=0)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    return path
