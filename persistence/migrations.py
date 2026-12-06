"""Versioned schema migrations. Each migration upgrades a document by exactly one version."""
from __future__ import annotations

from typing import Callable

from models.world import SCHEMA_VERSION

MIGRATIONS: dict[int, Callable[[dict], dict]] = {}


class SchemaError(ValueError):
    pass


def register(from_version: int):
    def deco(fn):
        MIGRATIONS[from_version] = fn
        return fn
    return deco


def migrate(doc: dict, current: int | None = None) -> dict:
    """Chain migrations one version at a time; reject files written by a newer program."""
    current = SCHEMA_VERSION if current is None else current
    v = doc.get("schema_version")
    if not isinstance(v, int) or v < 1:
        raise SchemaError(f"invalid schema_version {v!r}")
    if v > current:
        raise SchemaError(f"this file uses schema version {v}, newer than the supported version {current}; "
                          "update the program to open it")
    while v < current:
        if v not in MIGRATIONS:
            raise SchemaError(f"no migration from schema version {v}")
        doc = MIGRATIONS[v](doc)
        v += 1
        doc["schema_version"] = v
    return doc


@register(1)
def _v1_to_v2(doc: dict) -> dict:
    """v2 adds narrative content on entities (`narrative`), the finalized flag and the narrative tables in the settings snapshot.
    The empty culture/history/notable_places placeholders move out of the deterministic properties."""
    from core.config import DATA_DIR, load_narrative_files
    doc = dict(doc)
    doc["world"] = {**doc["world"], "frozen": False, "frozen_info": {}}
    for section in ("regions", "features", "points", "routes"):
        for ent in (doc.get(section) or {}).values():
            ent.setdefault("narrative", {})
            for k in ("culture", "history", "notable_places"):
                if ent.get("properties", {}).get(k) in ({}, [], None):
                    ent["properties"].pop(k, None)
    settings = dict(doc["settings"])
    settings.setdefault("narrative", load_narrative_files(DATA_DIR))
    doc["settings"] = settings
    doc.setdefault("narrative_stages", {})
    return doc
