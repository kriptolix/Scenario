"""The World aggregate (spec 8.1): everything a save file holds."""
from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from core.config import STAGES, Settings
from models.field import FIELD_SPECS
from models.mesh import Mesh
from models.region import Anchor, Entity, Feature, Region

SCHEMA_VERSION = 2


@dataclass
class StageRecord:
    name: str
    seed: int = 0
    input_hash: str = ""
    output_hash: str = ""
    status: str = "pending"          # pending | done | stale | failed
    report: dict[str, Any] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = {"name": self.name, "seed": self.seed, "input_hash": self.input_hash,
             "output_hash": self.output_hash, "status": self.status, "report": self.report}
        d.update(self.extra)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "StageRecord":
        known = ("name", "seed", "input_hash", "output_hash", "status", "report")
        return cls(name=d["name"], seed=d.get("seed", 0), input_hash=d.get("input_hash", ""),
                   output_hash=d.get("output_hash", ""), status=d.get("status", "pending"),
                   report=dict(d.get("report", {})), extra={k: v for k, v in d.items() if k not in known})


@dataclass
class World:
    id: str
    name: str
    seed: int
    scenario: dict
    settings: Settings
    schema_version: int = SCHEMA_VERSION
    stages: dict[str, StageRecord] = field(default_factory=dict)
    mesh: Mesh | None = None
    fields: dict[str, np.ndarray] = field(default_factory=dict)
    field_enums: dict[str, list[str]] = field(default_factory=dict)
    regions: dict[str, Region] = field(default_factory=dict)         # biomes, lakes, territories by id
    features: dict[str, Feature] = field(default_factory=dict)       # rivers by id
    points: dict[str, Entity] = field(default_factory=dict)          # settlements by id
    routes: dict[str, Entity] = field(default_factory=dict)          # roads and sea lanes by id
    anchors: list[Anchor] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)              # unknown top-level data survives
    section_extra: dict[str, Any] = field(default_factory=dict)      # unknown keys of known sections
    seed_overrides: dict[str, int] = field(default_factory=dict)
    version: int = 0                                                 # bumps on every mutation (cache key)
    frozen: bool = False                                             # the deterministic part is final: only narrative content may change
    frozen_info: dict[str, Any] = field(default_factory=dict)
    narrative_stages: dict[str, StageRecord] = field(default_factory=dict)

    @classmethod
    def new(cls, settings: Settings, scenario: dict, seed: int, name: str | None = None) -> "World":
        w = cls(id="world_" + uuid.uuid4().hex[:8], name=name or scenario.get("name", "world"), seed=int(seed),
                scenario=scenario, settings=settings)
        w.stages = {s: StageRecord(s) for s in STAGES}
        w.metadata = {"created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "libraries": _library_versions()}
        return w

    # ---- convenience --------------------------------------------------------
    def touch(self):
        self.version += 1

    def f(self, name: str) -> np.ndarray:
        return self.fields[name]

    def regions_of(self, type_: str, subtype: str | None = None) -> list[Region]:
        return [r for r in self.regions.values()
                if r.type == type_ and (subtype is None or r.subtype == subtype)]

    def territories(self, level: str | None = None) -> list[Region]:
        """Territories (kingdom, clan, gang turf...: the generator does not care). `level` is accepted for old callers."""
        return sorted(self.regions_of("territory"), key=lambda r: r.id)

    def natural_regions(self) -> list[Region]:
        return sorted(self.regions_of("region"), key=lambda r: r.id)

    def clear_stage_outputs(self, stage: str):
        from models.field import LAYER_FIELDS
        for name in LAYER_FIELDS.get(stage, []):
            self.fields.pop(name, None)
            self.field_enums.pop(name, None)
        kinds = {"hydrology": ("lake",), "biome": ("biome",), "region": ("region",), "territory": ("territory",)}.get(stage, ())
        if stage == "settlement":
            self.points.clear()
        if stage == "routes":
            self.routes.clear()
        for rid in [k for k, r in self.regions.items() if r.type in kinds]:
            del self.regions[rid]
        if stage == "hydrology":
            self.features.clear()
        if stage == "mesh":
            self.mesh = None


def _library_versions() -> dict:
    import scipy
    import shapely
    out = {"numpy": np.__version__, "scipy": scipy.__version__, "shapely": shapely.__version__}
    import sys
    out["python"] = sys.version.split()[0]
    return out


def known_fields() -> set[str]:
    return set(FIELD_SPECS)
