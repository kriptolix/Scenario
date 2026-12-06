"""Entity contract shared by every future category: id, type, subtype, properties, metadata (spec 5, 8.4)."""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Entity:
    id: str
    type: str
    subtype: str
    properties: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)      # unknown keys are preserved
    narrative: dict[str, Any] = field(default_factory=dict)  # generated and user-written story content; never part of the deterministic hashes

    KNOWN = ("id", "type", "subtype", "properties", "metadata", "narrative")

    def to_dict(self, include_narrative: bool = True) -> dict:
        d = {"id": self.id, "type": self.type, "subtype": self.subtype,
             "properties": copy.deepcopy(self.properties), "metadata": copy.deepcopy(self.metadata)}
        if include_narrative:
            d["narrative"] = copy.deepcopy(self.narrative)
        d.update(copy.deepcopy(self.extra))
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Entity":
        extra = {k: v for k, v in d.items() if k not in cls.KNOWN}
        return cls(id=d["id"], type=d["type"], subtype=d["subtype"], properties=dict(d.get("properties", {})),
                   metadata=dict(d.get("metadata", {})), extra=extra, narrative=dict(d.get("narrative", {})))


@dataclass
class Region(Entity):
    """A connected set of cells. Membership lives in the field arrays, not here."""
    parent_id: str | None = None

    KNOWN = Entity.KNOWN + ("parent_id",)

    def to_dict(self, include_narrative: bool = True) -> dict:
        d = super().to_dict(include_narrative)
        d["parent_id"] = self.parent_id
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Region":
        extra = {k: v for k, v in d.items() if k not in cls.KNOWN}
        return cls(id=d["id"], type=d["type"], subtype=d["subtype"], properties=dict(d.get("properties", {})),
                   metadata=dict(d.get("metadata", {})), extra=extra, parent_id=d.get("parent_id"),
                   narrative=dict(d.get("narrative", {})))


@dataclass
class Feature(Entity):
    """Linear or point object over the mesh (rivers)."""


@dataclass
class Anchor(Entity):
    """Narrative constraint (spec 10.8). properties: kind, location, strength, params."""
