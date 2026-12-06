"""Biome definitions loaded from biomes.yaml."""
from __future__ import annotations

from core.config import Settings, localized


def biome_properties(settings: Settings, biome_id: str) -> dict:
    """Everything in biomes.yaml is copied to the region properties; unknown keys included."""
    raw = settings.biomes[biome_id]
    props = {k: v for k, v in raw.items() if k != "initial_weight"}
    props["biome_id"] = biome_id
    props["name_text"] = localized(raw.get("name", biome_id))
    props["prior"] = raw["initial_weight"]
    props.setdefault("properties", {})
    return props


def climate_archetypes(settings: Settings) -> list[str]:
    seen = []
    for b in settings.biomes.values():
        a = b.get("climate_archetype")
        if a and a not in seen:
            seen.append(a)
    return seen
