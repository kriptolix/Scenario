"""Narrative stages: they only add fields to entities that already exist (`entity.narrative`), after the world is finalized."""
from __future__ import annotations

import hashlib
import json
import time

import numpy as np

from core.narrative.names import generate_names
from core.random_engine import stage_rng, stage_seed_int
from models.world import StageRecord

NARRATIVE_STAGES = ("names",)


def _all_entities(world):
    yield from world.regions.values()
    yield from world.points.values()
    yield from world.routes.values()


def narrative_output_hash(world, field: str) -> str:
    h = hashlib.sha256()
    for e in sorted(_all_entities(world), key=lambda e: e.id):
        if field in e.narrative:
            h.update(e.id.encode() + json.dumps(e.narrative[field], sort_keys=True).encode())
    return h.hexdigest()[:20]


def narrative_input_hash(world, stage: str, tags: dict | None) -> str:
    S = world.settings
    blob = json.dumps({"frozen": world.frozen_info.get("deterministic_hash"), "stage": stage, "tags": tags or {},
                       "rules": S.narrative_rules, "origins": S.name_origins,
                       "seed": stage_seed_int(world.seed, "narrative:" + stage, world.seed_overrides.get("narrative:" + stage))},
                      sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:20]


def run_narrative(world, stage: str = "names", seed_override: int | None = None, tags: dict | None = None) -> dict:
    """Generate (or regenerate) one narrative layer. Fields marked `_locked` and every user-written `name` are kept."""
    if stage not in NARRATIVE_STAGES:
        raise ValueError(f"unknown narrative stage '{stage}' (known: {', '.join(NARRATIVE_STAGES)})")
    if not world.frozen:
        raise ValueError("finalize the world first: narrative content is attached to a geography that can no longer change")
    if seed_override is not None:
        world.seed_overrides["narrative:" + stage] = int(seed_override)
    rng = stage_rng(world.seed, "narrative:" + stage, world.seed_overrides.get("narrative:" + stage))
    t0 = time.perf_counter()
    report = generate_names(world, rng, tags)
    rec = world.narrative_stages.setdefault(stage, StageRecord("narrative:" + stage))
    rec.seed = stage_seed_int(world.seed, "narrative:" + stage, world.seed_overrides.get("narrative:" + stage))
    rec.input_hash = narrative_input_hash(world, stage, tags)
    rec.output_hash = narrative_output_hash(world, "name_origin")
    rec.status = "done"
    report["seconds"] = round(time.perf_counter() - t0, 3)
    rec.report = report
    rec.extra["tags"] = tags or {}
    world.touch()
    return report


def refresh_narrative_stale(world) -> list[str]:
    stale = []
    for name, rec in world.narrative_stages.items():
        stage = name.split(":", 1)[-1]
        if rec.status == "done" and rec.input_hash != narrative_input_hash(world, stage, rec.extra.get("tags")):
            rec.status = "stale"
        if rec.status == "stale":
            stale.append(name)
    return stale
