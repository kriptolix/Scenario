"""Stage pipeline with partial regeneration, input hashing, locks and stale detection (spec 7)."""
from __future__ import annotations

import hashlib
import json
import time
from typing import Any

import numpy as np

from core.config import STAGES, Settings
from core.random_engine import stage_rng, stage_seed_int
from models.field import LAYER_FIELDS
from models.world import StageRecord, World


# ---------------------------------------------------------------- stage registry
def _mesh_stage(world: World, rng, ctx) -> dict:
    from core.mesh.generator import generate_mesh
    sc = world.scenario
    target = int(round(sc["land_cells"] / sc["land_fraction"]))
    world.mesh = generate_mesh(target, world.settings.rules, rng)
    world.mesh.set_scale(sc["land_km2"] / sc["land_cells"])
    return {"cells": world.mesh.n_cells, "target": target, "vertices": world.mesh.n_vertices,
            "edges": int(len(world.mesh.edges)), "km_per_unit": world.mesh.km_per_unit,
            "km2_per_cell": sc["land_km2"] / sc["land_cells"]}


def stage_functions() -> dict[str, Any]:
    from core.layers import biome, climate, hydrology, landmass, relief, region, resources, routes, settlement, territory
    return {"mesh": _mesh_stage, "landmass": landmass.run, "relief": relief.run, "climate": climate.run,
            "hydrology": hydrology.run, "biome": biome.run, "resources": resources.run, "region": region.run, "territory": territory.run,
            "settlement": settlement.run, "routes": routes.run}


CONFIG_SECTIONS = {
    "mesh": ("mesh",), "landmass": ("landmass", "mesh"), "relief": ("relief",), "climate": ("climate",),
    "hydrology": ("hydrology",), "biome": ("biome", "solver"), "resources": ("resources",), "region": ("region",),
    "territory": ("territory", "solver"), "settlement": ("settlement",), "routes": ("routes",),
}
USES_ANCHORS = {"landmass", "relief", "territory", "settlement"}
SCENARIO_KEYS = {"mesh": ("land_km2", "land_cells", "land_fraction"), "landmass": None, "relief": None,
                 "climate": None, "hydrology": None, "biome": None, "territory": None}


def _h(*parts: Any) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:20]


def output_hash(world: World, stage: str) -> str:
    """Stable digest of everything a stage wrote."""
    h = hashlib.sha256()
    if stage == "mesh":
        m = world.mesh
        if m is None:
            return ""
        for arr in (m.sites, m.vertices, m.edges, np.concatenate(m.cells) if m.cells else np.zeros(0)):
            h.update(np.ascontiguousarray(arr).tobytes())
        return h.hexdigest()[:20]
    for name in sorted(LAYER_FIELDS.get(stage, [])):
        if name in world.fields:
            a = np.ascontiguousarray(world.fields[name])
            h.update(name.encode() + str(a.dtype).encode() + a.tobytes())
    kinds = {"hydrology": ("lake",), "biome": ("biome",), "region": ("region",), "territory": ("territory",)}.get(stage, ())
    for rid in sorted(world.regions):
        r = world.regions[rid]
        if r.type in kinds:
            h.update(json.dumps(r.to_dict(include_narrative=False), sort_keys=True, default=str).encode())
    if stage == "hydrology":
        for rid in sorted(world.features):
            h.update(json.dumps(world.features[rid].to_dict(include_narrative=False), sort_keys=True, default=str).encode())
    if stage == "settlement":
        for rid in sorted(world.points):
            h.update(json.dumps(world.points[rid].to_dict(include_narrative=False), sort_keys=True, default=str).encode())
    if stage == "routes":
        for rid in sorted(world.routes):
            h.update(json.dumps(world.routes[rid].to_dict(include_narrative=False), sort_keys=True, default=str).encode())
    return h.hexdigest()[:20]


def input_hash(world: World, stage: str) -> str:
    S = world.settings
    idx = STAGES.index(stage)
    upstream = [world.stages[s].output_hash for s in STAGES[:idx]]
    cfg = {sec: S.rules.get(sec) for sec in CONFIG_SECTIONS[stage]}
    if stage in ("biome", "territory", "resources", "settlement", "region", "routes"):
        cfg["biomes"] = S.biomes
    if stage == "biome":
        cfg["niches"] = S.niche_doc
        cfg["transitions"] = S.transitions
    if stage == "climate":
        cfg["biome_archetypes"] = sorted({b.get("climate_archetype") for b in S.biomes.values()})
    anchors = [a.to_dict() for a in world.anchors] if stage in USES_ANCHORS else []
    if stage == "mesh":
        scen = {k: world.scenario[k] for k in SCENARIO_KEYS["mesh"]}
    else:                                   # the territory count only concerns the territory stage (later stages follow through upstream hashes)
        scen = {k: v for k, v in world.scenario.items() if k != "territories"}
        if stage == "territory" and world.scenario.get("territories") is not None:
            scen["territories"] = world.scenario["territories"]
    seed = stage_seed_int(world.seed, stage, world.seed_overrides.get(stage))
    return _h(stage, seed, cfg, scen, anchors, upstream)


class FrozenWorldError(ValueError):
    """The deterministic part of a finalized world cannot change; only narrative content can be added."""


def deterministic_hash(world: World) -> str:
    """One digest over every deterministic stage output (narrative content is not part of it)."""
    return _h([output_hash(world, s) for s in STAGES])


def finalize_world(world: World) -> dict:
    """Make the deterministic part final. Requires every stage to be complete and fresh."""
    p = Pipeline(world)
    stale = p.refresh_stale()
    not_done = [s for s in STAGES if world.stages[s].status != "done"]
    if stale or not_done:
        raise ValueError(f"cannot finalize: stages not complete and fresh: {', '.join(sorted(set(stale) | set(not_done)))}")
    world.frozen = True
    world.frozen_info = {"deterministic_hash": deterministic_hash(world), "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    world.touch()
    return world.frozen_info


def verify_frozen(world: World) -> list[str]:
    """Problems that show the deterministic part of a finalized world was altered (empty when intact)."""
    if not world.frozen:
        return []
    problems = [f"stage '{s}' changed after the world was finalized" for s in STAGES if output_hash(world, s) != world.stages[s].output_hash]
    if not problems and deterministic_hash(world) != world.frozen_info.get("deterministic_hash"):
        problems.append("the deterministic hash no longer matches")
    return problems


class Pipeline:
    def __init__(self, world: World):
        self.world = world
        self.funcs = stage_functions()

    # ------------------------------------------------------------ public API
    def run(self, from_stage: str | None = None, to_stage: str | None = None,
            seed_overrides: dict[str, int] | None = None, locks: list[str] | None = None) -> dict:
        w = self.world
        if w.frozen:
            raise FrozenWorldError("this world is finalized: its geography can no longer be regenerated, only narrative content can be added")
        from_stage = from_stage or STAGES[0]
        to_stage = to_stage or STAGES[-1]
        for s in (from_stage, to_stage):
            if s not in STAGES:
                raise ValueError(f"unknown stage '{s}' (known: {', '.join(STAGES)})")
        i0, i1 = STAGES.index(from_stage), STAGES.index(to_stage)
        if i0 > i1:
            raise ValueError("from_stage must not come after to_stage")
        if seed_overrides:
            w.seed_overrides.update({k: int(v) for k, v in seed_overrides.items()})
        # every stage before the range must already be fresh: never silently reuse stale data
        self.refresh_stale()
        for s in STAGES[:i0]:
            if w.stages[s].status != "done":
                raise ValueError(f"cannot start at '{from_stage}': upstream stage '{s}' is {w.stages[s].status}")
        ctx: dict[str, Any] = {"anchors": [], "locks": list(locks or []), "lock_report": [], "timings": {},
                               "snapshot": self._snapshot_for_locks(locks or [], i0)}
        t_all = time.perf_counter()
        for s in STAGES[i0:i1 + 1]:
            self._run_stage(s, ctx)
        for s in STAGES[i1 + 1:]:                       # dependants of regenerated stages are stale
            if w.stages[s].status == "done":
                w.stages[s].status = "stale"
        w.touch()
        report = {"stages": {s: w.stages[s].report for s in STAGES}, "timings": ctx["timings"],
                  "locks": ctx["lock_report"], "anchors": ctx["anchors"],
                  "total_seconds": time.perf_counter() - t_all}
        w.metadata["last_run"] = {"from": from_stage, "to": to_stage, "locks": ctx["lock_report"],
                                  "anchors": ctx["anchors"], "total_seconds": report["total_seconds"]}
        return report

    def refresh_stale(self) -> list[str]:
        """Mark stages whose recorded input hash no longer matches their inputs."""
        w, stale = self.world, []
        for s in STAGES:
            rec = w.stages[s]
            if rec.status == "done" and rec.input_hash != input_hash(w, s):
                rec.status = "stale"
            if rec.status == "stale":
                stale.append(s)
        return stale

    # ------------------------------------------------------------ internals
    def _snapshot_for_locks(self, locks: list[str], i0: int) -> dict:
        """Remember what locked entities looked like before the stages that own them are regenerated."""
        w, snap = self.world, {}
        for lid in locks:
            reg = w.regions.get(lid) or w.features.get(lid) or w.points.get(lid) or w.routes.get(lid)
            if reg is None:
                snap[lid] = None
                continue
            snap[lid] = {"entity": reg.to_dict()}
            if reg.type == "biome" and "biome" in w.fields:
                idx = int(reg.metadata.get("index", -1))
                snap[lid]["cells"] = np.nonzero(w.fields["biome"] == idx)[0] if idx >= 0 else np.zeros(0, int)
            elif reg.type in ("territory", "region"):
                fld = reg.type
                idx = int(reg.metadata.get("index", -1))
                if fld in w.fields:
                    snap[lid]["cells"] = np.nonzero(w.fields[fld] == idx)[0]
                    snap[lid]["seat"] = reg.properties.get("seat")
        return snap

    def _run_stage(self, stage: str, ctx: dict) -> None:
        w = self.world
        rec = w.stages[stage]
        rec.status = "pending"
        w.clear_stage_outputs(stage)
        rng = stage_rng(w.seed, stage, w.seed_overrides.get(stage))
        rec.seed = stage_seed_int(w.seed, stage, w.seed_overrides.get(stage))
        ctx["stage"] = stage
        t0 = time.perf_counter()
        try:
            report = self.funcs[stage](w, rng, ctx) or {}
        except Exception:
            rec.status = "failed"
            raise
        dt = time.perf_counter() - t0
        ctx["timings"][stage] = dt
        report["seconds"] = round(dt, 4)
        rec.report = report
        rec.output_hash = output_hash(w, stage)
        rec.input_hash = input_hash(w, stage)
        rec.status = "done"


def generate_world(settings: Settings, scenario: str | dict | None = None, seed: int = 0, name: str | None = None,
                   anchors: list[dict] | None = None, to_stage: str | None = None, territories: int | None = None) -> tuple[World, dict]:
    from geometry.anchors import make_anchors
    sc = settings.scenario(scenario)
    if territories is not None:
        sc = settings.scenario({**sc, "territories": int(territories)})
    world = World.new(settings, sc, seed, name)
    world.anchors = make_anchors(anchors or [])
    report = Pipeline(world).run(to_stage=to_stage)
    return world, report
