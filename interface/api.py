"""FastAPI layer between the engine and the interface (spec 13)."""
from __future__ import annotations

import html
import json
import threading
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import Body, FastAPI, HTTPException, Query
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from core import derived
from core.config import ConfigError, Settings, STAGES, load_settings
from core.narrative.stage import NARRATIVE_STAGES, refresh_narrative_stale, run_narrative
from core.pipeline import FrozenWorldError, Pipeline, finalize_world, generate_world
from geometry.anchors import make_anchors
from interface import inspector
from persistence.loader import LoadError, load_world
from persistence.serializer import save_world, world_to_dict

STATIC = Path(__file__).resolve().parent / "static"


class Session:
    def __init__(self, settings: Settings, saves_dir: Path):
        self.settings, self.saves_dir = settings, Path(saves_dir)
        self.world = None
        self.lock = threading.RLock()


def create_app(settings: Settings | None = None, saves_dir: str | Path | None = None) -> FastAPI:
    settings = settings or load_settings()
    saves = Path(saves_dir) if saves_dir else Path(__file__).resolve().parent.parent / "saves"
    saves.mkdir(parents=True, exist_ok=True)
    S = Session(settings, saves)
    app = FastAPI(title="Layered terrain generator", version="2.0")
    app.add_middleware(GZipMiddleware, minimum_size=2000)
    app.state.session = S

    def need_world():
        if S.world is None:
            raise HTTPException(409, "no world yet: POST /api/generate first")
        return S.world

    def jsonable(o):
        return json.loads(json.dumps(o, default=lambda x: x.item() if hasattr(x, "item") else str(x)))

    @app.exception_handler(ConfigError)
    async def _cfg(_, exc: ConfigError):
        return JSONResponse({"detail": "invalid configuration", "problems": exc.problems}, status_code=422)

    @app.get("/api/scenarios")
    def scenarios():
        return {"presets": S.settings.rules["scenarios"], "limits": S.settings.rules["limits"], "stages": STAGES,
                "layers": inspector.LAYERS}

    @app.post("/api/generate")
    def generate(body: dict = Body(default={})):
        with S.lock:
            try:
                world, report = generate_world(S.settings, body.get("scenario", "japan_like"), int(body.get("seed", 1)),
                                               body.get("name"), body.get("anchors"), territories=body.get("territories"))
            except (ValueError, ConfigError) as exc:
                if isinstance(exc, ConfigError):
                    raise
                raise HTTPException(422, str(exc))
            S.world = world
            return jsonable({"world": inspector.world_summary(world), "report": _light(report)})

    @app.post("/api/regenerate")
    def regenerate(body: dict = Body(default={})):
        with S.lock:
            w = need_world()
            if w.frozen:
                raise HTTPException(409, "this world is finalized: its geography can no longer be regenerated, only narrative content can be added")
            if body.get("territories") is not None:
                from core.config import STAGES
                if STAGES.index(body.get("from_stage", "territory")) > STAGES.index("territory"):
                    raise HTTPException(422, "the number of territories only applies when regenerating from 'territory' or an earlier stage")
                try:
                    w.scenario = S.settings.scenario({**w.scenario, "territories": int(body["territories"])})
                except (ConfigError, ValueError, TypeError) as exc:
                    raise HTTPException(422, "; ".join(getattr(exc, "problems", [str(exc)])))
            try:
                report = Pipeline(w).run(body.get("from_stage", "territory"), body.get("to_stage"),
                                         body.get("seed_overrides"), body.get("locks"))
            except FrozenWorldError as exc:
                raise HTTPException(409, str(exc))
            except ValueError as exc:
                raise HTTPException(422, str(exc))
            return jsonable({"world": inspector.world_summary(w), "report": _light(report)})

    @app.post("/api/finalize")
    def finalize(body: dict = Body(default={})):
        """Makes the deterministic part final. Irreversible: narrative layers can only be added from here on."""
        with S.lock:
            w = need_world()
            if body.get("confirm") is not True:
                raise HTTPException(422, "finalizing is irreversible: send {\"confirm\": true}")
            try:
                finalize_world(w)
            except ValueError as exc:
                raise HTTPException(422, str(exc))
            return jsonable({"world": inspector.world_summary(w)})

    @app.post("/api/narrative/{stage}")
    def narrative(stage: str, body: dict = Body(default={})):
        with S.lock:
            w = need_world()
            if stage not in NARRATIVE_STAGES:
                raise HTTPException(404, f"unknown narrative stage '{stage}'")
            if not w.frozen:
                raise HTTPException(409, "finalize the world first (POST /api/finalize)")
            try:
                report = run_narrative(w, stage, body.get("seed"), body.get("tags"))
            except ValueError as exc:
                raise HTTPException(422, str(exc))
            return jsonable({"world": inspector.world_summary(w), "report": report})

    @app.get("/api/context")
    def world_context():
        return Response(json.dumps(derived.world_context(need_world()), sort_keys=True, ensure_ascii=False), media_type="application/json")

    @app.get("/api/relations")
    def relations():
        return Response(json.dumps(derived.relations(need_world()), sort_keys=True, ensure_ascii=False), media_type="application/json")

    @app.get("/api/world")
    def world():
        w = need_world()
        return jsonable(inspector.world_summary(w))

    @app.get("/api/mesh")
    def mesh():
        return inspector.mesh_payload(need_world())

    @app.get("/api/layers/{name}")
    def layer(name: str):
        w = need_world()
        try:
            return jsonable(inspector.layer_payload(w, name))
        except KeyError:
            raise HTTPException(404, f"unknown layer '{name}' or the stage that writes it has not run")

    @app.get("/api/entities")
    def entities():
        return inspector.list_entities(need_world())

    @app.get("/api/entities/{entity_id}")
    def entity(entity_id: str):
        w = need_world()
        try:
            return jsonable(inspector.get_entity(w, entity_id))
        except (KeyError, ValueError):
            raise HTTPException(404, f"unknown entity '{entity_id}'")

    @app.get("/api/entities/{entity_id}/context")
    def context(entity_id: str):
        w = need_world()
        try:
            return Response(derived.context_json(w, entity_id), media_type="application/json")
        except (KeyError, ValueError):
            raise HTTPException(404, f"unknown entity '{entity_id}'")

    @app.patch("/api/entities/{entity_id}")
    def patch(entity_id: str, body: dict = Body(...)):
        with S.lock:
            w = need_world()
            try:
                return jsonable(inspector.patch_entity(w, entity_id, body))
            except KeyError:
                raise HTTPException(404, f"unknown entity '{entity_id}'")
            except inspector.EditError as exc:
                raise HTTPException(422, str(exc))

    def save_path(name: str) -> Path:
        if not inspector.SAVE_NAME.match(name or ""):
            raise HTTPException(400, "invalid save name (letters, digits, '_' and '-' only)")
        p = (S.saves_dir / f"{name}.json.gz").resolve()
        if S.saves_dir.resolve() not in p.parents:
            raise HTTPException(400, "invalid save name")
        return p

    @app.post("/api/save")
    def save(body: dict = Body(...)):
        with S.lock:
            w = need_world()
            p = save_path(str(body.get("name", w.name)))
            save_world(w, p)
            return {"saved": p.name}

    @app.get("/api/saves")
    def saves_list():
        return sorted(p.name[:-8] for p in S.saves_dir.glob("*.json.gz"))

    @app.post("/api/load")
    def load(body: dict = Body(...)):
        with S.lock:
            p = save_path(str(body.get("name", "")))
            if not p.exists():
                raise HTTPException(404, "no such save")
            try:
                S.world = load_world(p)
            except LoadError as exc:
                raise HTTPException(422, str(exc))
            return jsonable({"world": inspector.world_summary(S.world)})

    @app.get("/api/export.json")
    def export_json():
        return Response(json.dumps(world_to_dict(need_world())), media_type="application/json")

    @app.get("/api/export.svg")
    def export_svg(layer: str = Query("biome")):
        return Response(_svg(need_world(), layer), media_type="image/svg+xml")

    if STATIC.exists():
        app.mount("/static", StaticFiles(directory=STATIC), name="static")

        @app.get("/")
        def index():
            return FileResponse(STATIC / "index.html")
    return app


def _light(report: dict) -> dict:
    return jsonable_report(inspector._light_report(report))


def jsonable_report(o: Any):
    return json.loads(json.dumps(o, default=lambda x: x.item() if hasattr(x, "item") else str(x)))


def _svg(world, layer: str) -> str:
    """Static vector export: filled cells, rivers, territory borders (spec 13: SVG only for export)."""
    m, F = world.mesh, world.fields
    W, H = m.bounds
    land = F["land"]
    colors: list[str] = []
    pal = {r.metadata["index"]: r.properties.get("color", "#888888") for r in world.regions_of("biome")}
    rnd = np.random.default_rng(7)
    tcol: dict[int, str] = {}
    for i in range(m.n_cells):
        if not land[i]:
            colors.append("#17294d")
        elif F["lake"][i] >= 0:
            colors.append("#4a82c8")
        elif layer == "territory":
            t = int(F["territory"][i])
            tcol.setdefault(t, "#%02x%02x%02x" % tuple(int(x) for x in rnd.integers(90, 230, 3)))
            colors.append(tcol[t])
        elif layer == "relief":
            t = min(max(F["elevation_m"][i] / 2500, 0), 1)
            colors.append("#%02x%02x%02x" % (int(80 + 160 * t), int(160 + 40 * (1 - t)), int(80 + 140 * t)))
        else:
            colors.append(pal.get(int(F["biome"][i]), "#888888"))
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W:g} {H:g}" width="{W:g}" height="{H:g}">',
             f'<title>{html.escape(world.name)}</title>', f'<rect width="{W:g}" height="{H:g}" fill="#17294d"/>']
    for i, ring in enumerate(m.cells):
        pts = " ".join(f"{m.vertices[v][0]:.1f},{m.vertices[v][1]:.1f}" for v in ring)
        parts.append(f'<polygon points="{pts}" fill="{colors[i]}" stroke="{colors[i]}" stroke-width="0.4"/>')
    for f in world.features.values():
        for e, o in zip(f.properties["edges"], f.properties["order"]):
            a, b = m.edges[e, 0], m.edges[e, 1]
            parts.append(f'<line x1="{m.vertices[a][0]:.1f}" y1="{m.vertices[a][1]:.1f}" x2="{m.vertices[b][0]:.1f}" '
                         f'y2="{m.vertices[b][1]:.1f}" stroke="#2f5fb0" stroke-width="{0.8 + 0.6 * o:.1f}" stroke-linecap="round"/>')
    if "territory" in F:
        lab = F["territory"]
        for v0, v1, a, b in m.edges.tolist():
            if a >= 0 and b >= 0 and land[a] and land[b] and lab[a] != lab[b]:
                parts.append(f'<line x1="{m.vertices[v0][0]:.1f}" y1="{m.vertices[v0][1]:.1f}" x2="{m.vertices[v1][0]:.1f}" '
                             f'y2="{m.vertices[v1][1]:.1f}" stroke="#101b33" stroke-width="1.6"/>')
    for rt in world.routes.values():
        if rt.subtype == "sea_route":                      # sea routes are data, not map content
            continue
        pts = " ".join(f"{m.centroids[c][0]:.1f},{m.centroids[c][1]:.1f}" for c in rt.properties["cells"])
        style = {"trade_road": 'stroke="#5a3012" stroke-width="2"', "road": 'stroke="#8a6a44" stroke-width="1"',
                 "sea_route": 'stroke="#2a6fb5" stroke-width="1" stroke-dasharray="4 3"'}[rt.subtype]
        parts.append(f'<polyline points="{pts}" fill="none" {style} stroke-linejoin="round" opacity="0.9"/>')
    for p in world.points.values():
        x, y = p.properties["position"]
        titles = {t["title"] for t in p.properties["titles"]}
        fill = "#d4a017" if "territory_capital" in titles else "#b8bcc4" if "region_center" in titles else "#8b5a2b"
        sz = {"metropolis": 4.4, "city": 3.6, "town": 3.2}[p.subtype]
        stroke = 'stroke="#2b1b0a" stroke-width="1"'
        if p.subtype == "metropolis":
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{sz}" fill="{fill}" {stroke}/>')
        elif p.subtype == "city":
            parts.append(f'<rect x="{x - sz:.1f}" y="{y - sz:.1f}" width="{2 * sz}" height="{2 * sz}" fill="{fill}" {stroke}/>')
        else:
            parts.append(f'<polygon points="{x:.1f},{y - sz * 1.2:.1f} {x + sz * 1.1:.1f},{y + sz * .9:.1f} {x - sz * 1.1:.1f},{y + sz * .9:.1f}" fill="{fill}" {stroke}/>')
    parts.append("</svg>")
    return "\n".join(parts)
