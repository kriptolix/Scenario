import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from core import derived
from interface.api import create_app
from tests.conftest import SMALL, small_settings


# ------------------------------------------------------------------ derived
def test_context_is_deterministic(world):
    for eid in ("biome_000", world.territories()[0].id, "cell_100", "river_001"):
        assert derived.context_json(world, eid) == derived.context_json(world, eid)


def test_areas_partition_the_land(world):
    land = world.f("land").sum()
    for total in (sum(derived.region_derived(world, r)["area_cells"] for r in world.territories()),
                  sum(derived.region_derived(world, r)["area_cells"] for r in world.natural_regions())):
        assert total == land
    assert sum(derived.region_derived(world, r)["area_cells"] for r in world.regions_of("biome")) \
        + int((world.f("lake") >= 0).sum()) == land


def test_neighbor_relation_is_symmetric(world):
    territories = {r.id: derived.region_derived(world, r) for r in world.territories()}
    for rid, d in territories.items():
        for n in d["neighbors"]:
            back = {x["id"]: x["shared_km"] for x in territories[n["id"]]["neighbors"]}
            assert abs(back[rid] - n["shared_km"]) < 0.11
            assert set(n["kinds"]) <= {"river", "ridge", "biome_edge", "arbitrary"}
            assert abs(sum(n["kinds"].values()) - n["shared_km"]) < 0.3


def test_derived_fields_sane(world):
    d = derived.region_derived(world, world.territories()[0])
    assert 0 < d["compactness"] <= 1.05 and d["elongation"] >= 1
    assert d["position"] and d["anchor_point"] and d["perimeter_km"] > 0
    assert abs(sum(d["biome_composition"].values()) - 1) < 0.01
    ctx = derived.entity_context(world, world.territories()[0].id)
    assert ctx["territory"]["seat"]["cell"] == world.territories()[0].properties["seat"]


def test_cell_context_has_seasonality(world):
    c = int(np.nonzero(world.f("land"))[0][3])
    ctx = derived.cell_context(world, c)
    p = ctx["physical"]
    assert p["temp_coldest_month_c"] < p["temp_mean_c"] < p["temp_warmest_month_c"]
    assert ctx["land"] and "biome" in ctx and "description" in ctx["biome"]


# ------------------------------------------------------------------ api
@pytest.fixture()
def client(tmp_path):
    return TestClient(create_app(small_settings(), tmp_path))


@pytest.fixture()
def gen(client):
    r = client.post("/api/generate", json={"scenario": SMALL, "seed": 3})
    assert r.status_code == 200, r.text
    return client


def test_requires_a_world(client):
    assert client.get("/api/world").status_code == 409
    assert client.get("/api/mesh").status_code == 409


def test_generate_and_read_layers(gen):
    s = gen.get("/api/world").json()
    assert s["counts"]["territories"] >= 3 and all(v["status"] == "done" for v in s["stages"].values())
    m = gen.get("/api/mesh").json()
    n = len(m["cells"])
    for name in ("land", "relief", "temperature", "precipitation", "hydrology", "biome", "territory", "borders"):
        r = gen.get(f"/api/layers/{name}")
        assert r.status_code == 200, name
    assert len(gen.get("/api/layers/biome").json()["biome"]) == n
    assert gen.get("/api/layers/nope").status_code == 404
    assert gen.get("/api/export.svg").text.startswith("<svg")


def test_entities_context_and_edit(gen):
    ents = gen.get("/api/entities").json()
    territory = next(e for e in ents if e["subtype"] == "territory")["id"]
    e = gen.get(f"/api/entities/{territory}").json()
    assert "seat" in e["derived"]["territory"] and e["derived"]["territory"]["settlements"]["counts"]
    assert gen.get("/api/entities/cell_5").status_code == 200
    assert gen.get("/api/entities/ghost").status_code == 404
    ctx = gen.get(f"/api/entities/{territory}/context")
    assert json.loads(ctx.text)["id"] == territory
    ok = gen.patch(f"/api/entities/{territory}", json={"properties": {**e["properties"], "culture": {"name": "Aldeni"}}})
    assert ok.status_code == 200 and ok.json()["properties"]["culture"]["name"] == "Aldeni"
    for body in ({"id": "x"}, {"subtype": "other"}, {"properties": "str"}, {"properties": {"seat": 0}}, {"geometry": {}}):
        r = gen.patch(f"/api/entities/{territory}", json=body)
        assert r.status_code == 422, body
    riv = next(e for e in ents if e["type"] == "river")["id"]
    r = gen.get(f"/api/entities/{riv}").json()
    assert gen.patch(f"/api/entities/{riv}", json={"properties": {**r["properties"], "edges": [0]}}).status_code == 422


def test_save_load_and_path_traversal(gen):
    assert gen.post("/api/save", json={"name": "alpha"}).status_code == 200
    assert "alpha" in gen.get("/api/saves").json()
    before = gen.get("/api/world").json()
    gen.post("/api/generate", json={"scenario": SMALL, "seed": 99})
    r = gen.post("/api/load", json={"name": "alpha"})
    assert r.status_code == 200 and r.json()["world"]["id"] == before["id"]
    for name in ("../evil", "a/b", "", "x" * 200, "..\\x"):
        assert gen.post("/api/save", json={"name": name}).status_code == 400
        assert gen.post("/api/load", json={"name": name}).status_code in (400, 404)
    assert gen.post("/api/load", json={"name": "missing"}).status_code == 404


def test_regenerate_with_locks_and_errors(gen):
    territory = next(e for e in gen.get("/api/entities").json() if e["subtype"] == "territory")["id"]
    r = gen.post("/api/regenerate", json={"from_stage": "territory", "seed_overrides": {"territory": 7}, "locks": [territory]})
    assert r.status_code == 200 and any(l["id"] == territory for l in r.json()["report"]["locks"])
    assert gen.post("/api/regenerate", json={"from_stage": "bogus"}).status_code == 422
    assert gen.post("/api/generate", json={"scenario": "atlantis"}).status_code == 422
    r = gen.post("/api/generate", json={"scenario": {"base": "japan_like", "latitude": [60, 10]}})
    assert r.status_code == 422 and r.json()["problems"]


def test_static_interface_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "<canvas" in r.text
    assert client.get("/static/app.js").status_code == 200
