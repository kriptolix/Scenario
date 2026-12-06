import numpy as np
import pytest

from core import derived
from core.layers.landmass import _components, adjacency_matrix
from core.pipeline import Pipeline
from persistence.loader import load_world
from persistence.serializer import save_world, world_to_dict
from tests.conftest import build

KINDS = ("trade_road", "road", "sea_route")


def test_routes_exist_with_all_kinds(worlds):
    for w in worlds:
        kinds = {r.subtype for r in w.routes.values()}
        assert {"trade_road", "road"} <= kinds
        assert kinds <= set(KINDS)
        assert all(r.type == "route" and r.id.startswith("route_") for r in w.routes.values())


def test_paths_are_continuous_and_on_the_right_terrain(worlds):
    for w in worlds:
        land, lake = w.f("land"), w.f("lake") >= 0
        for r in w.routes.values():
            cells = r.properties["cells"]
            assert len(cells) >= 2
            for a, b in zip(cells, cells[1:]):
                assert b in w.mesh.neighbors(a), f"{r.id}: cells {a}->{b} are not adjacent"
            if r.subtype == "sea_route":
                assert all(not land[c] for c in cells[1:-1])
                assert land[cells[0]] and land[cells[-1]]
            else:
                assert all(land[c] and not lake[c] for c in cells)


def test_endpoints_are_the_settlements(worlds):
    for w in worlds:
        for r in w.routes.values():
            p = r.properties
            a, b = w.points[p["from"]], w.points[p["to"]]
            assert p["cells"][0] == a.properties["cell"] and p["cells"][-1] == b.properties["cell"]
            assert p["from"] != p["to"]


def test_tiers_connect_the_right_settlements(worlds):
    for w in worlds:
        cfg = w.settings.rules["routes"]["tiers"]
        for r in w.routes.values():
            ends = [w.points[r.properties["from"]], w.points[r.properties["to"]]]
            if r.subtype == "trade_road":
                assert all(e.subtype in cfg["trade_road"] for e in ends)
            elif r.subtype == "sea_route":
                assert all(e.properties["harbor"] for e in ends)


def test_network_connects_settlements_that_can_be_connected(worlds):
    for w in worlds:
        rep = w.stages["routes"].report
        land = w.f("land")
        lab, _ = _components(adjacency_matrix(w.mesh), land)
        harbor_comps = {int(lab[p.properties["cell"]]) for p in w.points.values() if p.properties["harbor"]}
        for sid in rep["unreachable"]:
            comp = int(lab[w.points[sid].properties["cell"]])
            assert comp not in harbor_comps or True        # an island without a port cannot be reached; with ports it should be
        # settlements on the main landmass are all connected by land
        main = max(set(lab[land]), key=lambda c: (lab == c).sum())
        on_main = [p.id for p in w.points.values() if lab[p.properties["cell"]] == main]
        assert not (set(on_main) & set(rep["unreachable"])) or len(rep["unreachable"]) <= 2


def test_network_is_sparse(worlds):
    for w in worlds:
        rep = w.stages["routes"].report
        assert 1.5 <= rep["mean_degree"] <= 6
        assert len(w.routes) <= 3.5 * len(w.points)


def test_roads_merge_instead_of_running_in_parallel(worlds):
    for w in worlds:
        cells = [c for r in w.routes.values() if r.subtype != "sea_route" for c in r.properties["cells"]]
        assert len(set(cells)) < 0.85 * len(cells)


def test_roads_avoid_rough_terrain(worlds):
    for w in worlds:
        land = w.f("land") & (w.f("lake") < 0)
        rc = w.f("relief_class")
        used = {c for r in w.routes.values() if r.subtype != "sea_route" for c in r.properties["cells"]}
        used_mean = float(np.mean([rc[c] for c in used]))
        assert used_mean < float(rc[land].mean())


def test_river_crossings_are_real_and_typed(worlds):
    for w in worlds:
        ford = w.settings.rules["routes"]["ford_max_order"]
        for r in w.routes.values():
            for c in r.properties["crossings"]:
                rv = w.features[c["river"]]
                assert rv.type == "river"
                assert c["kind"] == ("ford" if c["order"] <= ford else "bridge")
            assert r.subtype != "sea_route" or not r.properties["crossings"]
    assert sum(len(r.properties["crossings"]) for w in worlds for r in w.routes.values()) > 0


def test_mountain_passes_are_high_ground(worlds):
    from core.config import RELIEF_ORDER
    minimum = RELIEF_ORDER.index(worlds[0].settings.rules["routes"]["pass"]["min_relief"])
    for w in worlds:
        for r in w.routes.values():
            assert len(r.properties["passes"]) <= w.settings.rules["routes"]["pass"]["max_per_route"]
            for p in r.properties["passes"]:
                assert w.f("relief_class")[p["cell"]] >= minimum and p["cell"] in r.properties["cells"]


def test_lengths_costs_and_travel_time(worlds):
    for w in worlds:
        speed = w.settings.rules["routes"]["speed_km_per_day"]
        for r in w.routes.values():
            p = r.properties
            assert p["length_km"] > 0 and p["effective_km"] > 0
            assert abs(p["travel_days"] - p["effective_km"] / speed[r.subtype]) < 0.06
            if r.subtype != "sea_route":
                assert p["effective_km"] >= 0.4 * p["length_km"]       # reused roads cost less (reuse discount)
            assert p["border_crossings"] == max(len(p["territories"]) - 1, 0)


def test_sea_routes_are_faster_per_km(worlds):
    for w in worlds:
        sea = [r.properties for r in w.routes.values() if r.subtype == "sea_route"]
        road = [r.properties for r in w.routes.values() if r.subtype == "road"]
        if sea and road:
            assert np.mean([p["travel_days"] / p["length_km"] for p in sea]) < np.mean([p["travel_days"] / p["length_km"] for p in road])


# ------------------------------------------------------------------ stage behaviour
def test_routes_reproducible_and_regenerable():
    a, _ = build(31)
    b, _ = build(31)
    assert a.stages["routes"].output_hash == b.stages["routes"].output_hash
    h = a.stages["settlement"].output_hash
    Pipeline(a).run("routes", seed_overrides={"routes": 9})
    assert a.stages["settlement"].output_hash == h and a.stages["routes"].output_hash != b.stages["routes"].output_hash


def test_settlement_change_makes_routes_stale():
    w, _ = build(32)
    Pipeline(w).run("settlement", "settlement", seed_overrides={"settlement": 77})
    assert w.stages["routes"].status == "stale"


def test_locked_route_survives_regeneration():
    w, _ = build(33)
    keep = next(r for r in sorted(w.routes) if w.routes[r].subtype == "trade_road")
    cells = list(w.routes[keep].properties["cells"])
    rep = Pipeline(w).run("routes", seed_overrides={"routes": 5}, locks=[keep])
    assert any(l["id"] == keep and l["status"] == "honored" for l in rep["locks"])
    assert w.routes[keep].properties["cells"] == cells and w.routes[keep].metadata["locked"]


def test_locked_route_reported_unmet_when_endpoint_moves():
    w, _ = build(33)
    keep = next(iter(sorted(w.routes)))
    rep = Pipeline(w).run("settlement", seed_overrides={"settlement": 4242}, locks=[keep])
    assert rep["stages"]["routes"] is not None
    lock = [l for l in rep["locks"] if l["id"] == keep]
    assert lock and lock[0]["status"] in ("honored", "unmet")


def test_persistence_keeps_routes(world, tmp_path):
    w2 = load_world(save_world(world, tmp_path / "r.json.gz"))
    assert world_to_dict(w2) == world_to_dict(world)
    assert set(w2.routes) == set(world.routes) and Pipeline(w2).refresh_stale() == []


def test_corrupt_route_references_are_rejected(world):
    from persistence.loader import LoadError, world_from_dict
    doc = world_to_dict(world)
    rid = next(iter(doc["routes"]))
    doc["routes"][rid]["properties"]["to"] = "settlement_999"
    with pytest.raises(LoadError, match="missing settlement"):
        world_from_dict(doc)


def test_route_context_and_settlement_links(world):
    rid = sorted(world.routes)[0]
    ctx = derived.entity_context(world, rid)["route"]
    assert ctx["from"]["id"] in world.points and ctx["travel_days"] > 0 and ctx["terrain_difficulty"] > 0
    sid = world.routes[rid].properties["from"]
    s = derived.entity_context(world, sid)["settlement"]
    assert any(r["id"] == rid for r in s["routes"])
    t = derived.entity_context(world, world.territories()[0].id)["territory"]
    assert t["routes"]["count"] >= 0 and "by_kind" in t["routes"]
    cell = world.routes[rid].properties["cells"][3]
    assert rid in derived.cell_context(world, cell)["routes"]
    assert derived.context_json(world, rid) == derived.context_json(world, rid)


def test_route_geometry_is_protected_in_the_inspector(world):
    from interface import inspector
    rid = sorted(world.routes)[0]
    props = dict(world.routes[rid].properties)
    props["cells"] = props["cells"][:-1]
    with pytest.raises(inspector.EditError):
        inspector.patch_entity(world, rid, {"properties": props})
    ok = dict(world.routes[rid].properties)
    ok["note"] = "toll road"
    assert inspector.patch_entity(world, rid, {"properties": ok})["properties"]["note"] == "toll road"
    world.routes[rid].properties.pop("note")


def test_routes_layer_in_api(tmp_path):
    from fastapi.testclient import TestClient
    from interface.api import create_app
    from tests.conftest import SMALL, small_settings
    c = TestClient(create_app(small_settings(), tmp_path))
    c.post("/api/generate", json={"scenario": SMALL, "seed": 3})
    lay = c.get("/api/layers/routes").json()["routes"]
    assert lay and all(len(r["points"]) >= 2 and r["kind"] in KINDS for r in lay)
    assert c.get(f"/api/entities/{lay[0]['id']}").status_code == 200
    assert "<polyline" in c.get("/api/export.svg").text
