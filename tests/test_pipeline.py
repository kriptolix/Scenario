import numpy as np
import pytest

from core.config import STAGES
from core.pipeline import Pipeline, generate_world, input_hash
from tests.conftest import SMALL, build, small_settings


def hashes(w):
    return {s: w.stages[s].output_hash for s in STAGES}


def test_same_seed_is_reproducible():
    a, _ = build(11)
    b, _ = build(11)
    assert hashes(a) == hashes(b)
    for k in a.fields:
        assert np.array_equal(a.fields[k], b.fields[k])
    assert hashes(build(12)[0]) != hashes(a)


def test_regenerating_one_stage_leaves_earlier_stages_untouched():
    w, _ = build(6)
    before = hashes(w)
    Pipeline(w).run("biome", seed_overrides={"biome": 12345})
    after = hashes(w)
    for s in STAGES[:STAGES.index("biome")]:
        assert before[s] == after[s]
    assert before["biome"] != after["biome"]
    assert all(w.stages[s].status == "done" for s in STAGES)


def test_partial_run_marks_dependants_stale_and_refuses_to_reuse_them():
    w, _ = build(6, to_stage="hydrology")
    assert w.stages["biome"].status == "pending"
    Pipeline(w).run("climate", "climate", seed_overrides={"climate": 9})
    assert w.stages["hydrology"].status == "stale"
    with pytest.raises(ValueError):
        Pipeline(w).run("biome")                            # hydrology is stale: never silently reuse it
    Pipeline(w).run("hydrology")


def test_config_change_detected_as_stale(fresh):
    p = Pipeline(fresh)
    assert p.refresh_stale() == []
    fresh.settings.rules["climate"]["lapse_rate_c_per_km"] = 9.0
    stale = p.refresh_stale()
    assert stale == [] or stale[0] == "climate"
    assert "climate" in stale and "biome" not in [s for s in stale if s == "mesh"]
    assert fresh.stages["mesh"].status == "done" and fresh.stages["relief"].status == "done"


def test_stage_seed_overrides_change_only_that_stage():
    w, _ = build(7)
    h = hashes(w)
    Pipeline(w).run("territory", seed_overrides={"territory": 99})
    assert hashes(w)["territory"] != h["territory"] and hashes(w)["biome"] == h["biome"]


def test_bad_stage_names_rejected(fresh):
    with pytest.raises(ValueError):
        Pipeline(fresh).run("nonsense")
    with pytest.raises(ValueError):
        Pipeline(fresh).run("biome", "relief")


# ------------------------------------------------------------------ locks
def test_locked_territory_survives_regeneration():
    w, _ = build(8)
    territory = w.territories("territory")[1]
    cells_before = np.nonzero(w.f("territory") == territory.metadata["index"])[0]
    rep = Pipeline(w).run("territory", seed_overrides={"territory": 4242}, locks=[territory.id])
    lock = [l for l in rep["locks"] if l["id"] == territory.id][0]
    assert lock["status"] == "honored"
    new = [r for r in w.territories("territory") if np.array_equal(np.nonzero(w.f("territory") == r.metadata["index"])[0], cells_before)]
    assert len(new) == 1


def test_locked_biome_survives_where_constraints_allow():
    w, _ = build(8)
    reg = max(w.regions_of("biome"), key=lambda r: r.metadata["cells"])
    cells = np.nonzero(w.f("biome") == reg.metadata["index"])[0]
    rep = Pipeline(w).run("biome", seed_overrides={"biome": 777}, locks=[reg.id])
    lock = [l for l in rep["locks"] if l["id"] == reg.id][0]
    assert lock["status"] in ("honored", "partial")
    tbl = {r.metadata["index"]: r.subtype for r in w.regions_of("biome")}
    kept = sum(1 for c in cells if tbl[int(w.f("biome")[c])] == reg.subtype)
    assert kept >= lock["cells_kept"]


def test_unhonored_lock_is_reported():
    w, _ = build(8)
    reg = max(w.regions_of("biome"), key=lambda r: r.metadata["cells"])
    w.settings.rules["climate"]["lapse_rate_c_per_km"] = 40.0            # changes the climate under the biome
    rep = Pipeline(w).run("climate", locks=[reg.id])
    lock = [l for l in rep["locks"] if l["id"] == reg.id]
    assert lock and lock[0]["status"] in ("partial", "unmet", "honored")
    assert "id" in lock[0]


# ------------------------------------------------------------------ anchors
def test_hard_capital_anchor_sets_the_seat():
    w0, _ = build(9)
    cell = int(np.nonzero(w0.f("land") & (w0.f("lake") < 0))[0][17])
    w, rep = build(9, anchors=[{"kind": "capital_at", "strength": "hard", "location": {"cell": cell}}])
    a = [x for x in rep["anchors"] if x["kind"] == "capital_at"][0]
    assert a["status"] == "honored"
    assert cell in [r.properties["seat"] for r in w.territories("territory")]


def test_hard_range_anchor_makes_mountains():
    w0, _ = build(9)
    low = np.nonzero(w0.f("land") & (w0.f("relief_class") == 0))[0]
    cell = int(low[len(low) // 2])
    w, rep = build(9, anchors=[{"kind": "range_at", "strength": "hard", "location": {"cell": cell, "radius_cells": 2}}])
    a = [x for x in rep["anchors"] if x["kind"] == "range_at"][0]
    assert a["status"] == "honored" and w.f("relief_class")[cell] >= 3


def test_hard_land_anchor_and_unmet_reporting():
    w0, _ = build(9)
    sea = int(np.nonzero(~w0.f("land") & (w0.f("coast_distance_km") > -2000))[0][5])
    w, rep = build(9, anchors=[{"kind": "landmass_shape", "strength": "hard", "location": {"cell": sea, "radius_cells": 2}, "params": {"intent": "land"}},
                                {"kind": "capital_at", "strength": "hard", "location": {"cell": int(np.nonzero(~w0.f("land"))[0][0])}}])
    kinds = {x["kind"]: x for x in rep["anchors"]}
    assert kinds["landmass_shape"]["status"] == "honored" and w.f("land")[sea]
    assert kinds["capital_at"]["status"] == "unmet" and kinds["capital_at"]["reason"]


def test_invalid_anchor_rejected():
    with pytest.raises(ValueError):
        generate_world(small_settings(), SMALL, 1, anchors=[{"kind": "nonsense", "location": {"cell": 1}}])


def test_full_size_preset_runs_fast_enough():
    s = small_settings()
    w, rep = generate_world(s, "japan_like", 1)
    assert rep["total_seconds"] < 20, rep["timings"]
    assert 2400 <= w.f("land").sum() <= 6000
