import numpy as np
import pytest

from core import derived
from core.config import RELIEF_ORDER
from core.layers.settlement import CATEGORIES
from core.pipeline import Pipeline
from persistence.loader import load_world
from persistence.serializer import save_world, world_to_dict
from tests.conftest import build

RES = ("ore", "timber", "game", "fish", "salt", "fertile_land")


# ------------------------------------------------------------------ resources
def test_resources_in_unit_range_and_land_only(worlds):
    for w in worlds:
        land = w.f("land")
        for k in RES:
            a = w.f("res_" + k)
            assert a.min() >= 0 and a.max() <= 1, k
            if k != "fish":
                assert (a[~land] == 0).all(), k


def test_ore_follows_rough_relief(worlds):
    for w in worlds:
        rc, ore, land = w.f("relief_class"), w.f("res_ore"), w.f("land")
        low = ore[land & (rc == 0)].mean()
        high = ore[land & (rc >= RELIEF_ORDER.index("highland"))].mean()
        assert high > low


def test_fish_is_coastal_and_in_lakes(worlds):
    for w in worlds:
        fish, land, coast = w.f("res_fish"), w.f("land"), w.f("coast_distance_km")
        near_sea = (~land) & (coast > -np.sort(np.abs(coast[~land]))[len(coast[~land]) // 20])
        assert fish[near_sea].mean() > fish[~land & ~near_sea].mean()
        far_inland = land & (coast > np.percentile(coast[land], 80)) & (w.f("lake") < 0)
        rivers = {c for f in w.features.values() for e in f.properties["edges"] for c in w.mesh.edges[e, 2:4] if c >= 0}
        dry = far_inland.copy()
        dry[list(rivers)] = False
        assert fish[dry].max(initial=0) < 0.6
        lake = w.f("lake") >= 0
        if lake.any():
            assert (fish[lake] >= 0.79).all()


def test_salt_sources(worlds):
    for w in worlds:
        salt, endo = w.f("res_salt"), w.f("endorheic")
        if endo.any():
            assert (salt[endo & w.f("land")] >= 0.99).all()
        assert salt.max() <= 1 and (salt[w.f("land")] >= 0).all()


def test_fertile_land_prefers_good_soil_and_flat_ground(worlds):
    for w in worlds:
        fert, land = w.f("res_fertile_land"), w.f("land")
        ids = {r.metadata["index"]: r.subtype for r in w.regions_of("biome")}
        by = {}
        for c in np.nonzero(land & (w.f("lake") < 0))[0]:
            by.setdefault(ids[int(w.f("biome")[c])], []).append(fert[c])
        if "grassland" in by and "mountain" in by:
            assert np.mean(by["grassland"]) > np.mean(by["mountain"])
        assert (fert[land & (w.f("lake") < 0)] > 0).any()


def test_timber_in_forests_game_in_open_country(worlds):
    for w in worlds:
        ids = {r.metadata["index"]: r.subtype for r in w.regions_of("biome")}
        land = np.nonzero(w.f("land") & (w.f("lake") < 0))[0]
        sub = np.array([ids[int(w.f("biome")[c])] for c in land])
        timber = w.f("res_timber")[land]
        forest = np.isin(sub, ["temperate_forest", "boreal_forest", "tropical_rainforest", "tropical_seasonal_forest"])
        open_ = np.isin(sub, ["grassland", "steppe", "sandy_desert", "rocky_desert"])
        if forest.any() and open_.any():
            assert timber[forest].mean() > timber[open_].mean() + 0.2


# ------------------------------------------------------------------ settlements
def test_settlement_categories_and_counts(worlds):
    for w in worlds:
        rep = w.stages["settlement"].report
        assert set(rep["counts"]) == set(CATEGORIES) == {"metropolis", "city", "town"}
        land = w.f("land").sum()
        # minimums per territory / region may push counts above the density budget in small worlds
        assert rep["counts"]["metropolis"] >= len(w.territories("territory"))
        assert rep["counts"]["town"] >= rep["counts"]["city"] > 0
        for c in CATEGORIES:
            target = rep["targets"][c]
            assert rep["counts"][c] >= 0.6 * target
        assert all(e.subtype in CATEGORIES for e in w.points.values())


def test_sites_are_valid(worlds):
    for w in worlds:
        cells = [e.properties["cell"] for e in w.points.values()]
        assert len(cells) == len(set(cells)), "no two settlements share a cell"
        for e in w.points.values():
            c = e.properties["cell"]
            assert w.f("land")[c] and w.f("lake")[c] < 0
            assert np.allclose(e.properties["position"], w.mesh.centroids[c], atol=1e-3)


def test_only_forced_sites_fall_below_min_score(worlds):
    for w in worlds:
        low = [e for e in w.points.values() if e.properties["site_score"] < w.settings.rules["settlement"]["min_score"] - 1e-9
               and e.properties["origin"] != "mining"]
        assert len(low) <= w.stages["settlement"].report["forced_sites"]


def test_port_is_an_attribute_not_a_category(worlds):
    for w in worlds:
        cfg = w.settings.rules["settlement"]
        for e in w.points.values():
            assert e.subtype in ("metropolis", "city", "town")
            if e.properties["harbor"]:
                assert e.properties["coastal"]
            if e.properties["coastal"] and e.subtype in ("metropolis", "city") and cfg["coastal_city_harbor"]:
                assert e.properties["harbor"], "a coastal metropolis or city always has a port"
            if e.properties["origin"] == "harbor":
                assert e.properties["harbor"] and e.properties["harbor_quality"] >= cfg["harbor"]["min_quality"] - 1e-9


def test_ore_rich_ground_gets_mining_settlements(worlds):
    found = 0
    for w in worlds:
        for e in w.points.values():
            if e.properties["origin"] == "mining":
                found += 1
                assert e.properties["economy"]["primary"] == "mining"
                assert "ore_deposit" in e.properties["site_reasons"]
                assert e.properties["resources"].get("ore", 0) >= w.settings.rules["settlement"]["resource_report_min"]
                assert e.subtype == "town"
    assert found > 0


def test_economy_profile(worlds):
    for w in worlds:
        for e in w.points.values():
            eco = e.properties["economy"]
            assert eco["primary"] in {"agriculture", "logging", "herding", "mining", "salt_works", "fishing", "trade"}
            assert eco["primary"] not in eco["secondary"]


def test_spacing_between_large_settlements(worlds):
    for w in worlds:
        sp = w.mesh.spacing
        big = [e for e in w.points.values() if e.subtype in ("metropolis", "city")]
        need = w.settings.rules["settlement"]["spacing_cells"]["city"] * sp * 0.4          # spacing may be relaxed in tight territories
        for i, a in enumerate(big):
            for b in big[i + 1:]:
                assert np.hypot(*(w.mesh.centroids[a.properties["cell"]] - w.mesh.centroids[b.properties["cell"]])) >= need


def test_populations_follow_category_ranges_and_order(worlds):
    for w in worlds:
        rng_ = w.settings.rules["settlement"]["population"]
        for e in w.points.values():
            lo, hi = rng_[e.subtype]
            assert lo * 0.99 <= e.properties["population"] <= hi * 1.01
        mean = {c: np.mean([e.properties["population"] for e in w.points.values() if e.subtype == c] or [0]) for c in CATEGORIES}
        assert mean["metropolis"] > mean["city"] > mean["town"]


def test_every_territory_has_one_capital_drawn_among_metropolises(worlds):
    for w in worlds:
        territories = [r.id for r in w.territories("territory")]
        caps = {}
        for e in w.points.values():
            for t in e.properties["titles"]:
                if t["title"] == "territory_capital":
                    assert t["territory"] not in caps, "one capital per territory"
                    caps[t["territory"]] = e
        assert set(caps) == set(territories)
        for rid, e in caps.items():
            assert e.properties["territory"] == rid
            metros = [p for p in w.points.values() if p.subtype == "metropolis" and p.properties["territory"] == rid]
            if metros:
                assert e.subtype == "metropolis"
            assert w.stages["settlement"].report["capitals"][rid] == e.id


def test_capital_is_a_title_not_a_category(worlds):
    for w in worlds:
        assert "capital" not in CATEGORIES
        caps = [e for e in w.points.values() if any(t["title"] == "territory_capital" for t in e.properties["titles"])]
        assert caps and all(e.subtype in CATEGORIES for e in caps)


def test_capital_lottery_picks_among_competing_metropolises():
    contested = 0
    for seed in range(1, 13):
        w, _ = build(seed)
        for r in w.territories("territory"):
            metros = [p.id for p in w.points.values() if p.subtype == "metropolis" and p.properties["territory"] == r.id]
            if len(metros) > 1:
                contested += 1
                assert w.stages["settlement"].report["capitals"][r.id] in metros
    if not contested:
        pytest.skip("no territory had two metropolises in these seeds")


def test_every_region_has_a_settlement_and_a_seat(worlds):
    for w in worlds:
        assert w.stages["settlement"].report["regions_without_settlement"] == []
        centers = {t["region"] for e in w.points.values() for t in e.properties["titles"] if t["title"] == "region_center"}
        assert centers == {r.id for r in w.natural_regions()}


def test_resource_profile_and_reasons_present(world):
    for e in world.points.values():
        assert isinstance(e.properties["resources"], dict) and isinstance(e.properties["site_reasons"], list)
        assert e.properties["territory"] and e.properties["region"]


def test_settlements_reproducible_and_stage_regeneration():
    a, _ = build(21)
    b, _ = build(21)
    assert a.stages["settlement"].output_hash == b.stages["settlement"].output_hash
    h = a.stages["territory"].output_hash
    Pipeline(a).run("settlement", seed_overrides={"settlement": 5})
    assert a.stages["territory"].output_hash == h and a.stages["settlement"].output_hash != b.stages["settlement"].output_hash


def test_locked_settlement_survives_regeneration():
    w, _ = build(22)
    keep = sorted(w.points)[0]
    cell, cat = w.points[keep].properties["cell"], w.points[keep].subtype
    rep = Pipeline(w).run("settlement", seed_overrides={"settlement": 99}, locks=[keep])
    assert any(l["id"] == keep and l["status"] == "honored" for l in rep["locks"])
    assert w.points[keep].properties["cell"] == cell and w.points[keep].subtype == cat


def test_hard_capital_anchor_creates_capital_settlement():
    w0, _ = build(9)
    cell = int(np.nonzero(w0.f("land") & (w0.f("lake") < 0) & (w0.f("slope") < 0.1))[0][30])
    w, rep = build(9, anchors=[{"kind": "capital_at", "strength": "hard", "location": {"cell": cell}}])
    pts = [e for e in w.points.values() if e.properties["cell"] == cell]
    assert pts and pts[0].subtype == "metropolis"
    assert any(t["title"] == "territory_capital" for t in pts[0].properties["titles"])
    assert any(a["kind"] == "capital_title" and a["status"] == "honored" for a in rep["anchors"])


def test_persistence_keeps_settlements(world, tmp_path):
    w2 = load_world(save_world(world, tmp_path / "s.json.gz"))
    assert world_to_dict(w2) == world_to_dict(world)
    assert set(w2.points) == set(world.points) and Pipeline(w2).refresh_stale() == []


def test_old_files_without_new_stages_load(world):
    doc = world_to_dict(world)
    for k in ("points", "routes"):
        doc.pop(k)
    for st in ("resources", "settlement", "routes"):
        doc["stages"].pop(st)
    for k in list(doc["fields"]):
        if k.startswith("res_"):
            doc["fields"].pop(k)
    from persistence.loader import world_from_dict
    w = world_from_dict(doc)
    assert w.stages["settlement"].status == "pending" and not w.points


def test_context_for_settlement_and_territory(world):
    sid = sorted(world.points)[0]
    ctx = derived.entity_context(world, sid)
    assert ctx["settlement"]["population"] > 0
    territory = world.territories()[0].id
    t = derived.entity_context(world, territory)["territory"]
    assert t["settlements"]["capital"] in world.points and t["settlements"]["counts"]
    assert derived.context_json(world, sid) == derived.context_json(world, sid)
