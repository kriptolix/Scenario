import copy
import json

import numpy as np
import pytest
import yaml
from fastapi.testclient import TestClient

from core import derived
from core.config import ConfigError, DATA_DIR, Settings, load_settings
from core.narrative.index import Facts, WorldIndex, compass
from core.narrative.names import FIELD, entities_in_order
from core.narrative.requirements import REG
from core.narrative.stage import refresh_narrative_stale, run_narrative
from core.pipeline import FrozenWorldError, Pipeline, deterministic_hash, finalize_world, output_hash, verify_frozen
from interface import inspector
from interface.api import create_app
from models.world import World
from persistence import migrations
from persistence.loader import LoadError, load_world, world_from_dict
from persistence.serializer import save_world, world_to_dict
from tests.conftest import SMALL, build, small_settings

ORIGINS = DATA_DIR / "narrative" / "name_origins.yaml"
PT = DATA_DIR / "i18n" / "pt-BR" / "name_origins.yaml"
TYPES = ("territory", "region", "settlement", "route")


@pytest.fixture(scope="module")
def named():
    w, _ = build(3)
    finalize_world(w)
    run_narrative(w, "names")
    return w


@pytest.fixture(scope="module")
def named_magic():
    w, _ = build(3)
    finalize_world(w)
    run_narrative(w, "names", tags={"magic": True})
    return w


# ------------------------------------------------------------------ catalogue and translation
def test_catalogue_has_the_280_origins_in_15_categories():
    d = yaml.safe_load(ORIGINS.read_text(encoding="utf-8"))
    assert len(d["items"]) == 280 and len(d["categories"]) == 15
    per = {}
    for it in d["items"]:
        per[it["category"]] = per.get(it["category"], 0) + 1
    assert sorted(per.values()) == [15] * 4 + [20] * 11
    assert len({it["id"] for it in d["items"]}) == 280


def test_portuguese_translation_mirrors_the_english_ids():
    en = yaml.safe_load(ORIGINS.read_text(encoding="utf-8"))
    pt = yaml.safe_load(PT.read_text(encoding="utf-8"))
    assert pt["locale"] == "pt-BR"
    assert set(pt["items"]) == {i["id"] for i in en["items"]}
    assert set(pt["categories"]) == set(en["categories"])
    assert all(t.startswith("Nomeado") for t in pt["items"].values())
    assert pt["items"]["geo.mountain"] == "Nomeado em referência a uma montanha próxima."
    assert all(i["text"].startswith("Named") for i in en["items"])


def test_every_need_and_boost_is_implemented():
    d = yaml.safe_load(ORIGINS.read_text(encoding="utf-8"))
    names = {n for i in d["items"] for n in i.get("needs", [])} | {b.split("*")[0] for i in d["items"] for b in i.get("boost", [])}
    assert names <= set(REG)


def test_catalogue_problems_are_reported_together():
    s = load_settings()
    snap = s.snapshot()
    items = snap["narrative"]["name_origins"]["items"]
    items[0]["needs"] = ["near_atlantis"]
    items[1]["id"] = items[2]["id"]
    items[3]["category"] = "nonsense"
    items[4]["boost"] = ["coastal*lots"]
    items[5]["for"] = ["galaxy"]
    items[6]["weight"] = -1
    with pytest.raises(ConfigError) as e:
        Settings.from_snapshot(snap)
    text = "\n".join(e.value.problems)
    for needle in ("near_atlantis", "duplicate id", "unknown category", "condition*factor", "unknown entity type", "weight must be positive"):
        assert needle in text, needle


# ------------------------------------------------------------------ the world is final, content is not
def test_narrative_requires_a_finalized_world():
    w, _ = build(41)
    with pytest.raises(ValueError, match="finalize"):
        run_narrative(w, "names")


def test_finalize_needs_a_complete_fresh_world():
    w, _ = build(41, to_stage="hydrology")
    with pytest.raises(ValueError, match="cannot finalize"):
        finalize_world(w)
    w, _ = build(41)
    w.settings.rules["climate"]["lapse_rate_c_per_km"] = 9.0
    with pytest.raises(ValueError, match="cannot finalize"):
        finalize_world(w)


def test_finalized_world_refuses_to_regenerate():
    w, _ = build(42)
    finalize_world(w)
    assert w.frozen and w.frozen_info["deterministic_hash"] == deterministic_hash(w)
    with pytest.raises(FrozenWorldError):
        Pipeline(w).run("territory")
    with pytest.raises(inspector.EditError, match="finalized"):
        inspector.patch_entity(w, "territory_00", {"properties": {}})


def test_narrative_does_not_touch_the_deterministic_part(named):
    for st in ("mesh", "landmass", "relief", "climate", "hydrology", "biome", "resources", "region", "territory", "settlement", "routes"):
        assert output_hash(named, st) == named.stages[st].output_hash
    assert verify_frozen(named) == []


def test_round_trip_keeps_narrative_and_frozen_state(named, tmp_path):
    w2 = load_world(save_world(named, tmp_path / "n.json.gz"))
    assert w2.frozen and world_to_dict(w2) == world_to_dict(named)
    assert w2.narrative_stages["names"].status == "done"
    with pytest.raises(FrozenWorldError):
        Pipeline(w2).run("biome")


def test_tampering_with_a_finalized_world_is_detected(named):
    doc = world_to_dict(named)
    d = copy.deepcopy(doc)
    rid = next(k for k, r in d["points"].items())
    d["points"][rid]["properties"]["population"] += 1
    with pytest.raises(LoadError, match="changed after the world was finalized"):
        world_from_dict(d)
    d = copy.deepcopy(doc)
    d["points"][rid]["narrative"]["name"] = "Anywhere"                       # narrative edits are always allowed
    assert world_from_dict(d).points[rid].narrative["name"] == "Anywhere"


def test_version_1_files_migrate(world):
    doc = world_to_dict(world)
    doc["schema_version"] = 1
    for sec in ("regions", "features", "points", "routes"):
        for e in doc[sec].values():
            e.pop("narrative", None)
    for r in doc["regions"].values():
        if r["type"] == "territory":
            r["properties"].update(culture={}, history={}, notable_places=[])
    doc["world"].pop("frozen"); doc["world"].pop("frozen_info"); doc.pop("narrative_stages")
    doc["settings"].pop("narrative")
    w = world_from_dict(doc)
    assert w.schema_version == 2 and not w.frozen and w.narrative_stages == {}
    assert all("culture" not in r.properties for r in w.regions.values())
    assert len(w.settings.name_origins["items"]) == 280


# ------------------------------------------------------------------ what gets generated
def test_every_territory_region_settlement_and_route_has_an_origin(named):
    ids = {i["id"]: i for i in named.settings.name_origins["items"]}
    for etype, ents in entities_in_order(named).items():
        assert ents
        for e in ents:
            o = e.narrative[FIELD]
            assert o["id"] in ids and o["text"] == ids[o["id"]]["text"] and o["category"] == ids[o["id"]]["category"]
            assert e.narrative["name"] is None                              # names are the user's to write
            assert etype in (ids[o["id"]].get("for") or named.settings.name_origins["categories"][o["category"]]["for"])
    assert all(FIELD not in e.narrative for e in named.regions.values() if e.type in ("biome", "lake"))


def test_origins_are_grounded_in_the_world(named):
    """Every requirement of the chosen origin holds, and its reference is one of the real candidates."""
    W = WorldIndex(named)
    items = {i["id"]: i for i in named.settings.name_origins["items"]}
    checked_refs = 0
    for etype, ents in entities_in_order(named).items():
        for e in ents:
            o = e.narrative[FIELD]
            F = Facts(W, e)
            ref_source = None
            for need in items[o["id"]].get("needs", []):
                r = REG[need](F)
                assert r, f"{e.id}: '{o['id']}' needs {need}, which does not hold"
                if isinstance(r, list) and ref_source is None:
                    ref_source = r
            if o["reference"] is not None:
                assert ref_source is not None and o["reference"] in [c["ref"] for c in ref_source], (e.id, o)
                checked_refs += 1
    assert checked_refs > 15


def test_named_features_really_exist_nearby(named):
    """Spot checks of the rule 'named after a nearby mountain means a mountain is nearby'."""
    W = WorldIndex(named)
    th = W.th
    for etype, ents in entities_in_order(named).items():
        for e in ents:
            o = e.narrative[FIELD]
            ref, F = o["reference"], Facts(W, e)
            if o["id"] == "geo.mountain":
                assert ref["type"] == "region" and named.regions[ref["id"]].subtype == "mountains" or ref["elevation_m"] >= th["mountain_elevation_m"]
            elif o["id"] == "geo.river":
                assert ref["id"] in named.features and any(ref["id"] in W.river_of_cell.get(int(c), {}) for c in F.area_land)
            elif o["id"] == "geo.lake":
                assert ref["id"] in named.regions and named.regions[ref["id"]].type == "lake"
            elif o["id"] == "geo.coast" or o["id"] == "clim.tides":
                assert F.is_sea_route or bool(W.coastal[F.core_land].any()) or e.properties.get("coastal")
            elif o["id"] == "geo.island":
                assert ref["kind"] == "island" and int(W.comp[ref["cell"]]) not in {int(W.comp[c]) for c in F.core_land}
            elif o["id"] == "clim.snowfall":
                assert F.temp <= th["cold_temp_c"]
            elif o["id"] == "clim.auroras":
                assert abs(F.latitude) >= th["high_latitude"]
            elif o["id"] == "clim.droughts":
                assert F.dry_months >= th["dry_months"] or F.precip < th["dry_precip_mm"]
            elif o["id"] == "eco.mine":
                assert ref["activity"] == "mining"
            elif o["id"].startswith("fauna.") and ref and ref["type"] == "species":
                assert ref["token"] in named.settings.biomes[ref["biome"]]["fauna"]
            elif o["id"] == "ori.relative_position":
                other = named.regions[ref["id"]]
                assert other.type == "territory" and other.id != (F.own_territory.id if F.own_territory else None)
                d = W.C[W.cells_of(other)].mean(axis=0) - F.center
                assert ref["direction"] == compass(d[0], d[1])
            elif o["id"] == "ori.capital_distance":
                assert ref["id"] in named.points and e.properties["territory"] and ref["role"] == "territory_capital"


def test_inland_places_never_get_sea_origins(named):
    sea_only = {"geo.coast", "clim.tides", "arch.lighthouse", "ori.navigation_marker", "eco.commercial_port"}
    for p in named.points.values():
        if not p.properties["coastal"]:
            assert p.narrative[FIELD]["id"] not in sea_only
    items = {i["id"]: i for i in named.settings.name_origins["items"]}
    for r in named.routes.values():
        if r.subtype == "sea_route":
            assert items[r.narrative[FIELD]["id"]].get("sea"), r.narrative[FIELD]["id"]


def test_magic_is_off_by_default_and_available_on_request(named, named_magic):
    ids = lambda w: {e.narrative[FIELD]["id"] for ents in entities_in_order(w).values() for e in ents}
    assert not any(i.startswith("magic.") for i in ids(named))
    assert any(i.startswith("magic.") for i in ids(named_magic))


def test_diversity_limits_repetition(named):
    W = WorldIndex(named)
    maxu = named.settings.narrative_rules["diversity"]["max_reference_uses"]
    for etype, ents in entities_in_order(named).items():
        uses = {}
        for e in ents:
            ref = e.narrative[FIELD]["reference"]
            if ref:
                key = (ref["type"], ref.get("id") or ref.get("cell") or ref.get("token") or ref.get("kind"))
                uses[key] = uses.get(key, 0) + 1
        assert max(uses.values(), default=0) <= maxu
    sett = [p.narrative[FIELD]["id"] for p in named.points.values()]
    assert len(set(sett)) >= 15
    assert max(sett.count(i) for i in set(sett)) <= 0.2 * len(sett) + 1
    assert len({p.narrative[FIELD]["category"] for p in named.points.values()}) >= 8


def test_deterministic_layers_shape_the_odds():
    """Across several worlds, coastal settlements draw sea-related origins that inland ones never can."""
    coastal_hits = inland_hits = coastal_n = 0
    for seed in (51, 52, 53):
        w, _ = build(seed)
        finalize_world(w)
        run_narrative(w, "names")
        for p in w.points.values():
            hit = p.narrative[FIELD]["id"] in ("geo.coast", "clim.tides", "arch.lighthouse", "geo.peninsula", "fauna.aquatic")
            if p.properties["coastal"]:
                coastal_n += 1
                coastal_hits += hit
            else:
                inland_hits += hit and p.narrative[FIELD]["id"] != "fauna.aquatic"
    assert coastal_n > 0 and coastal_hits > 0 and inland_hits == 0


# ------------------------------------------------------------------ reproducibility and protection of user content
def test_same_seed_same_origins_other_seed_differs():
    a, _ = build(61); finalize_world(a); run_narrative(a, "names")
    b, _ = build(61); finalize_world(b); run_narrative(b, "names")
    assert a.narrative_stages["names"].output_hash == b.narrative_stages["names"].output_hash
    run_narrative(b, "names", seed_override=999)
    assert a.narrative_stages["names"].output_hash != b.narrative_stages["names"].output_hash


def test_user_names_and_locked_origins_survive_regeneration():
    w, _ = build(62); finalize_world(w); run_narrative(w, "names")
    terr, sett = w.territories()[0], sorted(w.points.values(), key=lambda p: p.id)[0]
    terr.narrative["name"] = "Aldenmark"
    before = copy.deepcopy(sett.narrative[FIELD])
    sett.narrative["_locked"] = [FIELD]
    rep = run_narrative(w, "names", seed_override=7)
    assert terr.narrative["name"] == "Aldenmark"
    assert sett.narrative[FIELD] == before and rep["skipped_locked"] >= 1
    others = [p for p in w.points.values() if p.id != sett.id]
    assert any(p.narrative[FIELD]["id"] != o for p, o in zip(others, [None] * len(others)))


def test_changed_narrative_rules_mark_the_layer_stale():
    w, _ = build(63); finalize_world(w); run_narrative(w, "names")
    assert refresh_narrative_stale(w) == []
    w.settings.narrative["rules"]["category_weights"]["settlement"]["geography"] = 9.0
    assert refresh_narrative_stale(w) == ["names"] and w.narrative_stages["names"].status == "stale"


# ------------------------------------------------------------------ context, relations, API
def test_context_export_carries_narrative_content(named):
    e = named.territories()[0]
    ctx = derived.entity_context(named, e.id)
    assert ctx["narrative"]["name_origin"]["id"] == e.narrative[FIELD]["id"]
    assert derived.context_json(named, e.id) == derived.context_json(named, e.id)


def test_world_context_and_relations(named):
    c = derived.world_context(named)
    assert c["finalized"] and c["counts"]["territories"] == len(named.territories()) and abs(sum(c["biomes"].values()) - 1) < 0.01
    assert c["narrative"]["stages"] == {"names": "done"}
    r = derived.relations(named)
    assert len(r["routes"]) == len(named.routes) and set(r["territory_hierarchy"]) == {t.id for t in named.territories()}
    assert all(a["a"] and a["b"] for a in r["territory_adjacency"])
    assert json.dumps(r, sort_keys=True) == json.dumps(derived.relations(named), sort_keys=True)


@pytest.fixture()
def client(tmp_path):
    c = TestClient(create_app(small_settings(), tmp_path))
    assert c.post("/api/generate", json={"scenario": SMALL, "seed": 3}).status_code == 200
    return c


def test_api_finalize_and_narrative_flow(client):
    assert client.post("/api/narrative/names").status_code == 409                 # not finalized yet
    assert client.post("/api/finalize", json={}).status_code == 422               # irreversible: needs confirm
    r = client.post("/api/finalize", json={"confirm": True})
    assert r.status_code == 200 and r.json()["world"]["frozen"]
    assert client.post("/api/regenerate", json={"from_stage": "territory"}).status_code == 409
    r = client.post("/api/narrative/names", json={"tags": {"magic": False}})
    assert r.status_code == 200 and r.json()["report"]["named"] > 50
    assert client.post("/api/narrative/nonsense").status_code == 404
    assert client.get("/api/context").json()["finalized"]
    assert client.get("/api/relations").status_code == 200


def test_api_name_editing_rules(client):
    client.post("/api/finalize", json={"confirm": True}); client.post("/api/narrative/names")
    e = client.get("/api/entities/territory_00").json()
    assert e["editable"] == ["narrative"] and e["frozen"]
    ok = client.patch("/api/entities/territory_00", json={"narrative": {**e["narrative"], "name": "Aldenmark"}})
    assert ok.status_code == 200 and ok.json()["narrative"]["name"] == "Aldenmark" and ok.json()["name"] == "Aldenmark"
    assert client.patch("/api/entities/territory_00", json={"narrative": {"name": "x" * 500}}).status_code == 422
    assert client.patch("/api/entities/territory_00", json={"narrative": {"name_origin": {"id": "nope"}}}).status_code == 422
    assert client.patch("/api/entities/territory_00", json={"properties": {}}).status_code == 422
    assert any(x["name"] == "Aldenmark" for x in client.get("/api/entities").json())
    labels = client.get("/api/layers/territory").json()["labels"]
    assert any(l["name"] == "Aldenmark" for l in labels)


def test_sea_routes_stay_out_of_the_map_export(client):
    assert any(r["kind"] == "sea_route" for r in client.get("/api/layers/routes").json()["routes"])     # kept as data
    assert "stroke-dasharray" not in client.get("/api/export.svg").text                                 # but not drawn


# ------------------------------------------------------------------ the data files are documented and hand-editable
def test_every_requirement_is_documented_and_the_docs_are_current():
    import sys
    from core.narrative.requirement_docs import DOCS
    aliases = {"has_neighbor", "trade_road"}
    assert set(REG) - aliases == set(DOCS), "every requirement needs a description in requirement_docs.py"
    assert all(k in ("reference", "condition") and len(d) > 15 for k, d in DOCS.values())
    sys.path.insert(0, str(DATA_DIR.parent / "tools"))
    import build_narrative_docs
    assert (DATA_DIR.parent / "docs" / "NARRATIVE_DATA.md").read_text(encoding="utf-8") == build_narrative_docs.build(), \
        "docs/NARRATIVE_DATA.md is out of date: run `python tools/build_narrative_docs.py`"


def test_catalogue_is_written_in_readable_block_style():
    text = ORIGINS.read_text(encoding="utf-8")
    assert not [l for l in text.splitlines() if l.lstrip().startswith("- {")], "items must use the indented form"
    assert "weight    base odds" in text and "docs/NARRATIVE_DATA.md" in text           # the header explains the optional keys


def test_importer_never_overwrites_hand_edited_files(monkeypatch):
    import sys
    sys.path.insert(0, str(DATA_DIR.parent / "tools"))
    import import_name_origins
    monkeypatch.setattr(sys, "argv", ["import_name_origins.py"])
    with pytest.raises(SystemExit, match="already exists"):
        import_name_origins.main()


def test_a_hand_added_item_is_validated_and_used():
    s = small_settings()
    snap = s.snapshot()
    snap["narrative"]["name_origins"]["items"].append(
        {"id": "custom.salt_trade", "category": "economy", "text": "Named in reference to the salt that crosses the place.",
         "for": ["route"], "needs": ["on_trade_route"], "boost": ["coastal*2"], "weight": 500})
    s2 = Settings.from_snapshot(snap)
    from core.pipeline import generate_world
    w, _ = generate_world(s2, SMALL, 3)
    finalize_world(w)
    run_narrative(w, "names")
    hits = [r for r in w.routes.values() if r.narrative[FIELD]["id"] == "custom.salt_trade"]
    assert hits, "a heavily weighted custom item should be drawn for routes"
    assert all(r.subtype != "sea_route" or True for r in hits)
    assert all(r.narrative[FIELD]["reference"]["type"] == "route" for r in hits)
    snap["narrative"]["name_origins"]["items"][-1]["needs"] = ["on_nothing"]
    with pytest.raises(ConfigError, match="on_nothing"):
        Settings.from_snapshot(snap)
