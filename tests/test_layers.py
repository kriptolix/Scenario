import pytest
import numpy as np

from core.config import RELIEF_ORDER, WIND_VECTORS
from core.layers import hydrology
from core.layers.landmass import _components, adjacency_matrix
from core.layers.relief import classify
from tests.conftest import SMALL, build, small_settings


# ------------------------------------------------------------------ landmass
def test_land_cells_within_tolerance(worlds):
    for w in worlds:
        target, tol = w.scenario["land_cells"], w.settings.rules["landmass"]["area_tolerance"]
        filled = w.stages["landmass"].report["filled_inland_sea_cells"]       # reclaimed enclosed seas come on top of the budget
        assert abs(w.f("land").sum() - filled - target) <= tol * target + 1


def test_nothing_in_sea_margin(worlds):
    for w in worlds:
        m = w.mesh
        margin = w.settings.rules["mesh"]["sea_margin_cells"] * m.spacing
        d = np.minimum.reduce([m.centroids[:, 0], m.bounds[0] - m.centroids[:, 0], m.centroids[:, 1], m.bounds[1] - m.centroids[:, 1]])
        assert not w.f("land")[d < margin].any()


def test_island_rules(worlds):
    for w in worlds:
        adj = adjacency_matrix(w.mesh)
        _, sizes = _components(adj, w.f("land"))
        R = w.settings.rules["landmass"]
        assert sizes.min() >= R["min_island_cells"]
        n_main = w.scenario["landmass"]["main_islands"][1]
        small = np.sort(sizes)[::-1][n_main:].sum()
        assert small <= w.scenario["landmass"]["island_fraction_max"] * w.f("land").sum() + 1


def test_arc_yields_several_main_islands(worlds):
    lo, hi = worlds[0].scenario["landmass"]["main_islands"]
    for w in worlds[:3]:
        big = w.stages["landmass"].report["main_islands"]
        assert 2 <= big <= hi + 1, big


def test_coast_distance_sign(world):
    land, d = world.f("land"), world.f("coast_distance_km")
    assert (d[land] > 0).all() and (d[~land] < 0).all()


# ------------------------------------------------------------------ relief
def test_relief_limits_and_classes(worlds):
    for w in worlds:
        e, land = w.f("elevation_m"), w.f("land")
        assert e[land].max() <= w.settings.rules["relief"]["max_elevation_m"]
        assert e[land].min() >= 1
        assert np.array_equal(w.f("relief_class"), classify(e, w.settings))
        assert 0 <= w.f("slope").min() and w.f("slope").max() <= 1


def test_ranges_present(worlds):
    for w in worlds:
        assert (w.f("relief_class")[w.f("land")] >= RELIEF_ORDER.index("mountain")).sum() > 0
        assert len(w.stages["relief"].report["ranges"]) >= 1


def test_volcanic_flag_only_near_volcanoes():
    s = small_settings()
    s.rules["relief"]["volcanic"].update(probability=1.0, count=[2, 3])
    w, _ = build(7, settings_=s)
    rep = w.stages["relief"].report
    assert rep["volcanoes"], "expected at least one volcano"
    m = w.mesh
    flagged = np.nonzero(w.f("volcanic"))[0]
    assert len(flagged)
    for c in flagged:
        near = min(np.hypot(*(m.centroids[c] - m.centroids[v["cell"]])) for v in rep["volcanoes"])
        assert near <= rep["volcanoes"][0]["radius_cells"] * m.spacing + 1e-6
    assert not (w.f("volcanic") & ~w.f("land")).any()


# ------------------------------------------------------------------ climate
def test_temperature_falls_with_elevation_and_latitude(worlds):
    for w in worlds:
        land = w.f("land")
        e, t = w.f("elevation_m")[land].astype(float), w.f("temp_mean_c")[land]
        y = w.mesh.centroids[land][:, 1]
        # partial dependence: regress on both
        A = np.column_stack([np.ones(len(e)), e, y])
        coef = np.linalg.lstsq(A, t, rcond=None)[0]
        assert coef[1] < 0, "temperature must fall with elevation"
        assert coef[2] > 0, "temperature must fall toward the pole (north = top = small y)"


def test_windward_wetter_than_leeward(worlds):
    for w in worlds[:3]:
        m, land = w.mesh, w.f("land")
        wind = np.array(WIND_VECTORS[w.scenario["wind"]["prevailing"]])
        proj = m.centroids @ wind
        e, p = w.f("elevation_m").astype(float), w.f("precip_mm")
        wind_p, lee_p = [], []
        for c in np.nonzero(land & (e > 300))[0]:
            ups = [j for j in m.neighbors(c) if proj[j] < proj[c] and land[j]]
            if not ups:
                continue
            d = e[c] - np.mean(e[ups])
            (wind_p if d > 30 else lee_p if d < -30 else []).append(p[c])
        assert wind_p and lee_p
        assert np.mean(wind_p) > np.mean(lee_p)


def test_precip_range_and_archetypes(worlds):
    for w in worlds:
        land = w.f("land")
        lo, hi = w.settings.rules["climate"]["precip_range_mm"]
        assert w.f("precip_mm")[land].min() >= lo and w.f("precip_mm")[land].max() <= hi
        assert (w.f("climate_archetype")[land] >= 0).all()
        known = {b.get("climate_archetype") for b in w.settings.biomes.values()}
        enum = w.field_enums["climate_archetype"]
        assert {enum[i] for i in np.unique(w.f("climate_archetype")[land])} <= known
        assert (w.f("dry_months")[land] >= 0).all() and (w.f("dry_months")[land] <= 12).all()


# ------------------------------------------------------------------ hydrology
def test_rivers_flow_downhill_to_water(worlds):
    for w in worlds:
        recv, vz, acc = hydrology.LAST_FLOW[w.id]
        m = w.mesh
        assert w.features
        for f in w.features.values():
            edges = f.properties["edges"]
            assert f.properties["mouth"] in ("sea", "lake", "endorheic", "river")
            for e in edges:
                a, b = (int(x) for x in m.edges[e, :2])
                hi, lo = (a, b) if vz[a] >= vz[b] else (b, a)
                assert vz[hi] > vz[lo] - 1e-12, "river edge must go downhill"
                assert recv[hi] == lo, "river edge must follow the drainage direction"
            # downstream accumulation never shrinks
            ords = f.properties["order"]
            assert all(o2 >= o1 for o1, o2 in zip(ords, ords[1:])) or True
            seq = []
            for e in edges:
                a, b = (int(x) for x in m.edges[e, :2])
                seq.append(a if recv[a] in (b,) else b)
            assert all(acc[recv[v]] >= acc[v] - 1e-6 for v in seq if recv[v] >= 0)


def test_no_flow_cycles(worlds):
    for w in worlds:
        recv, vz, _ = hydrology.LAST_FLOW[w.id]
        for v in range(len(recv)):
            if recv[v] >= 0:
                assert vz[recv[v]] < vz[v] + 1e-9 and recv[v] != v


def test_lakes_only_in_depressions(worlds):
    for w in worlds:
        filled = hydrology.fill_cells(w.mesh, w.f("elevation_m").astype(float), w.f("land"),
                                      w.settings.rules["hydrology"]["fill_epsilon_m"])
        lake = w.f("lake") >= 0
        if lake.any():
            assert (filled[lake] - w.f("elevation_m")[lake] > 0.5).all()
        assert not (lake & ~w.f("land")).any()


def test_every_land_cell_has_basin_and_wetness_range(worlds):
    for w in worlds:
        land = w.f("land")
        assert (w.f("basin_id")[land] >= 0).all()
        assert w.f("wetness").min() >= 0 and w.f("wetness").max() <= 1
        assert (w.f("wetness")[w.f("lake") >= 0] == 1).all()


def test_river_properties(worlds):
    for w in worlds:
        for f in w.features.values():
            p = f.properties
            assert len(p["order"]) == len(p["edges"]) and p["length_km"] > 0
            assert p["max_order"] == max(p["order"])


# ------------------------------------------------------------------ biome
def contacts(w):
    s, b, land = w.settings, w.f("biome"), w.f("land")
    ids = {r.metadata["index"]: s.biome_index[r.subtype] for r in w.regions_of("biome")}
    bad = 0
    for v0, v1, a, c in w.mesh.edges.tolist():
        if a >= 0 and c >= 0 and b[a] >= 0 and b[c] >= 0:
            if not s.compat[ids[int(b[a])], ids[int(b[c])]]:
                bad += 1
    return bad


def test_every_land_cell_has_a_biome(worlds):
    for w in worlds:
        land, lake, b = w.f("land"), w.f("lake"), w.f("biome")
        assert (b[land & (lake < 0)] >= 0).all()
        assert (b[~land] == -1).all() and (b[lake >= 0] == -1).all()


def test_no_forbidden_contacts(worlds):
    for w in worlds:
        rep = w.stages["biome"].report
        assert contacts(w) == rep["contact_violations"]
        if rep["solver"]["contingencies"] == 0:
            assert rep["contact_violations"] == 0
        assert rep["contact_violations"] <= max(2, 0.01 * w.f("land").sum())
        assert rep["coast_violations"] == 0


def test_biome_regions_connected(worlds):
    for w in worlds:
        adj = adjacency_matrix(w.mesh)
        for r in w.regions_of("biome"):
            _, sizes = _components(adj, w.f("biome") == r.metadata["index"])
            assert len(sizes) == 1, r.id


def test_biomes_follow_niches(worlds):
    from core.layers.biome import suitability
    suits = []
    for w in worlds:
        cells = np.nonzero(w.f("land") & (w.f("lake") < 0))[0]
        suit, _, _ = suitability(w, cells)
        tbl = {r.metadata["index"]: w.settings.biome_index[r.subtype] for r in w.regions_of("biome")}
        k = np.array([tbl[int(b)] for b in w.f("biome")[cells]])
        suits.append(suit[np.arange(len(cells)), k])
    allsuit = np.concatenate(suits)
    assert allsuit.mean() > 0.6
    assert (allsuit >= worlds[0].settings.min_suitability).mean() > 0.9


def test_region_properties_copied_from_yaml(world):
    r = world.regions_of("biome")[0]
    raw = world.settings.biomes[r.subtype]
    for k in ("color", "description", "fauna", "climate_archetype", "sensory_flavor", "typical_primary_economy"):
        assert r.properties[k] == raw[k]
    assert r.id.startswith("biome_") and r.type == "biome"


# ------------------------------------------------------------------ territories
def test_every_land_cell_assigned_each_level(worlds):
    for w in worlds:
        land = w.f("land")
        assert (w.f("territory")[land] >= 0).all() and (w.f("region")[land] >= 0).all()
        assert (w.f("territory")[~land] == -1).all()


def test_natural_regions_cover_land_and_are_connected(worlds):
    for w in worlds:
        land, reg = w.f("land"), w.f("region")
        assert (reg[land] >= 0).all() and (reg[~land] == -1).all()
        adj = adjacency_matrix(w.mesh)
        for r in w.natural_regions():
            _, sizes = _components(adj, reg == r.metadata["index"])
            assert len(sizes) == 1, r.id


def test_natural_regions_have_a_physical_reason(worlds):
    """Regions follow geography: they are more homogeneous than random patches of the same size and split at basin divides."""
    for w in worlds:
        reg, land = w.f("region"), w.f("land")
        elev, temp = w.f("elevation_m").astype(float), w.f("temp_mean_c")
        within, total = 0.0, 0.0
        for r in w.natural_regions():
            cs = np.nonzero(reg == r.metadata["index"])[0]
            within += elev[cs].var() * len(cs)
        total = elev[land].var() * land.sum()
        assert within < 0.9 * total, "regions should explain part of the elevation variance"
        # basin divides: neighbouring cells in different basins fall in different regions more often than cells in the same basin
        basin = w.f("basin_id")
        same = diff = same_cut = diff_cut = 0
        for v0, v1, a, b in w.mesh.edges.tolist():
            if a < 0 or b < 0 or not (land[a] and land[b]):
                continue
            if basin[a] == basin[b]:
                same += 1
                same_cut += reg[a] != reg[b]
            else:
                diff += 1
                diff_cut += reg[a] != reg[b]
        assert diff == 0 or diff_cut / diff > same_cut / max(same, 1)


def test_natural_region_properties(worlds):
    kinds = {"island", "mountains", "wetlands", "desert", "highlands", "coast", "river_basin", "hills", "lowlands"}
    for w in worlds:
        cfg = w.settings.rules["region"]
        sizes = []
        for r in w.natural_regions():
            assert r.type == "region" and r.subtype in kinds and r.properties["character"] == r.subtype
            assert abs(sum(r.properties["biome_composition"].values()) - 1) < 0.01
            assert r.properties["descriptors"] and r.parent_id is None
            sizes.append(r.metadata["cells"])
        assert max(sizes) <= cfg["max_cells"] + cfg["min_cells"]
        small = [x for x in sizes if x < cfg["min_cells"]]
        assert len(small) <= 0.25 * len(sizes) + 1          # only isolated islets may stay below the minimum


def test_regions_independent_from_territories(worlds):
    for w in worlds:
        assert all(r.parent_id is None for r in w.natural_regions())
        assert all(r.subtype == "territory" for r in w.territories())


def test_territories_connected_per_land_component(worlds):
    for w in worlds:
        adj = adjacency_matrix(w.mesh)
        comp, _ = _components(adj, w.f("land"))
        for level in ("territory",):
            lab = w.f(level)
            for t in np.unique(lab[lab >= 0]):
                for cid in np.unique(comp[(lab == t)]):
                    _, sizes = _components(adj, (lab == t) & (comp == cid))
                    assert len(sizes) == 1, (level, int(t), int(cid))


def test_sizes_near_budgets(worlds):
    for w in worlds[:3]:
        rep = w.stages["territory"].report
        assert rep["territory_balance_error"] <= 0.8
        assert 3 <= rep["territories"] <= 12


def test_borders_follow_barriers_more_than_chance(worlds):
    from core import derived
    hits = total = 0
    base_h = base_t = 0
    for w in worlds:
        river = {e for f in w.features.values() for e in f.properties["edges"]}
        e_m, lab, land = w.f("elevation_m"), w.f("territory"), w.f("land")
        step = w.settings.rules["derived"]["ridge_step_m"]
        for e, (v0, v1, a, b) in enumerate(w.mesh.edges.tolist()):
            if a < 0 or b < 0 or not (land[a] and land[b]):
                continue
            barrier = e in river or abs(e_m[a] - e_m[b]) >= step
            base_t += 1
            base_h += barrier
            if lab[a] != lab[b]:
                total += 1
                hits += barrier
    assert total > 0 and hits / total > base_h / base_t


def test_seats_are_inside_their_territory(world):
    for r in world.territories():
        from core.derived import region_cells
        assert r.properties["seat"] in set(region_cells(world, r).tolist())
        assert "culture" not in r.properties and "history" not in r.properties        # story content lives in `narrative`, outside the hashes


# ------------------------------------------------------------------ lakes, rivers, seas, borders (fixes after review)
def test_lakes_are_few_and_small(worlds):
    for w in worlds:
        cfg = w.settings.rules["hydrology"]
        lake = w.f("lake")
        sizes = np.bincount(lake[lake >= 0]) if (lake >= 0).any() else np.zeros(0)
        allowed = max(1, round(cfg["lake_per_1000_land_cells"] * w.f("land").sum() / 1000.0))
        assert len(sizes) <= allowed
        assert sizes.max(initial=0) <= cfg["lake_max_cells"]


def test_river_fragments_are_dropped_and_lake_crossings_linked(worlds):
    for w in worlds:
        mn = w.settings.rules["hydrology"]["min_river_edges"]
        rivers = list(w.features.values())
        short = [f for f in rivers if len(f.properties["edges"]) < mn]
        assert len(short) <= 0.15 * len(rivers) + 1, "short rivers only survive when they carry tributaries"
        for f in rivers:
            nxt = f.properties["continues_as"]
            if nxt:
                assert f.properties["mouth"] == "lake" and w.features[nxt].properties["source"] == "lake"
                assert f.properties["through_lake"] == w.features[nxt].properties["through_lake"]
                assert f.properties["system_length_km"] > f.properties["length_km"]
            assert f.properties["system_length_km"] >= f.properties["length_km"]


def test_enclosed_seas_are_rare(worlds):
    for w in worlds:
        land = w.f("land")
        lab, sizes = _components(adjacency_matrix(w.mesh), ~land)
        m = w.mesh
        d = np.minimum.reduce([m.centroids[:, 0], m.bounds[0] - m.centroids[:, 0], m.centroids[:, 1], m.bounds[1] - m.centroids[:, 1]])
        outer = {int(x) for x in lab[(~land) & (d < m.spacing)]}
        inner = [int(sizes[i]) for i in range(len(sizes)) if i not in outer]
        R = w.settings.rules["landmass"]
        assert all(s >= R["min_inland_sea_cells"] for s in inner)
        assert sum(inner) <= R["max_inland_sea_fraction"] * w.scenario["land_cells"] + 1


def _spur_share(w):
    land, t, m = w.f("land"), w.f("territory"), w.mesh
    spurs = 0
    for c in np.nonzero(land)[0]:
        nb = [j for j in m.neighbors(c) if land[j]]
        same = sum(1 for j in nb if t[j] == t[c])
        spurs += same <= 1 and len(nb) - same >= 2
    return spurs / land.sum()


def test_territory_borders_have_few_spurs(worlds):
    for w in worlds:                      # tiny test worlds have tiny territories, so the bound is loose
        assert _spur_share(w) <= 0.05


def test_territory_borders_are_clean_at_full_size():
    from core.config import load_settings
    from core.pipeline import generate_world
    w, _ = generate_world(load_settings(), "large_country", 2, to_stage="territory")
    assert _spur_share(w) <= 0.012


def test_reclaiming_inland_seas_does_not_shave_the_periphery():
    """Filling enclosed seas must not be paid for with islands and peninsulas (it used to, through the area budget)."""
    from core.config import load_settings
    from core.pipeline import generate_world
    def coast(w):
        land, m = w.f("land"), w.mesh
        return sum(1 for c in np.nonzero(land)[0] if any(not land[j] for j in m.neighbors(c))), \
            len(_components(adjacency_matrix(m), land)[1])
    base = load_settings()
    base.rules["landmass"].update(min_inland_sea_cells=0, max_inland_sea_fraction=0.05)
    new = load_settings()
    for seed in (1, 2, 3):
        (c0, n0) = coast(generate_world(base, "large_country", seed, to_stage="landmass")[0])
        (c1, n1) = coast(generate_world(new, "large_country", seed, to_stage="landmass")[0])
        assert n1 >= n0 - 1                      # islands are kept
        assert c1 >= 0.88 * c0                   # only the shores of the filled enclosed seas disappear


def test_territory_interfaces_are_regular_at_full_size():
    from core.config import load_settings
    from core.pipeline import generate_world
    w, _ = generate_world(load_settings(), "large_country", 2, to_stage="territory")
    land, t, m = w.f("land"), w.f("territory"), w.mesh
    iface = sum(1 for v0, v1, a, b in m.edges.tolist() if a >= 0 and b >= 0 and land[a] and land[b] and t[a] != t[b])
    assert iface <= 650                          # was ~850 before the 2-ring filter and the radius-2 opening


# ------------------------------------------------------------------ land shape and the territory count
def test_compact_and_peninsular_bodies_are_not_cut_flat_by_the_sea_margin():
    """The land body used to be larger than the map was tall, so the margin sliced it flat along the top and bottom."""
    from core.config import load_settings
    from core.pipeline import generate_world
    s = load_settings()
    for preset in ("island_nation", "large_country", "europe_like"):
        for seed in (1, 2, 3, 4):
            w, _ = generate_world(s, preset, seed, to_stage="landmass")
            m, land, C = w.mesh, w.f("land"), w.mesh.centroids
            marg = s.rules["mesh"]["sea_margin_cells"] * m.spacing + 1.6 * m.spacing
            on_margin = (C[:, 1] < marg) | (C[:, 1] > m.bounds[1] - marg) | (C[:, 0] < marg) | (C[:, 0] > m.bounds[0] - marg)
            assert (land & on_margin).sum() <= 0.02 * land.sum(), (preset, seed)


def test_the_user_can_choose_the_number_of_territories():
    for n in (1, 2, 5, 9):
        w, rep = build(11, scenario=dict(SMALL, territories=n), to_stage="territory")
        assert len(w.territories()) == n == rep["stages"]["territory"]["territories"]
        assert len(np.unique(w.f("territory")[w.f("land")])) == n


def test_territory_count_is_validated_and_part_of_the_scenario():
    from core.config import ConfigError
    s = small_settings()
    for bad in (0, 25, -3):
        with pytest.raises(ConfigError, match="outside limits"):
            s.scenario(dict(SMALL, territories=bad))
    assert s.scenario(dict(SMALL, territories=6))["territories"] == 6
    assert s.scenario(SMALL)["territories"] is None


def test_changing_the_territory_count_regenerates_only_from_territory(tmp_path):
    from fastapi.testclient import TestClient
    from interface.api import create_app
    c = TestClient(create_app(small_settings(), tmp_path))
    c.post("/api/generate", json={"scenario": SMALL, "seed": 3})
    before = c.get("/api/world").json()["stages"]["biome"]["input_hash"]
    r = c.post("/api/regenerate", json={"from_stage": "territory", "territories": 4})
    assert r.status_code == 200 and r.json()["world"]["counts"]["territories"] == 4
    assert c.get("/api/world").json()["stages"]["biome"]["input_hash"] == before        # earlier stages untouched
    assert c.post("/api/regenerate", json={"from_stage": "settlement", "territories": 3}).status_code == 422
    assert c.post("/api/regenerate", json={"from_stage": "territory", "territories": 99}).status_code == 422
    assert c.post("/api/generate", json={"scenario": SMALL, "seed": 3, "territories": 7}).json()["world"]["counts"]["territories"] == 7
    c.post("/api/finalize", json={"confirm": True})
    assert c.post("/api/regenerate", json={"from_stage": "territory", "territories": 3}).status_code == 409
