"""World lookups and per-entity facts for the narrative layers.

`WorldIndex` precomputes cheap lookups once per run. `Facts` describes one entity (territory, region, settlement or route):
the cells it covers, the neighborhood that counts as "nearby", and measured properties of that neighborhood. Requirements and
boosts (core/narrative/requirements.py) are evaluated against Facts, so every narrative statement is grounded in the world.
"""
from __future__ import annotations

import math
from functools import cached_property

import numpy as np
from scipy.spatial import cKDTree

from core.config import RELIEF_ORDER
from core.layers.climate import latitude_of
from core.layers.landmass import _components, adjacency_matrix

COMPASS = ["east", "north-east", "north", "north-west", "west", "south-west", "south", "south-east"]


def compass(dx: float, dy: float) -> str:
    """Compass direction of a vector in map coordinates (y grows downward, so north is -y)."""
    ang = math.degrees(math.atan2(-dy, dx)) % 360
    return COMPASS[int((ang + 22.5) // 45) % 8]


def jr(v, nd=2):
    return round(float(v), nd)


class WorldIndex:
    def __init__(self, world):
        self.world = world
        self.mesh = world.mesh
        self.F = world.fields
        S = world.settings
        self.rules = S.narrative_rules
        self.th = self.rules["thresholds"]
        self.n = self.mesh.n_cells
        self.nbl = self.mesh.neighbor_lists()
        self.land = self.F["land"]
        self.lake = self.F["lake"] >= 0
        self.C = self.mesh.centroids
        self.spacing = self.mesh.spacing
        self.km = self.mesh.km_per_unit
        self.lat = latitude_of(world)
        self.tree = cKDTree(self.C)
        # land components (islands)
        lab, sizes = _components(adjacency_matrix(self.mesh), self.land)
        self.comp, self.comp_sizes = lab, sizes
        land_idx = np.nonzero(self.land)[0]
        self.land_idx = land_idx
        self.land_tree = cKDTree(self.C[land_idx]) if len(land_idx) else None
        self.land_center = self.C[land_idx].mean(axis=0) if len(land_idx) else np.zeros(2)
        # coast
        self.coastal = np.zeros(self.n, dtype=bool)
        self.sea_frac = np.zeros(self.n)
        for c in land_idx.tolist():
            ns = sum(1 for j in self.nbl[c] if not self.land[j])
            self.coastal[c] = ns > 0
            self.sea_frac[c] = ns / max(len(self.nbl[c]), 1)
        # rivers
        self.river_of_cell: dict[int, dict[str, int]] = {}
        self.river_cell_edges: dict[str, set[int]] = {}
        self.waterfall: dict[int, tuple[str, float]] = {}
        wf = float(self.th["waterfall_drop_m"])
        elev = self.F["elevation_m"].astype(float)
        for r in sorted(world.features.values(), key=lambda r: r.id):
            cells = set()
            for e, o in zip(r.properties["edges"], r.properties["order"]):
                a, b = (int(x) for x in self.mesh.edges[e, 2:4])
                for c in (a, b):
                    if c >= 0:
                        cells.add(c)
                        d = self.river_of_cell.setdefault(c, {})
                        d[r.id] = max(d.get(r.id, 0), int(o))
                if a >= 0 and b >= 0 and abs(elev[a] - elev[b]) >= wf and max(self.F["relief_class"][a], self.F["relief_class"][b]) >= 1:
                    hi = a if elev[a] >= elev[b] else b
                    self.waterfall[hi] = (r.id, float(abs(elev[a] - elev[b])))
            self.river_cell_edges[r.id] = cells
        # tables of entities
        self.biome_by_idx = {r.metadata["index"]: r for r in world.regions_of("biome")}
        self.region_by_idx = {r.metadata["index"]: r for r in world.natural_regions()}
        self.territory_by_idx = {r.metadata["index"]: r for r in world.territories()}
        self.lake_id = {r.metadata["index"]: r.id for r in world.regions_of("lake")}
        self.point_at = {p.properties["cell"]: p for p in world.points.values()}
        self.routes_of: dict[str, list] = {}
        for rt in sorted(world.routes.values(), key=lambda r: r.id):
            for end in ("from", "to"):
                self.routes_of.setdefault(rt.properties[end], []).append(rt)
        self.capital_of: dict[str, str] = {}
        for p in world.points.values():
            for t in p.properties.get("titles", []):
                if t["title"] == "territory_capital":
                    self.capital_of[t["territory"]] = p.id
        self.volcanoes = list(world.stages["relief"].report.get("volcanoes", [])) if "relief" in world.stages else []
        self.pass_cells: dict[int, tuple[str, dict]] = {}
        self.crossings: list[tuple[str, dict, int]] = []
        for rt in world.routes.values():
            for ps in rt.properties.get("passes", []):
                self.pass_cells[ps["cell"]] = (rt.id, ps)
            for cr in rt.properties.get("crossings", []):
                c = int(self.tree.query(cr["position"])[1])
                self.crossings.append((rt.id, cr, c))
        self.groups = {k: set(v) for k, v in self.rules["biome_groups"].items()}
        self.fauna_rules = self.rules["fauna"]
        self.settings_biomes = S.biomes
        self.hills = RELIEF_ORDER.index("hills")
        self._valley = None
        self.border_pairs = None

    @property
    def valley_depth(self) -> np.ndarray:
        """How far below its surroundings (3 rings) each land cell lies."""
        if self._valley is None:
            elev = self.F["elevation_m"].astype(float)
            out = np.zeros(self.n)
            for c in self.land_idx.tolist():
                seen = {c}
                fr = [c]
                for _ in range(3):
                    nx = []
                    for x in fr:
                        for j in self.nbl[x]:
                            if j not in seen and self.land[j]:
                                seen.add(j)
                                nx.append(j)
                    fr = nx
                out[c] = float(np.mean(elev[list(seen)])) - elev[c]
            self._valley = out
        return self._valley

    def territory_pairs(self):
        if self.border_pairs is None:
            from core import derived
            self.border_pairs = derived.border_table(self.world, "territory")["pair"]
        return self.border_pairs

    def cells_of(self, ent) -> np.ndarray:
        if ent.type in ("territory", "region"):
            return np.nonzero(self.F[ent.type] == ent.metadata["index"])[0]
        if ent.type == "settlement":
            return np.array([ent.properties["cell"]])
        return np.array(ent.properties["cells"])

    def expand(self, cells, rings: int) -> np.ndarray:
        seen = set(int(c) for c in cells)
        fr = list(seen)
        for _ in range(rings):
            nx = []
            for x in fr:
                for j in self.nbl[x]:
                    if j not in seen:
                        seen.add(j)
                        nx.append(j)
            fr = nx
        return np.array(sorted(seen))

    def pos(self, c):
        return [jr(self.C[c][0]), jr(self.C[c][1])]


class Facts:
    """Everything the requirements may ask about one entity."""

    def __init__(self, W: WorldIndex, ent):
        self.W, self.e, self.etype = W, ent, ent.type
        self.core = W.cells_of(ent)
        rings = int(W.rules["influence"][self.etype])
        self.area = W.expand(self.core, rings)
        self.center = W.C[self.core].mean(axis=0)
        self.is_sea_route = ent.type == "route" and ent.subtype == "sea_route"
        land = W.land
        self.core_land = self.core[land[self.core]]
        self.area_land = self.area[land[self.area]]
        self.clim = self.core_land if len(self.core_land) else (self.area_land if len(self.area_land) else self.core)
        self.area_set = set(self.area.tolist())
        self.core_set = set(self.core.tolist())

    # ---------------------------------------------------------------- measured properties
    def _mean(self, name, cells=None):
        a = self.W.F[name][self.clim if cells is None else cells]
        return float(np.mean(a)) if len(a) else 0.0

    @cached_property
    def temp(self): return self._mean("temp_mean_c")
    @cached_property
    def precip(self): return self._mean("precip_mm")
    @cached_property
    def dry_months(self): return self._mean("dry_months")
    @cached_property
    def amplitude(self): return self._mean("temp_amplitude_c")
    @cached_property
    def elev(self): return self._mean("elevation_m")
    @cached_property
    def slope(self): return self._mean("slope")
    @cached_property
    def wetness(self): return self._mean("wetness")
    @cached_property
    def latitude(self): return float(np.mean(self.W.lat[self.core]))

    def res(self, name, cells=None):
        a = self.W.F["res_" + name][self.area_land if cells is None else cells]
        return a

    @cached_property
    def relief_share(self):
        rc = self.W.F["relief_class"][self.clim]
        return {RELIEF_ORDER[i]: float((rc == i).mean()) for i in range(len(RELIEF_ORDER))} if len(rc) else {}

    @cached_property
    def biome_counts(self) -> dict[int, int]:
        out: dict[int, int] = {}
        for b in self.W.F["biome"][self.area_land]:
            if b >= 0:
                out[int(b)] = out.get(int(b), 0) + 1
        return out

    @cached_property
    def biome_subtype_share(self) -> dict[str, float]:
        tot = max(sum(self.biome_counts.values()), 1)
        out: dict[str, float] = {}
        for b, n in self.biome_counts.items():
            sub = self.W.biome_by_idx[b].subtype
            out[sub] = out.get(sub, 0.0) + n / tot
        return out

    def group_share(self, group: str) -> float:
        return sum(v for k, v in self.biome_subtype_share.items() if k in self.W.groups[group])

    @cached_property
    def territories_in_area(self) -> dict[int, int]:
        out: dict[int, int] = {}
        for t in self.W.F["territory"][self.area_land]:
            if t >= 0:
                out[int(t)] = out.get(int(t), 0) + 1
        return out

    @cached_property
    def own_territory(self):
        if self.etype == "territory":
            return self.e
        if self.etype == "settlement":
            return self.W.world.regions.get(self.e.properties.get("territory"))
        t = self.W.F["territory"][self.core_land]
        if not len(t):
            return None
        vals, cnt = np.unique(t[t >= 0], return_counts=True)
        return self.W.territory_by_idx[int(vals[cnt.argmax()])] if len(vals) else None

    def settlements_inside(self) -> list:
        if self.etype in ("territory", "region"):
            return [p for p in self.W.world.points.values() if p.properties.get(self.etype) == self.e.id]
        if self.etype == "settlement":
            return [self.e]
        out = []
        for end in ("from", "to"):
            out.append(self.W.world.points[self.e.properties[end]])
        return out

    def routes_touching(self) -> list:
        if self.etype == "route":
            return [self.e]
        if self.etype == "settlement":
            return list(self.W.routes_of.get(self.e.id, []))
        cells = self.core_set
        return [r for r in self.W.world.routes.values() if r.subtype != "sea_route" and any(c in cells for c in r.properties["cells"])]
