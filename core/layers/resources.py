"""Layer 6: raw resources per cell, each in 0..1 (ore, timber, game, fish, salt, fertile land)."""
from __future__ import annotations

import numpy as np

from core.config import RELIEF_ORDER
from core.noise import fractal_noise
from models.field import coerce

NAME = "resources"
RESOURCES = ("ore", "timber", "game", "fish", "salt", "fertile_land")


def _smooth_step(x, lo, soft):
    return np.clip((x - lo) / max(soft, 1e-9), 0.0, 1.0)


def run(world, rng, ctx) -> dict:
    mesh, S = world.mesh, world.settings
    R = S.rules["resources"]
    F = world.fields
    n = mesh.n_cells
    C = mesh.centroids
    land = F["land"]
    lake = F["lake"] >= 0
    solid = land & ~lake
    sp = mesh.spacing
    nbr = mesh.neighbor_lists()
    km_cell = sp * mesh.km_per_unit

    # ---- per-cell biome factors
    bio_tbl = {r.metadata["index"]: R["biome_factors"][r.subtype] for r in world.regions_of("biome")}
    timber_f, game_f, soil_f = np.zeros(n), np.zeros(n), np.zeros(n)
    for c in np.nonzero(solid)[0]:
        f = bio_tbl.get(int(F["biome"][c]))
        if f:
            timber_f[c], game_f[c], soil_f[c] = f["timber"], f["game"], f["soil"]

    # ---- rivers and lakes proximity
    river_cell = np.zeros(n, dtype=bool)
    river_order = np.zeros(n)
    for f in world.features.values():
        for e, o in zip(f.properties["edges"], f.properties["order"]):
            for c in mesh.edges[e, 2:4]:
                if c >= 0:
                    river_cell[c] = True
                    river_order[c] = max(river_order[c], o)
    near_river, near_lake = river_cell.copy(), lake.copy()
    for c in np.nonzero(land)[0].tolist():
        for j in nbr[c]:
            near_river[c] |= river_cell[j]
            near_lake[c] |= lake[j]

    # ---- fertile land: soil quality x growing season x slope, bonus on floodplains
    SO = R["soil"]
    t0, t1 = SO["growing_temp_c"]
    p0, p1 = SO["growing_precip_mm"]
    season = np.clip((F["temp_mean_c"] - t0) / (t1 - t0), 0, 1) * np.clip((F["precip_mm"] - p0) / (p1 - p0), 0.15, 1)
    fertile = soil_f * season * (1 - SO["slope_penalty"] * F["slope"])
    fertile = fertile + SO["floodplain_bonus"] * (near_river | near_lake) * (soil_f > 0.1)
    fertile = np.where(F["wetness"] > SO["waterlogged_wetness"], fertile * 0.3, fertile)
    fertile = np.where(solid, np.clip(fertile, 0, 1), 0.0)

    # ---- timber and game follow the biome, thinned by altitude and cold; game also likes water
    cold = np.clip((F["temp_mean_c"] + 10) / 20, 0.2, 1.0)
    timber = np.where(solid, np.clip(timber_f * (1 - 0.5 * F["slope"]) * np.where(F["relief_class"] >= 3, 0.5, 1.0), 0, 1), 0.0)
    game = np.where(solid, np.clip(game_f * (0.75 + 0.25 * cold) * (1 + 0.15 * near_river), 0, 1), 0.0)

    # ---- ore: districts of veins in rough country
    OR = R["ore"]
    rw = np.array([OR["relief_weight"][k] for k in RELIEF_ORDER])[F["relief_class"]]
    rw = rw * np.where(F["volcanic"], OR["volcanic_boost"], 1.0)
    noise = fractal_noise(C, rng, wavelength=OR["noise_scale_cells"] * sp, octaves=3)
    vein = _smooth_step(noise, OR["vein_threshold"], OR["vein_softness"])
    ore = np.where(solid, np.clip(rw * vein, 0, 1), 0.0)

    # ---- fish: coastal waters, lakes and rivers
    FI = R["fish"]
    coast_cells = -F["coast_distance_km"] / km_cell                       # sea distance in cells (positive at sea)
    sea = ~land
    cold_sea = 1 + FI["cold_boost"] * np.clip((15 - F["temp_mean_c"]) / 15, 0, 1)
    fish = np.where(sea, np.clip(1 - np.maximum(coast_cells, 0) / FI["sea_reach_cells"], 0, 1) ** 1.2 * cold_sea, 0.0)
    fish = np.clip(fish, 0, 1)
    for c in np.nonzero(land)[0].tolist():
        wet = [fish[j] for j in nbr[c] if sea[j]]
        if wet:
            fish[c] = 0.9 * float(np.mean(wet))
    fish = np.where(lake, FI["lake"], fish)
    fish = np.maximum(fish, np.where(near_lake & ~lake, FI["lake_shore"], 0.0))
    fish = np.maximum(fish, np.where(river_cell & solid, np.minimum(FI["river_max"], FI["river_per_order"] * river_order), 0.0))

    # ---- salt: flats, evaporation pans on warm dry coasts, sparse rock-salt domes
    SA = R["salt"]
    salt = np.where(F["endorheic"], SA["endorheic"], 0.0)
    coastal_land = np.array([land[c] and any(not land[j] for j in nbr[c]) for c in range(n)])
    dry = np.clip(1 - F["precip_mm"] / SA["evaporation_precip_mm"], 0, 1)
    pan = SA["evaporation_max"] * dry * (F["temp_mean_c"] >= SA["evaporation_min_temp_c"]) * coastal_land
    salt = np.maximum(salt, pan)
    nz = fractal_noise(C, rng, wavelength=SA["noise_scale_cells"] * sp, octaves=2)
    dome = (nz > SA["rock_salt_threshold"] - 0.5) & np.isin(F["relief_class"], [1, 2]) & solid
    salt = np.maximum(salt, np.where(dome, SA["rock_salt_value"], 0.0))
    salt = np.where(F["endorheic"] & lake, SA["endorheic"], salt)
    salt = np.where(land, np.clip(salt, 0, 1), 0.0)

    vals = {"ore": ore, "timber": timber, "game": game, "fish": fish, "salt": salt, "fertile_land": fertile}
    for k, v in vals.items():
        world.fields["res_" + k] = coerce("res_" + k, v)
    rep = {}
    for k, v in vals.items():
        a = v[land] if k != "fish" else v
        rep[k] = {"mean": round(float(a.mean()), 3), "max": round(float(a.max()), 3),
                  "cells_over_half": int((v[land] >= 0.5).sum())}
    return {"resources": rep}
