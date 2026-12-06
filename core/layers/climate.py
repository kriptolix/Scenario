"""Layer 3: climate, heuristic and not a simulation (spec 10.4)."""
from __future__ import annotations

import numpy as np

from core.config import RELIEF_ORDER, WIND_VECTORS
from models.biome import climate_archetypes
from models.field import RAIN_REGIME_ENUM, coerce

NAME = "climate"


def latitude_of(world) -> np.ndarray:
    """Latitude is linear in map y across the scenario latitude range (north at the top)."""
    lo, hi = world.scenario["latitude"]
    H = world.mesh.bounds[1]
    y = world.mesh.centroids[:, 1]
    return hi - (y / H) * (hi - lo)


def _interp_curve(x: np.ndarray, curve) -> np.ndarray:
    c = np.array(curve, dtype=float)
    return np.interp(x, c[:, 0], c[:, 1])


def rain_regime_field(world, lat: np.ndarray) -> np.ndarray:
    R = world.settings.rules["climate"]
    scen = world.scenario["rain_regime"]
    reg = np.zeros(len(lat), dtype=np.int8)                      # uniform
    if scen == "summer_wet":
        reg[:] = RAIN_REGIME_ENUM.index("summer_wet")
    elif scen == "winter_wet_south":
        reg[lat <= float(R["winter_wet_max_lat"])] = RAIN_REGIME_ENUM.index("winter_wet")
    reg[np.abs(lat) < float(R["tropical_uniform_lat"])] = 0       # near the equator rain is not seasonal
    return reg


def archetype_field(rules: list[dict], enum: list[str], temp, precip, dry, relief_cls, regime, volcanic) -> np.ndarray:
    n = len(temp)
    out = np.full(n, -1, dtype=np.int8)
    for rule in rules:
        m = np.ones(n, dtype=bool)
        if "temp" in rule:
            m &= (temp >= rule["temp"][0]) & (temp <= rule["temp"][1])
        if "precip" in rule:
            m &= (precip >= rule["precip"][0]) & (precip <= rule["precip"][1])
        if "dry_months" in rule:
            m &= (dry >= rule["dry_months"][0]) & (dry <= rule["dry_months"][1])
        if "relief" in rule:
            m &= np.isin(relief_cls, [RELIEF_ORDER.index(r) for r in rule["relief"]])
        if "rain_regime" in rule:
            m &= regime == RAIN_REGIME_ENUM.index(rule["rain_regime"])
        if "volcanic" in rule:
            m &= volcanic == bool(rule["volcanic"])
        out[m & (out < 0)] = enum.index(rule["archetype"])
    out[out < 0] = enum.index(rules[-1]["archetype"])
    return out


def run(world, rng, ctx) -> dict:
    mesh, S = world.mesh, world.settings
    R = S.rules["climate"]
    n = mesh.n_cells
    C = mesh.centroids
    land = world.f("land")
    elev = world.f("elevation_m").astype(float)
    coast = world.f("coast_distance_km")
    lat = latitude_of(world)

    # --- temperature: sea-level value by latitude minus the lapse rate, small maritime moderation
    eq, pole = R["sea_level_temp_c"]["equator"], R["sea_level_temp_c"]["pole"]
    sea_t = pole + (eq - pole) * np.cos(np.radians(np.abs(lat))) ** float(R["temp_lat_exponent"])
    height_km = np.maximum(elev, 0) / 1000.0
    moderation = float(R["sea_moderation"]["delta_c"]) * np.exp(-np.maximum(coast, 0) / float(R["sea_moderation"]["decay_km"]))
    temp = sea_t - float(R["lapse_rate_c_per_km"]) * height_km + np.where(land, moderation, 0.0)
    cont = np.clip(np.maximum(coast, 0) / float(R["continental_km"]), 0, 1)
    amp = R["seasonal_amplitude_c"]["coastal"] + (R["seasonal_amplitude_c"]["continental"] - R["seasonal_amplitude_c"]["coastal"]) * cont
    amp = amp * (0.35 + 0.65 * np.cos(np.radians(np.abs(lat))))      # seasons fade toward the equator

    # --- moisture: process cells in order along the prevailing wind
    wind = np.array(WIND_VECTORS[world.scenario["wind"]["prevailing"]])
    proj = C @ wind
    order = np.argsort(proj, kind="stable")
    ptr, idx = mesh.nbr_ptr, mesh.nbr_idx
    M = R["moisture"]
    decay, oro_gain, shadow = float(M["decay_per_cell"]), float(M["orographic_gain"]), float(M["rain_shadow_loss"])
    moisture = np.ones(n)
    oro_rain = np.zeros(n)             # millimetres gained on windward slopes
    base_mm = _interp_curve(np.abs(lat), R["precip_by_latitude"])
    mm_per_m = float(R["orographic_mm_per_100m"]) / 100.0
    elev_l = np.where(land, elev, 0.0).tolist()
    land_l = land.tolist()
    proj_l = proj.tolist()
    ptr_l, idx_l = ptr.tolist(), idx.tolist()
    mois = [1.0] * n
    for c in order.tolist():
        if not land_l[c]:
            mois[c] = 1.0
            continue
        ups = [j for j in idx_l[ptr_l[c]:ptr_l[c + 1]] if proj_l[j] < proj_l[c]]
        if not ups:                                  # no upwind neighbor (map edge): treat as sea air
            m_up, e_up = 1.0, elev_l[c]
        else:
            m_up = sum(mois[j] for j in ups) / len(ups)
            e_up = sum(elev_l[j] for j in ups) / len(ups)
        m = m_up * (1.0 - decay)
        delta = elev_l[c] - e_up
        if delta > 0:                                # windward slope: orographic rain, the air dries
            rain = oro_gain * mm_per_m * delta * m_up
            oro_rain[c] = rain
            m *= max(0.0, 1.0 - oro_gain * delta / 1500.0)
        elif delta < 0:                              # leeward descent: rain shadow
            m *= 1.0 - shadow * min(1.0, (-delta / 400.0) ** 2)
        mois[c] = max(0.0, min(1.0, m))
    moisture = np.array(mois)

    floor = float(R["precip_floor"])
    regime0 = rain_regime_field(world, lat)
    gain = np.array([R["regime_precip_gain"][k] for k in RAIN_REGIME_ENUM])[regime0]
    precip = base_mm * gain * (floor + (1 - floor) * moisture * float(R["maritime_gain"])) + oro_rain
    lo, hi = R["precip_range_mm"]
    precip = np.clip(precip, lo, hi)
    precip = np.where(land, precip, 0.0)

    # --- regime and dry months through a monotone configured curve
    regime = rain_regime_field(world, lat)
    offsets = np.array([R["regime_dry_offset"][k] for k in RAIN_REGIME_ENUM])
    curve = R["dry_months_curve"]
    cx = np.array([p[0] for p in curve], dtype=float)
    assert np.all(np.diff([p[1] for p in curve]) <= 0), "dry_months_curve must be non-increasing"
    dry_f = np.interp(precip, cx, [p[1] for p in curve])
    t0, t1 = R["dry_months_temp_ref_c"]
    dry_f = dry_f * np.clip((temp - t0) / (t1 - t0), float(R["cold_dry_floor"]), 1.0)   # cold air evaporates little
    dry = np.clip(np.round(dry_f + offsets[regime] * np.clip((dry_f) / 6.0, 0, 1)), 0, 12).astype(np.int8)
    dry = np.where(land, dry, 0).astype(np.int8)

    # --- climate archetype from a rule table over temperature, precipitation, dry months and relief
    enum = climate_archetypes(S)
    arch = archetype_field(R["archetype_rules"], enum, temp, precip, dry, world.f("relief_class"), regime, world.f("volcanic"))

    world.fields["temp_mean_c"] = coerce("temp_mean_c", temp)
    world.fields["temp_amplitude_c"] = coerce("temp_amplitude_c", amp)
    world.fields["precip_mm"] = coerce("precip_mm", precip)
    world.fields["dry_months"] = coerce("dry_months", dry)
    world.fields["rain_regime"] = coerce("rain_regime", regime)
    world.field_enums["rain_regime"] = list(RAIN_REGIME_ENUM)
    world.fields["climate_archetype"] = coerce("climate_archetype", arch)
    world.field_enums["climate_archetype"] = enum
    L = land
    counts = {enum[i]: int(((arch == i) & L).sum()) for i in range(len(enum))}
    return {"temp_range_c": [float(temp[L].min()), float(temp[L].max())],
            "precip_range_mm": [float(precip[L].min()), float(precip[L].max())],
            "mean_precip_mm": float(precip[L].mean()), "archetype_counts": counts,
            "latitude_range": [float(lat.min()), float(lat.max())]}
