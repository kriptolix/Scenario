"""Per-cell field registry (spec 8.3). One value per cell, written by one layer.

Float fields are quantized to a recorded scale at write time, so what is held in
memory is exactly what is saved and what is loaded back.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from core.config import RELIEF_ORDER


@dataclass(frozen=True)
class FieldSpec:
    name: str
    kind: str                 # bool | int | float | enum
    layer: str
    dtype: str = "float64"
    scale: float | None = None
    enum: tuple[str, ...] = ()
    doc: str = ""


RAIN_REGIME_ENUM = ("uniform", "summer_wet", "winter_wet")

FIELD_SPECS: dict[str, FieldSpec] = {s.name: s for s in [
    FieldSpec("land", "bool", "landmass", "bool"),
    FieldSpec("coast_distance_km", "float", "landmass", scale=0.01, doc="negative at sea"),
    FieldSpec("elevation_m", "int", "relief", "int16"),
    FieldSpec("relief_class", "enum", "relief", "int8", enum=tuple(RELIEF_ORDER)),
    FieldSpec("slope", "float", "relief", scale=0.001),
    FieldSpec("volcanic", "bool", "relief", "bool"),
    FieldSpec("temp_mean_c", "float", "climate", scale=0.01),
    FieldSpec("temp_amplitude_c", "float", "climate", scale=0.01),
    FieldSpec("precip_mm", "float", "climate", scale=1.0),
    FieldSpec("dry_months", "int", "climate", "int8"),
    FieldSpec("rain_regime", "enum", "climate", "int8", enum=RAIN_REGIME_ENUM),
    FieldSpec("climate_archetype", "enum", "climate", "int8"),     # enum labels filled from biomes.yaml
    FieldSpec("flow_accum", "float", "hydrology", scale=0.01),
    FieldSpec("basin_id", "int", "hydrology", "int32"),
    FieldSpec("wetness", "float", "hydrology", scale=0.001),
    FieldSpec("endorheic", "bool", "hydrology", "bool", doc="extension: closed-basin flag (spec 10.5.4)"),
    FieldSpec("lake", "int", "hydrology", "int32", doc="extension: index into the region table, -1 = none"),
    FieldSpec("biome", "int", "biome", "int32", doc="index into the biome region table, -1 = sea or lake"),
    FieldSpec("res_ore", "float", "resources", scale=0.001, doc="ore and stone, 0..1"),
    FieldSpec("res_timber", "float", "resources", scale=0.001),
    FieldSpec("res_game", "float", "resources", scale=0.001, doc="hunting and herding"),
    FieldSpec("res_fish", "float", "resources", scale=0.001, doc="also defined over sea cells near the coast"),
    FieldSpec("res_salt", "float", "resources", scale=0.001),
    FieldSpec("res_fertile_land", "float", "resources", scale=0.001),
    FieldSpec("territory", "int", "territory", "int32", doc="-1 = sea"),
    FieldSpec("region", "int", "region", "int32", doc="natural geographic region, -1 = sea"),
]}

LAYER_FIELDS: dict[str, list[str]] = {}
for _s in FIELD_SPECS.values():
    LAYER_FIELDS.setdefault(_s.layer, []).append(_s.name)


def quantize(values: np.ndarray, scale: float) -> np.ndarray:
    return np.round(np.asarray(values, dtype=np.float64) / scale) * scale


def coerce(name: str, values: np.ndarray, enum_override: tuple[str, ...] | None = None) -> np.ndarray:
    """Cast to the declared dtype, quantizing floats."""
    spec = FIELD_SPECS.get(name)
    arr = np.asarray(values)
    if spec is None:
        return arr
    if spec.kind == "float":
        return quantize(arr, spec.scale)
    if spec.kind == "bool":
        return arr.astype(bool)
    return arr.astype(spec.dtype)
