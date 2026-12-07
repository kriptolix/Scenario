"""Configuration loading and validation (spec section 9).

All problems found in the YAML files are collected and reported together in a
single ConfigError, so the user can fix everything in one pass.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, ValidationError, field_validator, model_validator

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
RELIEF_ORDER = ["lowland", "hills", "highland", "mountain", "high_mountain"]
RAIN_REGIMES = ["uniform", "summer_wet", "winter_wet"]
STAGES = ["mesh", "landmass", "relief", "climate", "hydrology", "biome", "resources", "region", "territory", "settlement", "routes"]


class ConfigError(Exception):
    def __init__(self, problems: list[str]):
        self.problems = list(problems)
        super().__init__("Invalid configuration:\n  - " + "\n  - ".join(self.problems))


# ----------------------------------------------------------------- pydantic models
class LandmassSpec(BaseModel):
    model_config = ConfigDict(extra="allow")
    archetype: str = "compact"
    main_islands: list[int] = [1, 2]
    island_fraction_max: float = 0.05

    @field_validator("archetype")
    @classmethod
    def _arch(cls, v):
        if v not in ("arc", "compact", "peninsular"):
            raise ValueError(f"unknown landmass archetype '{v}'")
        return v

    @field_validator("main_islands")
    @classmethod
    def _mi(cls, v):
        if len(v) != 2 or v[0] > v[1] or v[0] < 1:
            raise ValueError("main_islands must be [min, max] with 1 <= min <= max")
        return v


class Scenario(BaseModel):
    model_config = ConfigDict(extra="allow")
    name: str = "custom"
    land_km2: float
    land_cells: int
    land_fraction: float
    latitude: list[float]
    landmass: LandmassSpec = LandmassSpec()
    wind: dict[str, Any] = {"prevailing": "west_to_east"}
    rain_regime: str = "uniform"
    territories: int | None = None            # number of territories; None = random within territory.count

    @field_validator("land_km2")
    @classmethod
    def _km(cls, v):
        if v <= 0:
            raise ValueError("land_km2 must be positive")
        return v

    @field_validator("latitude")
    @classmethod
    def _lat(cls, v):
        if len(v) != 2 or v[0] >= v[1] or v[0] < -90 or v[1] > 90:
            raise ValueError("latitude must be [low, high] inside [-90, 90] with low < high")
        return v

    @field_validator("rain_regime")
    @classmethod
    def _rr(cls, v):
        if v not in ("summer_wet", "winter_wet_south", "uniform"):
            raise ValueError(f"unknown rain_regime '{v}'")
        return v

    @model_validator(mode="after")
    def _wind(self):
        if self.wind.get("prevailing") not in WIND_VECTORS:
            raise ValueError(f"unknown prevailing wind '{self.wind.get('prevailing')}'")
        return self


WIND_VECTORS = {
    "west_to_east": (1.0, 0.0), "east_to_west": (-1.0, 0.0),
    "north_to_south": (0.0, 1.0), "south_to_north": (0.0, -1.0),
    "southwest_to_northeast": (0.7071, -0.7071), "northwest_to_southeast": (0.7071, 0.7071),
}


# ----------------------------------------------------------------- helpers
def _load_yaml(path: Path, problems: list[str]) -> dict:
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
        if not isinstance(data, dict):
            problems.append(f"{path.name}: top level must be a mapping")
            return {}
        return data
    except FileNotFoundError:
        problems.append(f"{path.name}: file not found at {path}")
    except yaml.YAMLError as exc:
        problems.append(f"{path.name}: invalid YAML ({exc})")
    return {}


def _range_ok(rng, name, problems, integer=False, lo=None):
    if not (isinstance(rng, (list, tuple)) and len(rng) == 2 and all(isinstance(x, (int, float)) for x in rng)):
        problems.append(f"{name}: expected a [min, max] pair, got {rng!r}")
        return
    if rng[0] > rng[1]:
        problems.append(f"{name}: inverted range {list(rng)}")
    if lo is not None and rng[0] < lo:
        problems.append(f"{name}: minimum {rng[0]} below {lo}")


def localized(value: Any, lang: str = "en") -> str:
    if isinstance(value, dict):
        return str(value.get(lang) or value.get("en") or next(iter(value.values()), ""))
    return str(value)


# ----------------------------------------------------------------- Settings
class Settings:
    """Validated, immutable-by-convention bundle of every configuration file."""

    def __init__(self, biomes: dict, transitions: dict, niche_doc: dict, rules: dict, validate: bool = True,
                 narrative: dict | None = None):
        self.biomes: dict[str, dict] = biomes
        self.transitions: dict[str, dict] = transitions
        self.niche_doc: dict = niche_doc
        self.rules: dict = rules
        # narrative layers: heuristic content tables (name origins, weights, thresholds)
        self.narrative: dict = narrative if narrative is not None else load_narrative_files(DATA_DIR)
        self.biome_ids: list[str] = list(biomes.keys())
        self.biome_index: dict[str, int] = {b: i for i, b in enumerate(self.biome_ids)}
        if validate:
            problems = self.validate()
            if problems:
                raise ConfigError(problems)
        self._build_arrays()

    # -- loading ------------------------------------------------------------
    @classmethod
    def load(cls, data_dir: str | Path | None = None) -> "Settings":
        d = Path(data_dir) if data_dir else DATA_DIR
        problems: list[str] = []
        b = _load_yaml(d / "biomes.yaml", problems)
        t = _load_yaml(d / "transitions.yaml", problems)
        n = _load_yaml(d / "biome_niches.yaml", problems)
        r = _load_yaml(d / "generation_rules.yaml", problems)
        if problems:
            raise ConfigError(problems)
        return cls(b.get("biomes", {}) or {}, t.get("transitions", {}) or {}, n, r, narrative=load_narrative_files(d))

    @classmethod
    def from_snapshot(cls, snap: dict) -> "Settings":
        return cls(snap["biomes"], snap["transitions"], snap["niches"], snap["rules"], narrative=snap.get("narrative"))

    def snapshot(self) -> dict:
        return copy.deepcopy({"biomes": self.biomes, "transitions": self.transitions,
                              "niches": self.niche_doc, "rules": self.rules, "narrative": self.narrative})

    def copy(self) -> "Settings":
        return Settings.from_snapshot(self.snapshot())

    def config_hash_for(self, *sections: str) -> str:
        import hashlib
        blob = json.dumps({s: self.rules.get(s) for s in sections}, sort_keys=True, default=str)
        return hashlib.sha256(blob.encode()).hexdigest()[:16]

    # -- validation ---------------------------------------------------------
    def validate(self) -> list[str]:
        P: list[str] = []
        ids = set(self.biome_ids)
        if not ids:
            P.append("biomes.yaml: no biomes defined")
        for bid, b in self.biomes.items():
            if not isinstance(b, dict):
                P.append(f"biomes.yaml: '{bid}' must be a mapping")
                continue
            if "initial_weight" not in b or not isinstance(b["initial_weight"], (int, float)) or b["initial_weight"] <= 0:
                P.append(f"biomes.yaml: '{bid}' is missing a positive initial_weight (prior)")
            if "name" not in b:
                P.append(f"biomes.yaml: '{bid}' has no name")
            if "color" not in b:
                P.append(f"biomes.yaml: '{bid}' has no color")
        # transitions
        for src, row in self.transitions.items():
            if src != "ocean" and src not in ids:
                P.append(f"transitions.yaml: unknown source biome '{src}'")
            if not isinstance(row, dict):
                P.append(f"transitions.yaml: row '{src}' must be a mapping")
                continue
            total = 0.0
            for dst, w in row.items():
                if dst != "ocean" and dst not in ids:
                    P.append(f"transitions.yaml: row '{src}' references unknown biome '{dst}'")
                if dst == src:
                    P.append(f"transitions.yaml: row '{src}' has a self entry")
                if not isinstance(w, (int, float)) or w < 0:
                    P.append(f"transitions.yaml: row '{src}' -> '{dst}' has invalid weight {w!r}")
                else:
                    total += w
            if src != "ocean" and abs(total - 100.0) > 0.05:
                P.append(f"transitions.yaml: row '{src}' totals {total:.2f}, expected 100")
        for bid in ids:
            if bid not in self.transitions:
                P.append(f"transitions.yaml: biome '{bid}' has no row")
        # niches
        nd = self.niche_doc
        niches = nd.get("niches", {}) or {}
        if not isinstance(nd.get("softness"), (int, float)) or not 0 <= nd.get("softness", -1) <= 2:
            P.append("biome_niches.yaml: 'softness' must be a number between 0 and 2")
        if not isinstance(nd.get("min_suitability"), (int, float)) or not 0 <= nd.get("min_suitability", -1) < 1:
            P.append("biome_niches.yaml: 'min_suitability' must be in [0, 1)")
        rc = nd.get("relief_classes", {}) or {}
        for k in RELIEF_ORDER:
            if k not in rc:
                P.append(f"biome_niches.yaml: relief_classes missing '{k}'")
            else:
                _range_ok(rc[k], f"biome_niches.yaml: relief_classes.{k}", P)
        for bid in ids:
            if bid not in niches:
                P.append(f"biome_niches.yaml: biome '{bid}' has no niche")
        for bid, nc in niches.items():
            if bid not in ids:
                P.append(f"biome_niches.yaml: niche for unknown biome '{bid}'")
                continue
            for ax in ("temp", "precip", "dry_months", "wetness", "coast_km"):
                if ax in nc:
                    _range_ok(nc[ax], f"biome_niches.yaml: {bid}.{ax}", P)
            for r in nc.get("relief", []) or []:
                if r not in RELIEF_ORDER:
                    P.append(f"biome_niches.yaml: {bid}.relief has unknown class '{r}'")
            if "rain_regime" in nc and nc["rain_regime"] not in RAIN_REGIMES:
                P.append(f"biome_niches.yaml: {bid}.rain_regime unknown '{nc['rain_regime']}'")
            if "max_slope" in nc and not (isinstance(nc["max_slope"], (int, float)) and 0 <= nc["max_slope"] <= 1):
                P.append(f"biome_niches.yaml: {bid}.max_slope must be in [0, 1]")
        # rules
        R = self.rules
        missing = [sec for sec in ("limits", "scenarios", "mesh", "landmass", "relief", "climate", "hydrology",
                                   "biome", "solver", "territory", "derived", "resources", "settlement", "region", "routes") if sec not in R]
        if missing:
            return P + [f"generation_rules.yaml: missing section '{sec}'" for sec in missing]
        lim = R["limits"]
        _range_ok(lim.get("land_cells"), "generation_rules.yaml: limits.land_cells", P)
        _range_ok(lim.get("land_fraction"), "generation_rules.yaml: limits.land_fraction", P)
        for name, sc in (R.get("scenarios") or {}).items():
            P.extend(f"generation_rules.yaml: scenarios.{name}: {m}" for m in self.validate_scenario(sc))
        _range_ok(R["relief"]["ranges"]["count"], "relief.ranges.count", P)
        _range_ok(R["relief"]["ranges"]["length_pct_of_map"], "relief.ranges.length_pct_of_map", P)
        _range_ok(R["relief"]["ranges"]["width_cells"], "relief.ranges.width_cells", P)
        _range_ok(R["climate"]["precip_range_mm"], "climate.precip_range_mm", P)
        _range_ok(R["territory"].get("size_pct"), "territory.size_pct", P)
        _range_ok(R["territory"].get("count"), "territory.count", P)
        _range_ok([R["region"].get("min_cells", 1), R["region"].get("max_cells", 1)], "region.min_cells/max_cells", P)
        if R["solver"]["contingency"] not in ("relax_transitions", "nearest_valid", "log_only"):
            P.append(f"solver.contingency unknown '{R['solver']['contingency']}'")
        if R["territory"]["island_policy"] not in ("attach_to_nearest", "own_territory"):
            P.append(f"territory.island_policy unknown '{R['territory']['island_policy']}'")
        bf = R["resources"].get("biome_factors", {})
        for bid in ids:
            if bid not in bf:
                P.append(f"generation_rules.yaml: resources.biome_factors has no entry for biome '{bid}'")
            else:
                for k in ("timber", "game", "soil"):
                    if not isinstance(bf[bid].get(k), (int, float)) or not 0 <= bf[bid][k] <= 1:
                        P.append(f"generation_rules.yaml: resources.biome_factors.{bid}.{k} must be in [0, 1]")
        for bid in bf:
            if bid not in ids:
                P.append(f"generation_rules.yaml: resources.biome_factors has unknown biome '{bid}'")
        cats = {"metropolis", "city", "town"}
        for key in ("per_1000_land_cells", "spacing_cells", "population"):
            have = set(R["settlement"].get(key, {})) - {"harbor_town", "mining_town"}
            if have != cats:
                P.append(f"generation_rules.yaml: settlement.{key} must define exactly {sorted(cats)}")
        for cat, rng_ in R["settlement"].get("population", {}).items():
            _range_ok(rng_, f"settlement.population.{cat}", P, lo=1)
        for rule in R["climate"].get("archetype_rules", []):
            for key in ("temp", "precip", "dry_months"):
                if key in rule:
                    _range_ok(rule[key], f"climate.archetype_rules[{rule.get('archetype')}].{key}", P)
        from core.narrative.validation import validate_narrative
        P.extend(validate_narrative(self.narrative))
        return P

    def validate_scenario(self, sc: dict) -> list[str]:
        P: list[str] = []
        try:
            m = Scenario.model_validate(sc)
        except ValidationError as exc:
            return [f"{'.'.join(str(x) for x in e['loc'])}: {e['msg']}" for e in exc.errors()]
        lim = self.rules.get("limits", {})
        lt = lim.get("territories")
        if m.territories is not None and lt and not (lt[0] <= m.territories <= lt[1]):
            P.append(f"territories {m.territories} outside limits {lt}")
        lc, lf = lim.get("land_cells"), lim.get("land_fraction")
        if lc and not (lc[0] <= m.land_cells <= lc[1]):
            P.append(f"land_cells {m.land_cells} outside limits {lc}")
        if lf and not (lf[0] <= m.land_fraction <= lf[1]):
            P.append(f"land_fraction {m.land_fraction} outside limits {lf}")
        return P

    # -- derived arrays -------------------------------------------------------
    def _build_arrays(self):
        K = len(self.biome_ids)
        self.K = K
        self.prior = np.array([float(self.biomes[b]["initial_weight"]) for b in self.biome_ids])
        T = np.zeros((K, K))
        for i, a in enumerate(self.biome_ids):
            for b, w in self.transitions.get(a, {}).items():
                if b in self.biome_index:
                    T[i, self.biome_index[b]] = w
        self.T = T
        # contact allowed when either direction is positive; the larger weight is used
        W = np.maximum(T, T.T)
        np.fill_diagonal(W, 0.0)
        self.contact_weight = W
        compat = W > 0
        np.fill_diagonal(compat, True)
        self.compat = compat
        self.ocean_affinity = np.array([float(self.transitions.get(a, {}).get("ocean", 0.0)) for a in self.biome_ids])

    @property
    def narrative_rules(self) -> dict:
        return self.narrative["rules"]

    @property
    def name_origins(self) -> dict:
        return self.narrative["name_origins"]

    @property
    def min_suitability(self) -> float:
        return float(self.niche_doc["min_suitability"])

    def scenario(self, preset: str | dict | None = None) -> dict:
        """Resolve a preset name or a custom dict into a validated scenario dict."""
        sc_all = self.rules["scenarios"]
        if preset is None:
            preset = "japan_like"
        if isinstance(preset, str):
            if preset not in sc_all:
                raise ConfigError([f"unknown scenario preset '{preset}' (known: {', '.join(sc_all)})"])
            raw = copy.deepcopy(sc_all[preset])
            raw["name"] = preset
        else:
            raw = copy.deepcopy(preset)
            raw.setdefault("name", "custom")
            base = raw.pop("base", None)
            if base:
                merged = copy.deepcopy(sc_all[base])
                merged.update(raw)
                raw = merged
        problems = self.validate_scenario(raw)
        if problems:
            raise ConfigError([f"scenario: {p}" for p in problems])
        return Scenario.model_validate(raw).model_dump()


def load_narrative_files(data_dir) -> dict:
    """Narrative tables: rules (weights, thresholds) and the name-origin catalogue (English is canonical)."""
    d = Path(data_dir) / "narrative"
    problems: list[str] = []
    rules = _load_yaml(d / "narrative_rules.yaml", problems)
    origins = _load_yaml(d / "name_origins.yaml", problems)
    if problems:
        raise ConfigError(problems)
    return {"rules": rules, "name_origins": origins}


def load_settings(data_dir: str | Path | None = None) -> Settings:
    return Settings.load(data_dir)
