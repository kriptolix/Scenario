import copy

import pytest

from core.config import ConfigError, Settings, load_settings


def test_valid_configuration_loads():
    s = load_settings()
    assert s.K == 22 and len(s.biome_ids) == 22
    assert set(s.rules["scenarios"]) == {"island_nation", "japan_like", "large_country", "europe_like"}
    assert s.compat.shape == (22, 22) and s.compat.diagonal().all()


def test_transition_rows_total_100():
    s = load_settings()
    for src, row in s.transitions.items():
        if src != "ocean":
            assert abs(sum(row.values()) - 100) < 0.05


def test_all_problems_are_reported_together():
    s = load_settings()
    snap = s.snapshot()
    snap["transitions"]["swamp"]["not_a_biome"] = 5.0                       # unknown id and row total off
    snap["niches"]["niches"].pop("peatland")                                # missing niche
    snap["niches"]["niches"]["grassland"]["temp"] = [20, 4]                 # inverted range
    del snap["biomes"]["steppe"]["initial_weight"]                          # missing prior
    snap["rules"]["scenarios"]["japan_like"]["land_cells"] = 99999          # outside limits
    with pytest.raises(ConfigError) as e:
        Settings.from_snapshot(snap)
    text = "\n".join(e.value.problems)
    for needle in ("not_a_biome", "totals", "peatland", "inverted", "initial_weight", "outside limits"):
        assert needle in text, needle
    assert len(e.value.problems) >= 6


def test_custom_scenario_validated():
    s = load_settings()
    with pytest.raises(ConfigError):
        s.scenario({"base": "japan_like", "latitude": [50, 40]})
    with pytest.raises(ConfigError):
        s.scenario("atlantis")
    sc = s.scenario({"base": "europe_like", "name": "mine", "land_cells": 3000})
    assert sc["land_cells"] == 3000 and sc["name"] == "mine"


def test_transition_reading_larger_direction_wins():
    s = load_settings()
    i, j = s.biome_index["mangrove"], s.biome_index["tropical_rainforest"]
    assert s.contact_weight[i, j] == s.contact_weight[j, i] == max(s.T[i, j], s.T[j, i])
