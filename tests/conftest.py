import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.config import load_settings  # noqa: E402
from core.pipeline import generate_world  # noqa: E402

SMALL = {"base": "japan_like", "name": "small_arc", "land_cells": 700, "land_fraction": 0.4, "land_km2": 70000}
SMALL_COMPACT = {"base": "island_nation", "name": "small_compact", "land_cells": 700, "land_fraction": 0.4,
                 "land_km2": 70000, "landmass": {"archetype": "compact", "main_islands": [1, 2], "island_fraction_max": 0.05}}


def small_settings():
    s = load_settings()
    s.rules["limits"]["land_cells"] = [200, 6000]
    return s


@pytest.fixture(scope="session")
def settings():
    return small_settings()


def build(seed=1, scenario=None, settings_=None, anchors=None, to_stage=None):
    return generate_world(settings_ or small_settings(), scenario or SMALL, seed, anchors=anchors, to_stage=to_stage)


@pytest.fixture(scope="session")
def world():
    return build(3)[0]


@pytest.fixture(scope="session")
def worlds():
    return [build(s)[0] for s in (1, 2, 3)] + [build(4, SMALL_COMPACT)[0]]


@pytest.fixture()
def fresh():
    """A world the test may mutate."""
    return build(5)[0]
