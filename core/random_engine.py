"""Deterministic, independent random streams per stage.

Each stage derives its own numpy Generator from (world seed, stage name), so
re-running one stage never perturbs the random draws of another.
"""
from __future__ import annotations

import hashlib

import numpy as np


def stage_seed_int(world_seed: int, stage: str, override: int | None = None) -> int:
    """Stable 64-bit integer seed for a stage."""
    base = world_seed if override is None else override
    digest = hashlib.sha256(f"{int(base)}:{stage}".encode()).digest()
    return int.from_bytes(digest[:8], "little")


def stage_rng(world_seed: int, stage: str, override: int | None = None) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence(stage_seed_int(world_seed, stage, override)))
