"""Cheap smooth fractal noise on arbitrary points (sum of random plane waves)."""
from __future__ import annotations

import numpy as np


def fractal_noise(points: np.ndarray, rng: np.random.Generator, wavelength: float, octaves: int = 4,
                  waves_per_octave: int = 10, persistence: float = 0.5) -> np.ndarray:
    """Smooth noise in roughly [-1, 1]. `wavelength` is in the same units as `points`."""
    out = np.zeros(len(points))
    amp, total = 1.0, 0.0
    for o in range(octaves):
        k = 2 * np.pi / (wavelength / (2 ** o))
        ang = rng.uniform(0, 2 * np.pi, waves_per_octave)
        freq = k * rng.uniform(0.7, 1.3, waves_per_octave)
        phase = rng.uniform(0, 2 * np.pi, waves_per_octave)
        dirs = np.column_stack([np.cos(ang), np.sin(ang)]) * freq[:, None]
        out += amp * np.sin(points @ dirs.T + phase).sum(axis=1) / np.sqrt(waves_per_octave / 2)
        total += amp
        amp *= persistence
    out /= total
    return np.clip(out / 1.6, -1.0, 1.0)


def normalize01(a: np.ndarray) -> np.ndarray:
    lo, hi = float(a.min()), float(a.max())
    return (a - lo) / (hi - lo) if hi > lo else np.zeros_like(a)
