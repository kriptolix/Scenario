"""Immutable irregular-cell mesh (spec 8.2) with derived topology."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Mesh:
    bounds: tuple[float, float]
    sites: np.ndarray                 # (N, 2) ordered by y then x
    vertices: np.ndarray              # (V, 2)
    cells: list[np.ndarray]           # rings of vertex indices (counter-clockwise)
    edges: np.ndarray                 # (E, 4) int: v0, v1, cell_left, cell_right (-1 on the map border)
    params: dict = field(default_factory=dict)
    # ---- derived on build/load (never persisted) ----
    areas: np.ndarray = None
    centroids: np.ndarray = None
    nbr_ptr: np.ndarray = None        # CSR neighbor structure
    nbr_idx: np.ndarray = None
    nbr_len: np.ndarray = None        # shared boundary length (map units)
    vertex_cells: list[list[int]] = None
    vertex_nbrs: list[list[int]] = None
    pair_edges: dict = None           # (a, b) with a < b -> list of edge ids
    edge_lookup: dict = None          # (v0, v1) with v0 < v1 -> edge id
    km_per_unit: float = 1.0

    @property
    def n_cells(self) -> int:
        return len(self.cells)

    @property
    def n_vertices(self) -> int:
        return len(self.vertices)

    @property
    def mean_cell_area(self) -> float:
        return float(self.areas.mean())

    @property
    def spacing(self) -> float:
        """Typical distance between neighboring cell centers (map units)."""
        return float(np.sqrt(self.mean_cell_area))

    def set_scale(self, km2_per_cell: float) -> None:
        """One map unit equals sqrt(km2_per_cell / mean_cell_area) km (spec 8.2)."""
        self.km_per_unit = float(np.sqrt(km2_per_cell / self.mean_cell_area))

    def neighbors(self, c: int) -> np.ndarray:
        return self.nbr_idx[self.nbr_ptr[c]:self.nbr_ptr[c + 1]]

    def neighbor_lengths(self, c: int) -> np.ndarray:
        return self.nbr_len[self.nbr_ptr[c]:self.nbr_ptr[c + 1]]

    def neighbor_lists(self) -> list[list[int]]:
        return [self.nbr_idx[self.nbr_ptr[c]:self.nbr_ptr[c + 1]].tolist() for c in range(self.n_cells)]

    def edge_between(self, a: int, b: int) -> list[int]:
        return self.pair_edges.get((a, b) if a < b else (b, a), [])

    def edge_length(self, e: int) -> float:
        v0, v1 = self.edges[e, 0], self.edges[e, 1]
        return float(np.hypot(*(self.vertices[v0] - self.vertices[v1])))

    def to_dict(self) -> dict:
        return {
            "bounds": list(self.bounds),
            "sites": self.sites.tolist(),
            "vertices": self.vertices.tolist(),
            "cells": [c.tolist() for c in self.cells],
            "edges": self.edges.tolist(),
            "params": self.params,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Mesh":
        from core.mesh.topology import build_topology
        m = cls(bounds=tuple(d["bounds"]), sites=np.array(d["sites"], dtype=float),
                vertices=np.array(d["vertices"], dtype=float),
                cells=[np.array(c, dtype=np.int64) for c in d["cells"]],
                edges=np.array(d["edges"], dtype=np.int64).reshape(-1, 4), params=dict(d.get("params", {})))
        build_topology(m)
        return m
