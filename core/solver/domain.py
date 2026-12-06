"""Domains as bit masks: fast set algebra for small value alphabets (spec 11)."""
from __future__ import annotations

import numpy as np


class DomainAlgebra:
    """Bit-mask helpers bound to one binary compatibility relation.

    A domain is a Python int whose bit k is set when value k is still a candidate.
    `allowed(mask)` returns the values supported by at least one value of `mask`.
    """

    def __init__(self, compat: np.ndarray):
        compat = np.asarray(compat, dtype=bool)
        if compat.shape[0] != compat.shape[1]:
            raise ValueError("compat must be square")
        self.k = compat.shape[0]
        self.rows = [sum(1 << j for j in range(self.k) if compat[i, j]) for i in range(self.k)]
        self._allowed: dict[int, int] = {}
        self._bits: dict[int, tuple[int, ...]] = {}
        self.full = (1 << self.k) - 1

    def bits(self, mask: int) -> tuple[int, ...]:
        b = self._bits.get(mask)
        if b is None:
            b = tuple(i for i in range(self.k) if mask >> i & 1)
            self._bits[mask] = b
        return b

    def allowed(self, mask: int) -> int:
        a = self._allowed.get(mask)
        if a is None:
            a = 0
            for i in self.bits(mask):
                a |= self.rows[i]
            self._allowed[mask] = a
        return a

    @staticmethod
    def from_values(values) -> int:
        m = 0
        for v in values:
            m |= 1 << int(v)
        return m

    @staticmethod
    def count(mask: int) -> int:
        return mask.bit_count()


def masks_from_weights(weights: np.ndarray, threshold: float = 0.0) -> list[int]:
    """Unary constraint: a value is a candidate where its weight exceeds `threshold`."""
    w = np.asarray(weights)
    out = []
    for row in w:
        m = 0
        for j in np.nonzero(row > threshold)[0].tolist():
            m |= 1 << j
        out.append(m)
    return out
