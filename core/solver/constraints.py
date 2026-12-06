"""Constraint kinds of the coherence solver (spec 11): unary, binary and global callbacks."""
from __future__ import annotations

import numpy as np

from core.solver.domain import DomainAlgebra, masks_from_weights


class Unary:
    """Suitability from fields: per-variable candidate weights. Zero removes the value."""

    def __init__(self, weights: np.ndarray, threshold: float = 0.0):
        self.weights = np.asarray(weights, dtype=float)
        self.threshold = threshold

    def masks(self) -> list[int]:
        return masks_from_weights(self.weights, self.threshold)


class Binary:
    """Neighbor compatibility from a (k x k) boolean relation, e.g. transitions.yaml."""

    def __init__(self, compat: np.ndarray, contact_weight: np.ndarray | None = None):
        self.compat = np.asarray(compat, dtype=bool)
        self.contact_weight = (np.asarray(contact_weight, dtype=float) if contact_weight is not None
                               else self.compat.astype(float))
        self.algebra = DomainAlgebra(self.compat)


class GlobalConstraint:
    """Callback hooks for rules that span many variables."""

    def adjust_weights(self, var: int, bits: tuple[int, ...], weights: list[float], solver) -> list[float]:
        return weights

    def on_collapse(self, var: int, value: int, solver) -> None:
        pass

    def satisfied(self, solver) -> bool:
        return True


class MinCount(GlobalConstraint):
    """Require at least `minimum` variables of `value`.

    While the requirement is still reachable the value is drawn with its normal weight;
    once the number of variables that could still take it equals what is missing, it is forced.
    """

    def __init__(self, value: int, minimum: int):
        self.value, self.minimum = int(value), int(minimum)
        self.count = 0

    def on_collapse(self, var, value, solver):
        if value == self.value:
            self.count += 1

    def adjust_weights(self, var, bits, weights, solver):
        if self.value not in bits or self.count >= self.minimum:
            return weights
        remaining = sum(1 for v in range(solver.n) if not solver.collapsed[v] and solver.domain[v] >> self.value & 1)
        missing = self.minimum - self.count
        if remaining <= missing:
            return [w if b == self.value else 0.0 for b, w in zip(bits, weights)]
        boost = 1.0 + 1000.0 * missing / max(remaining, 1)       # the scarcer the chances, the harder the push
        ref = max(weights)
        return [max(w, ref) * boost if b == self.value else w for b, w in zip(bits, weights)]

    def satisfied(self, solver) -> bool:
        return sum(1 for v in range(solver.n) if solver.value[v] == self.value) >= self.minimum
