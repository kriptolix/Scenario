import numpy as np

from core.solver.collapse import CoherenceSolver
from core.solver.constraints import Binary, MinCount
from core.solver.domain import DomainAlgebra, masks_from_weights

COMPAT = np.array([[1, 1, 0], [1, 1, 1], [0, 1, 1]], bool)       # 0 and 2 may never touch


def chain(n):
    return [[j for j in (i - 1, i + 1) if 0 <= j < n] for i in range(n)]


def solver(n=40, seed=1, weights=None, **kw):
    w = np.ones((n, 3)) if weights is None else weights
    return CoherenceSolver(chain(n), masks_from_weights(w), w, Binary(COMPAT), np.random.default_rng(seed), **kw)


def test_domain_algebra():
    a = DomainAlgebra(COMPAT)
    assert a.allowed(1 << 0) == 0b011 and a.allowed(1 << 2) == 0b110 and a.allowed(0b101) == 0b111
    assert a.bits(0b101) == (0, 2)


def test_propagation_prunes():
    s = solver(5)
    assert s.fix(0, 0)
    assert s.propagate([0]) is None
    assert not (s.domain[1] >> 2 & 1)                    # neighbor of a 0 can no longer be 2


def test_solution_satisfies_constraints_and_is_deterministic():
    a, b = solver(60, 3).solve(), solver(60, 3).solve()
    assert np.array_equal(a, b)
    assert all(COMPAT[a[i], a[i + 1]] for i in range(59))
    assert not np.array_equal(a, solver(60, 4).solve())


def test_unary_weights_respected():
    w = np.ones((30, 3)); w[:, 2] = 0
    v = solver(30, 2, weights=w).solve()
    assert 2 not in v


def test_contradiction_resets_window_then_contingency_is_logged():
    # both ends fixed to incompatible values with only one free cell between them
    s = solver(3, 1)
    s.fix(0, 0); s.fix(2, 2)
    v = s.solve()
    assert list(v[[0, 2]]) == [0, 2]
    assert v[1] == 1 and s.violations() == 0             # 1 is compatible with both, so no relaxation needed
    s = solver(2, 1)
    s.fix(0, 0); s.fix(1, 2)                              # adjacent and incompatible: unsolvable
    s.solve()
    assert s.violations() == 1


def test_contingency_modes_log_and_count():
    for mode in ("relax_transitions", "nearest_valid", "log_only"):
        w = np.ones((4, 3)); w[1:3, :] = [[1, 0, 0], [0, 0, 1]][0] if False else w[1:3, :]
        init = [1 << 0, 1 << 0, 1 << 2, 1 << 2]            # forced incompatible pair in the middle
        s = CoherenceSolver(chain(4), init, np.ones((4, 3)), Binary(COMPAT), np.random.default_rng(1), contingency=mode, max_window_retries=2)
        v = s.solve()
        assert list(v) == [0, 0, 2, 2]
        assert s.stats.contingency_mode == mode


def test_global_min_count():
    w = np.ones((20, 3)); w[:, 2] = 1e-6
    s = solver(20, 5, weights=w, globals_=[MinCount(2, 3)])
    v = s.solve()
    assert (v == 2).sum() >= 3 and s.globals[0].satisfied(s)
