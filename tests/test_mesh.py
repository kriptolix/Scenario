import numpy as np
from shapely.geometry import Polygon

from core.mesh.generator import generate_mesh
from core.random_engine import stage_rng
from tests.conftest import small_settings


def make(seed=1, n=1500):
    return generate_mesh(n, small_settings().rules, stage_rng(seed, "mesh"))


def test_cell_count_within_2_percent():
    for n in (1000, 1750):
        m = make(2, n)
        assert abs(m.n_cells - n) <= 0.02 * n


def test_valid_polygons_and_areas_sum_to_map():
    m = make()
    for ring in m.cells:
        assert Polygon(m.vertices[ring]).is_valid
    assert abs(m.areas.sum() - m.bounds[0] * m.bounds[1]) < 1e-3


def test_neighbors_symmetric_and_sites_ordered():
    m = make()
    for c in range(m.n_cells):
        for n in m.neighbors(c):
            assert c in m.neighbors(int(n))
    keys = list(zip(m.sites[:, 1], m.sites[:, 0]))
    assert keys == sorted(keys)


def test_edges_have_both_sides_except_border():
    m = make()
    interior = (m.edges[:, 2] >= 0) & (m.edges[:, 3] >= 0)
    assert interior.sum() > 0.9 * len(m.edges)
    on_border = ~interior
    for v0, v1, a, b in m.edges[on_border][:50]:
        pts = m.vertices[[v0, v1]]
        assert (np.isclose(pts[:, 0], 0).all() or np.isclose(pts[:, 0], m.bounds[0]).all()
                or np.isclose(pts[:, 1], 0).all() or np.isclose(pts[:, 1], m.bounds[1]).all())


def test_same_seed_same_mesh_different_seed_differs():
    a, b, c = make(1), make(1), make(2)
    assert np.array_equal(a.sites, b.sites) and np.array_equal(a.vertices, b.vertices)
    assert a.sites.shape != c.sites.shape or not np.array_equal(a.sites, c.sites)
