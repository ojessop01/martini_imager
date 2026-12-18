import numpy as np
import pytest

from martini_imager import project, project_tiled, render, render_tiled
from martini_imager._wendland import render_2d, render_3d


@pytest.mark.parametrize(
    "dim,reference,tiled", [(2, project, project_tiled), (3, render, render_tiled)]
)
@pytest.mark.parametrize("periodic", [False, True])
def test_cubic_spline_matches_upstream(dim, reference, tiled, periodic):
    rng = np.random.default_rng(144)
    coords = rng.uniform(-0.03, 1.07, (500, 3))
    h = rng.uniform(0, 0.14, len(coords))
    weights = rng.random(len(coords))
    options = dict(
        origin=(0.01,) * dim, cell_size=1 / 19, shape=(19,) * dim, periodic=periodic
    )
    expected = reference(coords, h, weights, **options)
    np.testing.assert_allclose(
        tiled(coords, h, weights, **options), expected, rtol=1e-11, atol=1e-10
    )


def test_wendland_preserves_tiled_deposition():
    rng = np.random.default_rng(19)
    coords = rng.random((600, 3))
    n = 17
    args = (*coords.T, np.ones(len(coords)), np.full(len(coords), 0.07), n)
    box = dict(box_x=1, box_y=1, box_z=1)
    for dim, tiled, reference in [
        (2, project_tiled, render_2d),
        (3, render_tiled, render_3d),
    ]:
        actual = tiled(
            coords,
            0.07,
            origin=(0,) * dim,
            shape=(n,) * dim,
            cell_size=1 / n,
            periodic=True,
            kernel="wendland_c2",
        )
        expected = reference(*args, **box)
        if dim == 2:
            expected /= n
        np.testing.assert_array_equal(actual, expected)
