"""Exercise tile seams, periodic copies and dynamic scheduling together."""

import numba
import numpy as np
import pytest

from martini_imager import project, project_tiled


@pytest.mark.parametrize("periodic", [True, False])
def test_partial_tiles_and_dynamic_schedule(periodic):
    rng = np.random.default_rng(124)
    n = 131
    # Place several complete blocks near a seam or a box face. The last
    # block is partial and wraps from outside the primary periodic image.
    coords = np.repeat([[64, 63], [0, 130], [128, 64], [-1, 132]], [256, 256, 256, 17], axis=0)
    coords = coords + rng.uniform(-0.5, 0.5, coords.shape)
    h = rng.uniform(0.01, 3, len(coords)).astype(np.float32)
    options = dict(origin=(0, 0), cell_size=1.0, shape=(n, n), periodic=periodic)
    expected = project(coords, h, **options)
    single = project_tiled(coords, h, **options)
    threaded = project_tiled(coords, h, nthreads=min(4, numba.config.NUMBA_NUM_THREADS), **options)
    np.testing.assert_allclose(single, expected, rtol=1e-11, atol=1e-12)
    np.testing.assert_array_equal(threaded, single)


def test_projection_invalid_particle_in_partial_block():
    coords = np.zeros((257, 2))
    coords[-1, 1] = np.nan
    with pytest.raises(ValueError, match="finite"):
        project_tiled(coords, 0.1, origin=(0, 0), cell_size=1.0, shape=(8, 8))
