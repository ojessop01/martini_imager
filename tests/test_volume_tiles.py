"""Check dynamic volume tiles against the line-based reference."""
import numba
import numpy as np
import pytest

from martini_imager import render, render_tiled


@pytest.mark.parametrize("periodic", [False, True])
def test_volume_tile_seams(periodic):
    rng = np.random.default_rng(67)
    coords = np.repeat([[32, 32, 0], [64, 64, 66], [-1, 0, 5]], [256, 256, 19], axis=0)
    coords = coords + rng.uniform(-1, 1, coords.shape)
    h = rng.uniform(0, 3.0, len(coords)).astype(np.float32)
    opts = dict(origin=(0, 0, 0), cell_size=1.0, shape=(67,) * 3, periodic=periodic)
    reference = render(coords, h, **opts)
    single = render_tiled(coords, h, **opts)
    threaded = render_tiled(coords, h, nthreads=min(4, numba.config.NUMBA_NUM_THREADS), **opts)
    np.testing.assert_allclose(single, reference, rtol=1e-11, atol=1e-12)
    np.testing.assert_array_equal(single, threaded)
