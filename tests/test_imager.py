"""Tests of martini_imager."""

import itertools

import numba
import numpy as np
import pytest
from numba import njit, prange
from scipy.integrate import quad

from martini_imager import (
    DEFAULT_PIC_THRESHOLD_2D,
    DEFAULT_PIC_THRESHOLD_3D,
    KERNEL_GAMMA,
    project,
    render,
)
from martini_imager._atomic import atomic_fetch_add
from martini_imager._grid_search import _build_line_candidates, _cumsum, balanced_blocks
from martini_imager._threads import numba_threads
from martini_imager.kernels import cubic_spline_2d, cubic_spline_3d, pic_2d, pic_3d


@njit(parallel=True)
def _claim_blocks(n_blocks: int, n_workers: int) -> np.ndarray:
    """Claim blocks from an atomic counter in parallel, counting the claims of each."""
    claims = np.zeros(n_blocks, dtype=np.int64)
    next_block = np.zeros(1, dtype=np.int64)
    for _ in prange(n_workers):
        while True:
            b = atomic_fetch_add(next_block, 1)
            if b >= n_blocks:
                break
            claims[b] += 1
    return claims


def _brute_force(coords, h, weights, origin, cell_size, shape, pic_threshold):
    """Deposit by evaluating every particle at every cell centre."""
    ndim = len(shape)
    x = (coords[:, :ndim] - np.asarray(origin)) / cell_size - 0.5
    H = KERNEL_GAMMA * h / cell_size
    grid = np.zeros(shape)
    for p in range(x.shape[0]):
        for cell in np.ndindex(*shape):
            d = x[p] - np.array(cell)
            if H[p] < pic_threshold:
                W = pic_2d(*d) if ndim == 2 else pic_3d(*d)
            else:
                W = (
                    cubic_spline_2d(*d, H[p])
                    if ndim == 2
                    else cubic_spline_3d(*d, H[p])
                )
            grid[cell] += weights[p] * W
    return grid / cell_size**ndim


@pytest.fixture
def particles():
    """Random particles, some small (PIC) and some resolved, in a 10x8x6 box."""
    rng = np.random.default_rng(1)
    n = 60
    coords = rng.uniform(-1, 11, size=(n, 3)) * np.array([1.0, 0.8, 0.6])
    h = rng.uniform(0.2, 3.0, size=n)
    weights = rng.uniform(0.5, 2.0, size=n)
    return coords, h, weights


@pytest.mark.parametrize("ndim", (2, 3))
@pytest.mark.parametrize("pic_threshold", (0.0, 1.6, 1e9))
def test_brute_force(particles, ndim, pic_threshold):
    """Agree with brute force evaluation (kernel only, mixed, PIC only)."""
    coords, h, weights = particles
    shape = (10, 8, 6)[:ndim]
    origin = (0.0, 0.0, 0.0)[:ndim]
    func = project if ndim == 2 else render
    grid = func(
        coords,
        h,
        weights,
        origin=origin,
        cell_size=1.0,
        shape=shape,
        pic_threshold=pic_threshold,
    )
    expected = _brute_force(coords, h, weights, origin, 1.0, shape, pic_threshold)
    np.testing.assert_allclose(grid, expected, rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("func", (project, render))
def test_thread_invariance(func):
    """Results are bitwise identical for any number of threads."""
    rng = np.random.default_rng(2)
    coords = rng.uniform(0, 1, size=(20000, 3))
    h = rng.lognormal(np.log(0.01), 0.7, size=20000)
    ndim = 2 if func is project else 3
    kwargs = {"origin": (0.0,) * ndim, "cell_size": 1 / 48, "shape": (48,) * ndim}
    serial = func(coords, h, nthreads=1, **kwargs)
    parallel = func(coords, h, nthreads=4, **kwargs)
    assert np.array_equal(serial, parallel)


@pytest.mark.parametrize("func", (project, render))
def test_conservation(func):
    """Well resolved particles (and PIC particles) conserve their weights."""
    ndim = 2 if func is project else 3
    cell_size = 0.1
    kwargs = {"origin": (0.0,) * ndim, "cell_size": cell_size, "shape": (40,) * ndim}
    coords = np.array([[2.03, 1.97, 2.01]])
    resolved = func(coords, 1.0, 3.0, **kwargs)  # H ~ 18 cells
    assert resolved.sum() * cell_size**ndim == pytest.approx(3.0, rel=1e-3)
    pic = func(coords, 0.01, 3.0, **kwargs)
    assert pic.sum() * cell_size**ndim == pytest.approx(3.0, rel=1e-12)
    assert np.count_nonzero(pic) == 1


@pytest.mark.parametrize("func", (project, render))
def test_periodic(func):
    """A particle straddling the box edge matches one in the box centre, shifted."""
    ndim = 2 if func is project else 3
    n = 16
    kwargs = {
        "origin": (0.0,) * ndim,
        "cell_size": 1.0,
        "shape": (n,) * ndim,
        "periodic": True,
    }
    centre = np.array([[8.3, 7.6, 8.1]])
    edge = centre - np.array([8.0, 8.0, 8.0])  # outside the box, wrapped in
    h = 3.0  # H ~ 5.5 cells, straddles faces
    at_centre = func(centre, h, **kwargs)
    at_edge = func(edge, h, **kwargs)
    np.testing.assert_allclose(
        at_edge, np.roll(at_centre, (-8,) * ndim, axis=tuple(range(ndim))), atol=1e-14
    )
    assert at_edge.sum() == pytest.approx(at_centre.sum(), rel=1e-12)


@pytest.mark.parametrize("func", (project, render))
def test_batching(particles, func):
    """Small batches give the same result as one batch (up to rounding)."""
    coords, h, weights = particles
    ndim = 2 if func is project else 3
    kwargs = {"origin": (0.0,) * ndim, "cell_size": 0.5, "shape": (20, 16, 12)[:ndim]}
    one = func(coords, h, weights, **kwargs)
    many = func(coords, h, weights, max_overlaps=50, **kwargs)
    # (each batch's partial sums are added separately, changing the rounding)
    np.testing.assert_allclose(many, one, rtol=1e-12, atol=1e-14 * one.max())


@pytest.mark.parametrize("func", (project, render))
def test_outside(func):
    """Particles whose kernels miss the grid contribute nothing (non-periodic)."""
    ndim = 2 if func is project else 3
    kwargs = {"origin": (0.0,) * ndim, "cell_size": 1.0, "shape": (8,) * ndim}
    coords = np.array([[-5.0, 4.0, 4.0], [4.0, 20.0, 4.0], [-0.6, 4.0, 4.0]])
    grid = func(coords, np.array([1.0, 1.0, 0.01]), **kwargs)
    assert not grid.any()


def test_projected_kernel():
    """The projected kernel is the line-of-sight integral of the 3D kernel."""
    H = 2.0
    for R in (0.0, 0.3, 0.9, 1.5, 1.99):
        integral, _ = quad(
            lambda z, R=R: cubic_spline_3d(R, 0.0, z, H), -H, H, limit=200
        )
        assert cubic_spline_2d(R, 0.0, H) == pytest.approx(integral, rel=1e-6)


@pytest.mark.parametrize(
    ("func", "threshold"),
    ((project, DEFAULT_PIC_THRESHOLD_2D), (render, DEFAULT_PIC_THRESHOLD_3D)),
)
def test_pic_threshold_accuracy(func, threshold):
    """Just above the default PIC threshold, total weight is conserved to 1%."""
    ndim = 2 if func is project else 3
    kwargs = {"origin": (0.0,) * ndim, "cell_size": 1.0, "shape": (12,) * ndim}
    h = 1.001 * threshold / KERNEL_GAMMA
    offsets = np.linspace(0, 0.5, 6)
    for offset in itertools.product(offsets, repeat=ndim):
        coords = np.array([[6.0, 6.0, 6.0]])
        coords[0, :ndim] += np.array(offset)
        assert func(coords, h, **kwargs).sum() == pytest.approx(1.0, abs=0.01)


@pytest.mark.parametrize("ndim", (2, 3))
def test_line_candidates_blocking(ndim):
    """Candidate lists are identical (incl. order) for any division into blocks."""
    rng = np.random.default_rng(3)
    shape = np.array((17, 13, 11)[:ndim], dtype=np.int64)
    coords = rng.uniform(-2, 15, size=(3000, ndim))
    radii = rng.uniform(0.1, 4.0, size=3000)
    reference = _build_line_candidates(coords, radii, shape, np.array([0, 3000]), 1)
    for n in (2, 7, 64):
        result = _build_line_candidates(
            coords, radii, shape, balanced_blocks(np.ones(3000), n), 4
        )
        assert np.array_equal(result[0], reference[0])
        assert np.array_equal(result[1], reference[1])


@pytest.mark.parametrize("func", (project, render))
def test_large_kernels(func):
    """Kernels much larger than the cells (thread-local buffers must grow)."""
    rng = np.random.default_rng(4)
    ndim = 2 if func is project else 3
    shape = (40, 40) if ndim == 2 else (16, 16, 16)
    coords = rng.uniform(0, shape[0], size=(30, 3))
    h = rng.uniform(2.0, 10.0, size=30)  # H ~ 4-18 cells
    weights = rng.uniform(0.5, 2.0, size=30)
    kwargs = {"origin": (0.0,) * ndim, "cell_size": 1.0, "shape": shape}
    threshold = DEFAULT_PIC_THRESHOLD_2D if ndim == 2 else DEFAULT_PIC_THRESHOLD_3D
    expected = _brute_force(coords, h, weights, kwargs["origin"], 1.0, shape, threshold)
    serial = func(coords, h, weights, nthreads=1, **kwargs)
    np.testing.assert_allclose(serial, expected, rtol=1e-12, atol=1e-14)
    assert np.array_equal(func(coords, h, weights, nthreads=4, **kwargs), serial)


@pytest.mark.parametrize("n_chunks", (1, 3, 8, 50))
def test_cumsum(n_chunks):
    """The parallel cumulative sum is exact for integers, and close for floats."""
    rng = np.random.default_rng(5)
    ints = rng.integers(0, 1000, size=1001)
    assert np.array_equal(_cumsum(ints, n_chunks), np.cumsum(ints))
    floats = rng.uniform(0, 1, size=1001)
    np.testing.assert_allclose(_cumsum(floats, n_chunks), np.cumsum(floats), rtol=1e-12)
    assert _cumsum(np.zeros(0, dtype=np.int64), n_chunks).size == 0


def test_atomic_fetch_add():
    """Each block of work is claimed by exactly one thread."""
    with numba_threads(4):
        for _ in range(20):
            assert np.all(_claim_blocks(10000, numba.get_num_threads()) == 1)
