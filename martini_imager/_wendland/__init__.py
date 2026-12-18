"""Memory-efficient SPH volume rendering and line-of-sight projection."""

from operator import index
from time import perf_counter

import numpy as np
from numba import get_num_threads

from ._timing import report, start
from ._scatter import _projection, _volume

__all__ = ["render_2d", "render_3d"]


def _positive_int(value, name):
    value = index(value)
    if value < 1:
        raise ValueError(f"{name} must be positive")
    return value


def _inputs(x, y, z, m, h, res, box_x, box_y, box_z):
    arrays = (
        np.asarray(x, dtype=np.float64),
        np.asarray(y, dtype=np.float64),
        np.asarray(z, dtype=np.float64),
        np.asarray(m, dtype=np.float32),
        np.asarray(h, dtype=np.float32),
    )
    if arrays[0].ndim != 1 or any(a.shape != arrays[0].shape for a in arrays):
        raise ValueError("x, y, z, m and h must be 1D arrays of equal length")
    res = _positive_int(res, "res")
    box = tuple(float(size) for size in (box_x, box_y, box_z))
    if any(not np.isfinite(size) or size < 0 for size in box):
        raise ValueError("box sizes must be finite and nonnegative")
    return (*arrays, res, *box)


def render_3d(
    x, y, z, m, h, res, *, box_x=0.0, box_y=0.0, box_z=0.0, verbose=False, timings=None
):
    """Deposit weighted particles onto a float32 cube indexed by (x, y, z).

    Positions are normalized to the unit cube. Smoothing lengths h use the
    same length units and follow the SWIFT smoothing-length convention.
    A positive box size enables periodic copies on that axis.
    Set verbose=True to print stage times or pass a dict as timings for seconds.
    """
    labels = ("inputs", "dispatch", "grid_init", "block_reach", "deposit")
    marks = start(labels, verbose, timings)
    inputs = _inputs(x, y, z, m, h, res, box_x, box_y, box_z)
    if marks.size:
        marks[1] = perf_counter()
    result = _volume(*inputs, get_num_threads(), marks)
    report(marks, labels, verbose, timings)
    return result


def render_2d(
    x,
    y,
    z,
    m,
    h,
    res,
    *,
    box_x=0.0,
    box_y=0.0,
    box_z=0.0,
    tile_x=64,
    tile_y=64,
    verbose=False,
    timings=None,
):
    """Sum the 3D deposition along z into a float64 image indexed by (x, y).

    Particle inputs and periodic box sizes follow render_3d. Each worker
    reuses a tile of at most tile_x * tile_y * res float32 voxels.
    Set verbose=True to print stage times or pass a dict as timings for seconds.
    """
    labels = (
        "inputs",
        "dispatch",
        "image_alloc",
        "x_masks",
        "y_masks",
        "tile_render_and_sum",
    )
    marks = start(labels, verbose, timings)
    inputs = _inputs(x, y, z, m, h, res, box_x, box_y, box_z)
    res = inputs[5]
    tile_x = min(_positive_int(tile_x, "tile_x"), res)
    tile_y = min(_positive_int(tile_y, "tile_y"), res)
    if marks.size:
        marks[1] = perf_counter()
    threads = get_num_threads()
    count = ((res + tile_x - 1) // tile_x) * ((res + tile_y - 1) // tile_y)
    workers = np.zeros((min(count, threads) if marks.size else 0, 3))
    result = _projection(*inputs, tile_x, tile_y, threads, marks, workers)
    report(marks, labels, verbose, timings, workers)
    return result
