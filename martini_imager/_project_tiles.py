"""Parallel preparation and dynamic tile scheduling for M4 images and volumes."""

import math

import numpy as np
from numba import get_num_threads, njit, prange

from ._atomic import atomic_fetch_add
from ._threads import numba_threads
from ._tiled_cubic import deposit_column
from ._wendland._scatter import _interval_mask
from ._wendland._timing import report, stamp, start
from .kernels import KERNEL_GAMMA, cubic_spline_2d

_BLOCK = 256
_TILE = 64


@njit(inline="always")
def _mask(position, radius, n, width, periodic):
    # The centre coordinate is in cell units, with the first centre at zero.
    lo = max(-n, math.floor(position - radius))
    hi = min(2 * n - 1, math.ceil(position + radius))
    mask = np.uint64(0)
    if lo < n and hi >= 0:
        mask = _interval_mask(max(0, lo), min(n - 1, hi), width)
    if periodic:
        if lo < 0:
            mask |= _interval_mask(n + lo, n - 1, width)
        if hi >= n:
            mask |= _interval_mask(0, hi - n, width)
    return mask


@njit(cache=True, parallel=True)
def _prepare(coords, h, weights, origin, step, n, periodic, threshold, width):
    count = len(coords)
    volume = len(origin) == 3
    particles = np.empty((count, 5 if volume else 4), dtype=np.float64)
    blocks = (count + _BLOCK - 1) // _BLOCK
    masks = np.empty((blocks, 2), dtype=np.uint64)
    errors = np.zeros(blocks, dtype=np.uint8)
    for block in prange(blocks):
        mx, my = np.uint64(0), np.uint64(0)
        for p in range(block * _BLOCK, min(count, (block + 1) * _BLOCK)):
            x = (coords[p, 0] - origin[0]) / step
            y = (coords[p, 1] - origin[1]) / step
            radius = KERNEL_GAMMA * h[p] / step
            if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(radius)) or radius < 0:
                errors[block] = 1
                continue
            if periodic:
                if radius > n:
                    errors[block] = 2
                    continue
                if x < 0 or x >= n:
                    x %= n
                if y < 0 or y >= n:
                    y %= n
            if volume:
                z = (coords[p, 2] - origin[2]) / step
                if not math.isfinite(z):
                    errors[block] = 1
                    continue
                if periodic and (z < 0 or z >= n):
                    z %= n
                particles[p, 4] = z - 0.5
            x -= 0.5
            y -= 0.5
            # A negative radius tags a point particle. Include its containing
            # cell even if the physical support misses the nearest centre.
            point = radius < threshold
            reach = 0.5 if point else radius
            mx |= _mask(x, reach, n, width, periodic)
            my |= _mask(y, reach, n, width, periodic)
            particles[p, 0] = x
            particles[p, 1] = y
            particles[p, 2] = -1.0 if point else radius
            particles[p, 3] = weights[p]
        masks[block, 0] = mx
        masks[block, 1] = my
    return particles, masks, errors


@njit(cache=True)
def _deposit_tile(grid, particles, masks, width, periodic, x0, x1, y0, y1):
    n = grid.shape[0]
    mx = _interval_mask(x0, x1 - 1, width)
    my = _interval_mask(y0, y1 - 1, width)
    for b in range(len(masks)):
        if not (masks[b, 0] & mx and masks[b, 1] & my):
            continue
        for p in range(b * _BLOCK, min(len(particles), (b + 1) * _BLOCK)):
            x, y = particles[p, 0], particles[p, 1]
            radius, mass = particles[p, 2], particles[p, 3]
            if radius < 0:
                i, j = math.floor(x + 0.5), math.floor(y + 0.5)
                if x0 <= i < x1 and y0 <= j < y1:
                    if grid.ndim == 2:
                        grid[i, j] += mass
                    else:
                        k = math.floor(particles[p, 4] + 0.5)
                        if 0 <= k < n:
                            grid[i, j, k] += mass
                continue

            # Clip periodic copies once per tile, keeping the pixel loop contiguous.
            left = -n if periodic and x + radius >= n + x0 else 0
            right = n if periodic and x - radius <= x1 - 1 - n else 0
            for sx in range(left, right + 1, n):
                px = x + sx
                start_x = max(x0, math.ceil(px - radius))
                stop_x = min(x1, math.floor(px + radius) + 1)
                if start_x >= stop_x:
                    continue
                bottom = -n if periodic and y + radius >= n + y0 else 0
                top = n if periodic and y - radius <= y1 - 1 - n else 0
                for sy in range(bottom, top + 1, n):
                    py = y + sy
                    if py + radius < y0 or py - radius > y1 - 1:
                        continue
                    for i in range(start_x, stop_x):
                        dx = px - i
                        remaining = radius * radius - dx * dx
                        if remaining <= 0:
                            continue
                        half = math.sqrt(remaining)
                        for j in range(max(y0, math.ceil(py - half)),
                                       min(y1, math.floor(py + half) + 1)):
                            if grid.ndim == 2:
                                grid[i, j] += mass * cubic_spline_2d(dx, py - j, radius)
                            else:
                                deposit_column(
                                    grid, i, j, dx, py - j, particles[p, 4],
                                    radius, mass, remaining, periodic,
                                )


@njit(cache=True, parallel=True)
def _project(coords, h, weights, origin, step, shape, periodic, threshold, threads, marks):
    n = shape[0]
    stamp(marks, 1)
    width = (n + 63) // 64
    particles, masks, errors = _prepare(coords, h, weights, origin, step, n,
                                        periodic, threshold, width)
    if np.any(errors):
        raise ValueError("expected finite positions and nonnegative finite h with periodic support within the box")
    stamp(marks, 2)
    grid = np.zeros(shape, dtype=np.float64)
    stamp(marks, 3)
    # Smaller volume tiles give dense regions more opportunities to share work.
    tile_size = _TILE if grid.ndim == 2 else 32
    rows = (n + tile_size - 1) // tile_size
    counter = np.zeros(1, dtype=np.int64)
    # Only tile assignment is shared. Each pixel sees particles in input order.
    for worker in prange(min(threads, rows * rows)):
        while True:
            tile = atomic_fetch_add(counter, 1)
            if tile >= rows * rows:
                break
            x0, y0 = (tile // rows) * tile_size, (tile % rows) * tile_size
            _deposit_tile(grid, particles, masks, width, periodic,
                          x0, min(n, x0 + tile_size), y0, min(n, y0 + tile_size))
    stamp(marks, 4)
    grid /= step**grid.ndim
    return grid


def project_tiles(coords, h, weights, origin, cell_size, shape, periodic,
                  pic_threshold, nthreads, verbose, timings):
    labels = ("dispatch", "spatial_index", "grid_init", "deposit", "normalize")
    marks = start(labels, verbose, timings)
    lengths = _property(h, len(coords), "h")
    masses = _property(1.0 if weights is None else weights, len(coords), "weights")
    with numba_threads(nthreads):
        grid = _project(coords, lengths, masses, origin, float(cell_size), shape,
                        periodic, float(pic_threshold), get_num_threads(), marks)
    report(marks, labels, verbose, timings)
    return grid


def _property(values, count, name):
    # Keep native float32 snapshot arrays. The packed buffer performs the
    # conversion to float64 once, in parallel, together with the unit change.
    values = np.asarray(values)
    if values.ndim and values.shape != (count,):
        raise ValueError(f"{name} must be a scalar or have shape (N,).")
    if values.dtype not in (np.float32, np.float64):
        values = values.astype(np.float64)
    return np.broadcast_to(values, (count,))
