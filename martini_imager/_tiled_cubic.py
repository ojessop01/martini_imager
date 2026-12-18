"""Tiled deposition using MARTINI’s analytic cubic spline kernels."""

import math
from ._wendland._timing import start, stamp, report
import numpy as np
from numba import njit, prange
from .kernels import (
    KERNEL_GAMMA,
    cubic_spline_2d,
    cubic_spline_3d,
)
from ._wendland._scatter import _block_masks, _block_reach, _interval_mask


@njit(inline="always")
def _position(x, n):
    return x * n if 0 <= x < 1 else (x * n) % n


@njit(inline="always")
def _wrap(i, n):
    return i + n if i < 0 else (i - n if i >= n else i)


def tiled(
    x, y, z, m, h, n, dim, threads, periodic, threshold, *, verbose=False, timings=None
):
    labels = ("dispatch", "spatial_index", "grid_init", "deposit", "normalize")
    marks = start(labels, verbose, timings)
    grid = _tiled(x, y, z, m, h, n, dim, threads, periodic, threshold, marks)
    report(marks, labels, verbose, timings)
    return grid


@njit(cache=True, parallel=True)
def _tiled(x, y, z, m, h, n, dim, threads, periodic, threshold, marks):
    stamp(marks, 1)
    # tilescatter's wider Wendland support gives conservative skip bounds.
    projected = dim == 2
    box = 1.0 if periodic else 0.0
    if projected:
        size = 512
        width = (n + 63) // 64
        mx = _block_masks(x, h, n, size, box, width)
        my = _block_masks(y, h, n, size, box, width)
        rows = (n + 63) // 64
        count = rows * rows
        depth = 1
    else:
        size = 4096
        first, last = _block_reach(x, h, n, size, box)
        count = min(threads, n)
        depth = n
    stamp(marks, 2)
    grid = np.zeros((n, n, depth), dtype=np.float64)
    stamp(marks, 3)
    workers = min(threads, count)
    for thread in prange(workers):
        for window in range(thread, count, workers):
            if projected:
                x0 = window // rows * 64
                y0 = window % rows * 64
                x1, y1 = min(x0 + 64, n), min(y0 + 64, n)
                mask_x = _interval_mask(x0, x1 - 1, width)
                mask_y = _interval_mask(y0, y1 - 1, width)
            else:
                x0, x1 = window * n // count, (window + 1) * n // count
                y0, y1 = 0, n
            for b in range((x.size + size - 1) // size):
                if projected:
                    if not (mx[b] & mask_x and my[b] & mask_y):
                        continue
                elif first[b] >= x1 or last[b] < x0:
                    continue
                for p in range(b * size, min((b + 1) * size, x.size)):
                    radius = KERNEL_GAMMA * h[p] * n
                    px = _position(x[p], n) if periodic else x[p] * n
                    py = _position(y[p], n) if periodic else y[p] * n
                    if radius < threshold:
                        i, j = math.floor(px), math.floor(py)
                        if x0 <= i < x1 and y0 <= j < y1:
                            k = (
                                0
                                if projected
                                else math.floor(
                                    _position(z[p], n) if periodic else z[p] * n
                                )
                            )
                            if 0 <= k < depth:
                                grid[i, j, k] += m[p]
                        continue
                    px -= 0.5
                    py -= 0.5
                    pz = (
                        0.0
                        if projected
                        else (_position(z[p], n) if periodic else z[p] * n) - 0.5
                    )
                    for u in range(math.ceil(px - radius), math.floor(px + radius) + 1):
                        i = _wrap(u, n) if periodic else u
                        if i < x0 or i >= x1:
                            continue
                        dx = px - u
                        span_y = radius * radius - dx * dx
                        if span_y <= 0:
                            continue
                        chord_y = math.sqrt(span_y)
                        for v in range(
                            math.ceil(py - chord_y), math.floor(py + chord_y) + 1
                        ):
                            j = _wrap(v, n) if periodic else v
                            if j < y0 or j >= y1:
                                continue
                            dy = py - v
                            if projected:
                                grid[i, j, 0] += m[p] * cubic_spline_2d(dx, dy, radius)
                            else:
                                span_z = span_y - dy * dy
                                if span_z <= 0:
                                    continue
                                chord_z = math.sqrt(span_z)
                                begin = math.ceil(pz - chord_z)
                                end = math.floor(pz + chord_z) + 1
                                if not periodic:
                                    begin, end = max(begin, 0), min(end, n)
                                while begin < end:
                                    offset = _wrap(begin, n) - begin if periodic else 0
                                    stop = min(end, n - offset)
                                    for w in range(begin, stop):
                                        grid[i, j, w + offset] += m[
                                            p
                                        ] * cubic_spline_3d(dx, dy, pz - w, radius)
                                    begin = stop
    stamp(marks, 4)
    grid *= float(n) ** dim
    return grid
