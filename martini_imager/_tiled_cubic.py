"""Deposit a cubic spline along the contiguous axis of a volume tile."""

import math

from numba import njit

from .kernels import cubic_spline_3d


@njit(inline="always")
def deposit_column(grid, i, j, dx, dy, z, radius, mass, remaining, periodic):
    # The intersection of the kernel sphere with this column is a chord.
    span = remaining - dy * dy
    if span <= 0:
        return
    half = math.sqrt(span)
    n = grid.shape[2]
    begin = math.ceil(z - half)
    end = math.floor(z + half) + 1
    if not periodic:
        begin = max(0, begin)
        end = min(n, end)

    # Split at box faces so each inner loop writes consecutive voxels.
    while begin < end:
        offset = n if begin < 0 else (-n if begin >= n else 0)
        stop = min(end, n - offset)
        row = grid[i, j, begin + offset : stop + offset]
        for k in range(row.size):
            dz = z - (begin + k)
            row[k] += mass * cubic_spline_3d(dx, dy, dz, radius)
        begin = stop
