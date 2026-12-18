"""Tiled deposition adapted from swiftsimio (LGPL-3.0-or-later)."""

import numpy as np
from numba import njit, prange

from ._timing import clock, stamp
from ._kernel import kernel, kernel_gamma


@njit(cache=True, fastmath=True, parallel=True)
def _block_reach(
    x: np.float64,
    h: np.float32,
    res: int,
    block_size: int,
    box_x: np.float64 = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Find the range of voxels along x that each block of particles can reach.

    Block ``b`` holds the particles ``b * block_size`` to ``(b + 1) * block_size - 1``.
    Particles in snapshots are stored cell by cell, so the particles of a block are
    close together and the range is usually small.

    Parameters
    ----------
    x : np.ndarray[np.float64]
        Array of x-positions of the particles. Must be bounded by [0, 1].

    h : np.ndarray[np.float32]
        Array of smoothing lengths of the particles.

    res : int
        The number of voxels along one axis.

    block_size : int
        The number of particles in each block.

    box_x : np.float64
        Box size in x, in the same rescaled length units as x. Used for periodic
        wrapping.

    Returns
    -------
    first_cell : np.ndarray[np.int32]
        The lowest voxel along x that any particle of each block (or any of its
        periodic copies) can reach.

    last_cell : np.ndarray[np.int32]
        The highest such voxel. ``first_cell > last_cell`` if the block reaches no
        voxel of the grid.
    """
    float_res = np.float32(res)
    float_res_64 = np.float64(res)
    maximal_array_index = np.int32(res) - 1

    if box_x == 0.0:
        xshift_min = 0
        xshift_max = 1
    else:
        xshift_min = -1  # x_min is always at x=0
        xshift_max = int(np.ceil(1 / box_x) + 1)  # tile the box to cover [0, 1]

    number_of_blocks = (x.size + block_size - 1) // block_size
    first_cell = np.empty(number_of_blocks, dtype=np.int32)
    last_cell = np.empty(number_of_blocks, dtype=np.int32)

    for block in prange(number_of_blocks):
        first = np.int32(res)
        last = np.int32(-1)
        for particle in range(
            block * block_size, min((block + 1) * block_size, x.size)
        ):
            # The same quantities as in scatter
            kernel_width = kernel_gamma * h[particle]
            cells_spanned = np.int32(1.0 + kernel_width * float_res)
            for xshift in range(xshift_min, xshift_max):
                particle_cell_x = np.int32(
                    np.floor(float_res_64 * (x[particle] + xshift * box_x))
                )
                first_reached = max(0, particle_cell_x - cells_spanned)
                last_reached = min(maximal_array_index, particle_cell_x + cells_spanned)
                if first_reached > last_reached:
                    # This periodic copy does not reach the grid
                    continue
                first = min(first, first_reached)
                last = max(last, last_reached)
        first_cell[block] = first
        last_cell[block] = last

    return first_cell, last_cell


@njit(cache=True, inline="always")
def _interval_mask(first, last, bin_width):
    """Set bits for the bins intersecting an inclusive, clipped cell range."""
    # Intersect two runs of ones to select bins from first through last.
    ones = np.uint64(0xffffffffffffffff)
    return (ones << np.uint64(first // bin_width)) & (
        ones >> np.uint64(63 - last // bin_width)
    )


@njit(cache=True, parallel=True, fastmath=True)
def _block_masks(positions, h, res, block_size, box, bin_width):
    """Keep disjoint periodic copies separate in a 64-bit occupancy map."""
    blocks = (positions.size + block_size - 1) // block_size
    masks = np.empty(blocks, dtype=np.uint64)
    start = -1 if box else 0
    stop = int(np.ceil(1 / box)) + 1 if box else 1
    for block in prange(blocks):
        mask = np.uint64(0)
        for i in range(block * block_size, min((block + 1) * block_size, positions.size)):
            span = np.int32(1.0 + kernel_gamma * h[i] * np.float32(res))
            for shift in range(start, stop):
                cell = np.int32(np.floor(np.float64(res) * (positions[i] + shift * box)))
                first = max(0, cell - span)
                last = min(res - 1, cell + span)
                if first <= last:
                    mask |= _interval_mask(first, last, bin_width)
        masks[block] = mask
    return masks


@njit(inline="always", fastmath=True)
def _cell_range(position, radius, res, lower, upper):
    """Clip to cell centres within the kernel's support along one axis."""
    # Match the float32 positions used in the distance calculation.
    centre = np.float32(position)
    start = int(np.ceil((centre - radius) * res - 0.5))
    stop = int(np.floor((centre + radius) * res - 0.5)) + 1
    return max(lower, start), min(upper, stop)


@njit(cache=True, fastmath=True)
def _scatter_window(
    image: np.ndarray,
    x: np.float64,
    y: np.float64,
    z: np.float64,
    m: np.float32,
    h: np.float32,
    res: int,
    first_cell_x: int,
    last_cell_x: int,
    first_cell_y: int,
    last_cell_y: int,
    block_reach: tuple[np.ndarray, np.ndarray],
    block_size: int,
    box_x: np.float64 = 0.0,
    box_y: np.float64 = 0.0,
    box_z: np.float64 = 0.0,
    bin_width=0,
) -> None:
    """Deposit particles into a window stored at local x and y offsets."""
    # The same quantities as in scatter
    float_res = np.float32(res)
    pixel_width = 1.0 / float_res
    float_res_64 = np.float64(res)
    drop_to_single_cell = pixel_width * np.sqrt(3.0) / 2.0
    inverse_cell_volume = float_res * float_res * float_res

    if box_x == 0.0:
        xshift_min = 0
        xshift_max = 1
    else:
        xshift_min = -1  # x_min is always at x=0
        xshift_max = int(np.ceil(1 / box_x) + 1)  # tile the box to cover [0, 1]
    if box_y == 0.0:
        yshift_min = 0
        yshift_max = 1
    else:
        yshift_min = -1  # y_min is always at y=0
        yshift_max = int(np.ceil(1 / box_y) + 1)  # tile the box to cover [0, 1]
    if box_z == 0.0:
        zshift_min = 0
        zshift_max = 1
    else:
        zshift_min = -1  # z_min is always at z=0
        zshift_max = int(np.ceil(1 / box_z) + 1)  # tile the box to cover [0, 1]

    unit_box = box_x == 1.0 and box_y == 1.0 and box_z == 1.0
    # Multiplication by res**3 is exact for powers of two. For other
    # resolutions, keep the original rounding in the periodic loop.
    direct_cell = unit_box and (res & (res - 1)) == 0
    # Tiles use occupancy masks on both axes. Slabs only need an x interval.
    if bin_width:
        masks_x, masks_y = block_reach
        window_x = _interval_mask(first_cell_x, last_cell_x - 1, bin_width)
        window_y = _interval_mask(first_cell_y, last_cell_y - 1, bin_width)
    else:
        first_x, last_x = block_reach
    # Visit surviving blocks in input order to preserve the voxel summation order.
    for block in range(block_reach[0].size):
        if bin_width:
            if not (masks_x[block] & window_x and masks_y[block] & window_y):
                continue
        elif last_x[block] < first_cell_x or first_x[block] >= last_cell_x:
            continue
        for particle in range(
            block * block_size, min((block + 1) * block_size, x.size)
        ):
            mass = m[particle]
            radius = kernel_gamma * h[particle]
            if radius < drop_to_single_cell:
                if (
                    direct_cell
                    and 0 <= x[particle] < 1
                    and 0 <= y[particle] < 1
                    and 0 <= z[particle] < 1
                ):
                    i = int(x[particle] * float_res_64)
                    j = int(y[particle] * float_res_64)
                    if (
                        first_cell_x <= i < last_cell_x
                        and first_cell_y <= j < last_cell_y
                    ):
                        k = int(z[particle] * float_res_64)
                        image[i - first_cell_x, j - first_cell_y, k] += (
                            mass * inverse_cell_volume
                        )
                    continue
                # The containing cell uses the original double precision position.
                for sx in range(xshift_min, xshift_max):
                    i = int(np.floor((x[particle] + sx * box_x) * float_res_64))
                    if not first_cell_x <= i < last_cell_x:
                        continue
                    for sy in range(yshift_min, yshift_max):
                        j = int(np.floor((y[particle] + sy * box_y) * float_res_64))
                        if not first_cell_y <= j < last_cell_y:
                            continue
                        for sz in range(zshift_min, zshift_max):
                            k = int(np.floor((z[particle] + sz * box_z) * float_res_64))
                            if 0 <= k < res:
                                image[i - first_cell_x, j - first_cell_y, k] += (
                                    mass * inverse_cell_volume
                                )
                continue

            # Clip each periodic copy before visiting rows. Keep the contiguous
            # z range free of wrapping and leave the kernel evaluation to SIMD.
            radius_squared = radius * radius
            # In a unit periodic box, interior particles have just one copy.
            interior = unit_box and (
                radius < x[particle] < 1 - radius
                and radius < y[particle] < 1 - radius
                and radius < z[particle] < 1 - radius
            )
            for sx in range(
                0 if interior else xshift_min, 1 if interior else xshift_max
            ):
                px = x[particle] + sx * box_x
                x0, x1 = _cell_range(
                    px, radius, float_res_64, first_cell_x, last_cell_x
                )
                if x0 >= x1:
                    continue
                for sy in range(
                    0 if interior else yshift_min, 1 if interior else yshift_max
                ):
                    py = y[particle] + sy * box_y
                    y0, y1 = _cell_range(
                        py, radius, float_res_64, first_cell_y, last_cell_y
                    )
                    if y0 >= y1:
                        continue
                    for sz in range(
                        0 if interior else zshift_min, 1 if interior else zshift_max
                    ):
                        pz = z[particle] + sz * box_z
                        z0, z1 = _cell_range(pz, radius, float_res_64, 0, res)
                        if z0 >= z1:
                            continue
                        for i in range(x0, x1):
                            dx = (np.float32(i) + 0.5) * pixel_width - np.float32(px)
                            for j in range(y0, y1):
                                dy = (np.float32(j) + 0.5) * pixel_width - np.float32(
                                    py
                                )
                                xy_squared = dx * dx + dy * dy
                                if xy_squared > radius_squared:
                                    continue
                                # A zero-based contiguous slice lets LLVM vectorize
                                # the inner loop. int32 enables packed conversion
                                # to float32 for the voxel-centre coordinates.
                                row = image[i - first_cell_x, j - first_cell_y, z0:z1]
                                for offset in range(row.size):
                                    k = z0 + offset
                                    dz = (
                                        np.float32(np.int32(k)) + 0.5
                                    ) * pixel_width - np.float32(pz)
                                    distance = np.sqrt(xy_squared + dz * dz)
                                    row[offset] += mass * kernel(distance, radius)

    return


@njit(cache=True, parallel=True, fastmath=True)
def _volume(x, y, z, m, h, res, box_x, box_y, box_z, threads, marks):
    stamp(marks, 2)
    volume = np.zeros((res, res, res), dtype=np.float32)
    stamp(marks, 3)
    block_size = 4096
    block_reach = _block_reach(x, h, res, block_size, box_x)
    stamp(marks, 4)
    slabs = min(threads, res)
    # Each slab owns disjoint x planes, so workers can update the cube directly.
    for slab in prange(slabs):
        x0 = res * slab // slabs
        x1 = res * (slab + 1) // slabs
        _scatter_window(
            volume[x0:x1], x, y, z, m, h, res, x0, x1, 0, res,
            block_reach, block_size, box_x, box_y, box_z,
        )
    return volume


@njit(cache=True, parallel=True, fastmath=True)
def _projection(x, y, z, m, h, res, box_x, box_y, box_z, tile_x, tile_y, threads, marks, worker_times):
    stamp(marks, 2)
    image = np.empty((res, res), dtype=np.float64)
    tiles_x = (res + tile_x - 1) // tile_x
    tiles_y = (res + tile_y - 1) // tile_y
    tile_count = tiles_x * tiles_y
    workers = min(threads, tile_count)
    # Smaller groups follow the snapshot's spatial ordering more closely.
    block_size = 512
    bin_width = (res + 63) // 64
    stamp(marks, 3)
    masks_x = _block_masks(x, h, res, block_size, box_x, bin_width)
    stamp(marks, 4)
    masks_y = _block_masks(y, h, res, block_size, box_y, bin_width)
    stamp(marks, 5)
    # Reuse one scratch tile per worker and give each pixel a single writer.
    for worker in prange(workers):
        tile = np.empty((tile_x, tile_y, res), dtype=np.float32)
        for index in range(worker, tile_count, workers):
            x0 = (index // tiles_y) * tile_x
            y0 = (index % tiles_y) * tile_y
            x1 = min(x0 + tile_x, res)
            y1 = min(y0 + tile_y, res)
            if marks.size:
                started = clock()
            # Clear contributions from the previous tile before reuse.
            tile.fill(0)
            if marks.size:
                cleared = clock()
            _scatter_window(
                tile, x, y, z, m, h, res, x0, x1, y0, y1,
                (masks_x, masks_y), block_size, box_x, box_y, box_z, bin_width,
            )
            if marks.size:
                deposited = clock()
            for i in range(x1 - x0):
                for j in range(y1 - y0):
                    # Accumulate float32 voxel values in float64 along z.
                    total = 0.0
                    for k in range(res):
                        total += tile[i, j, k]
                    image[x0 + i, y0 + j] = total
            if marks.size:
                worker_times[worker, 0] += cleared - started
                worker_times[worker, 1] += deposited - cleared
                worker_times[worker, 2] += clock() - deposited
    return image
