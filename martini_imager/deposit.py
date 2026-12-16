"""
Thread-safe deposition of SPH particles onto 2D images and 3D grids.

The approach is MARTINI's: particle-cell overlaps are found with a grid-first search
(:mod:`martini_imager._grid_search`) that groups them by cell, then cells are processed
in parallel blocks. Each cell is written by exactly one thread, so no atomics or
per-thread copies of the grid are needed, and the summation order in each cell (ascending
particle index) does not depend on the number of threads.
"""

import itertools
import math
import time
from collections.abc import Sequence

import numba
import numpy as np
from numba import njit, prange

from ._grid_search import (
    balanced_blocks,
    count_grid_intersections,
    find_grid_intersections,
    n_blocks,
)
from ._threads import numba_threads
from .kernels import (
    DEFAULT_PIC_THRESHOLD_2D,
    DEFAULT_PIC_THRESHOLD_3D,
    KERNEL_GAMMA,
    cubic_spline_2d,
    cubic_spline_3d,
    pic_2d,
    pic_3d,
)

#: Default maximum number of particle-cell overlaps per batch (about 1 GB of indices).
DEFAULT_MAX_OVERLAPS = 2**28


@njit(parallel=True, cache=True)
def _deposit_2d_loop(
    grid: np.ndarray,
    weights: np.ndarray,
    coords: np.ndarray,
    H: np.ndarray,
    is_pic: np.ndarray,
    intersections: np.ndarray,
    cell_indices: np.ndarray,
    strides: np.ndarray,
    block_edges: np.ndarray,
) -> None:
    """
    Add the kernel-weighted particle weights into the pixels they overlap.

    Parameters
    ----------
    grid : ~numpy.ndarray
        The image, shape ``(nx, ny)``, modified in place.
    weights : ~numpy.ndarray
        Particle weights.
    coords : ~numpy.ndarray
        Particle positions in cell units, shape ``(N, 2)``.
    H : ~numpy.ndarray
        Compact support radii in cell units.
    is_pic : ~numpy.ndarray
        Particles deposited in the cell containing them.
    intersections : ~numpy.ndarray
        Overlaps grouped by cell (see :func:`find_grid_intersections`).
    cell_indices : ~numpy.ndarray
        Flattened index of each cell with overlaps.
    strides : ~numpy.ndarray
        Range of ``intersections`` for each cell.
    block_edges : ~numpy.ndarray
        Cells are processed in parallel in blocks ``block_edges[b]:block_edges[b + 1]``
        (indices into ``cell_indices``).
    """
    ny = grid.shape[1]
    for b in prange(block_edges.size - 1):
        for c in range(block_edges[b], block_edges[b + 1]):
            i = cell_indices[c] // ny
            j = cell_indices[c] - i * ny
            total = 0.0
            for m in range(strides[c, 0], strides[c, 1]):
                p = intersections[m]
                dx = coords[p, 0] - i
                dy = coords[p, 1] - j
                if is_pic[p]:
                    W = pic_2d(dx, dy)
                else:
                    W = cubic_spline_2d(dx, dy, H[p])
                total += weights[p] * W
            grid[i, j] += total


@njit(parallel=True, cache=True)
def _deposit_3d_loop(
    grid: np.ndarray,
    weights: np.ndarray,
    coords: np.ndarray,
    H: np.ndarray,
    is_pic: np.ndarray,
    intersections: np.ndarray,
    cell_indices: np.ndarray,
    strides: np.ndarray,
    block_edges: np.ndarray,
) -> None:
    """
    Add the kernel-weighted particle weights into the cells they overlap.

    Parameters
    ----------
    grid : ~numpy.ndarray
        The grid, shape ``(nx, ny, nz)``, modified in place.
    weights : ~numpy.ndarray
        Particle weights.
    coords : ~numpy.ndarray
        Particle positions in cell units, shape ``(N, 3)``.
    H : ~numpy.ndarray
        Compact support radii in cell units.
    is_pic : ~numpy.ndarray
        Particles deposited in the cell containing them.
    intersections : ~numpy.ndarray
        Overlaps grouped by cell (see :func:`find_grid_intersections`).
    cell_indices : ~numpy.ndarray
        Flattened index of each cell with overlaps.
    strides : ~numpy.ndarray
        Range of ``intersections`` for each cell.
    block_edges : ~numpy.ndarray
        Cells are processed in parallel in blocks ``block_edges[b]:block_edges[b + 1]``
        (indices into ``cell_indices``).
    """
    ny = grid.shape[1]
    nz = grid.shape[2]
    for b in prange(block_edges.size - 1):
        for c in range(block_edges[b], block_edges[b + 1]):
            line = cell_indices[c] // nz
            k = cell_indices[c] - line * nz
            i = line // ny
            j = line - i * ny
            total = 0.0
            for m in range(strides[c, 0], strides[c, 1]):
                p = intersections[m]
                dx = coords[p, 0] - i
                dy = coords[p, 1] - j
                dz = coords[p, 2] - k
                if is_pic[p]:
                    W = pic_3d(dx, dy, dz)
                else:
                    W = cubic_spline_3d(dx, dy, dz, H[p])
                total += weights[p] * W
            grid[i, j, k] += total


def _periodic_images(
    coords: np.ndarray, radii: np.ndarray, shape: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """
    Wrap particles into a periodic grid and make ghost copies across its faces.

    Parameters
    ----------
    coords : ~numpy.ndarray
        Particle positions in cell units, shape ``(N, ndim)``.
    radii : ~numpy.ndarray
        Search radii in cell units.
    shape : ~numpy.ndarray
        Number of cells along each axis; the grid spans the periodic box.

    Returns
    -------
    tuple
        Positions of the particles and their ghosts, and the index of the original
        particle of each.
    """
    # cells span [-0.5, n - 0.5) along each axis:
    coords = np.mod(coords + 0.5, shape) - 0.5
    if np.any(radii[:, np.newaxis] > shape):
        raise ValueError(
            "Periodic deposition requires search radii no larger than the box."
        )
    low = coords - radii[:, np.newaxis] < -0.5
    high = coords + radii[:, np.newaxis] > shape - 0.5
    all_coords = [coords]
    all_index = [np.arange(coords.shape[0])]
    for shift in itertools.product((-1, 0, 1), repeat=shape.size):
        if not any(shift):
            continue
        mask = np.ones(coords.shape[0], dtype=bool)
        for d, s in enumerate(shift):
            if s == 1:
                mask &= low[:, d]
            elif s == -1:
                mask &= high[:, d]
        (index,) = np.nonzero(mask)
        all_coords.append(coords[index] + np.array(shift) * shape)
        all_index.append(index)
    return np.concatenate(all_coords), np.concatenate(all_index)


def _batches(counts: np.ndarray, max_overlaps: int) -> list[slice]:
    """
    Split particles into consecutive batches with a limited number of overlaps.

    Parameters
    ----------
    counts : ~numpy.ndarray
        Number of overlaps of each particle.
    max_overlaps : int
        Maximum number of overlaps per batch (a particle with more forms its own batch).

    Returns
    -------
    list
        Slices selecting the particles of each batch.
    """
    batches = []
    start = 0
    n = counts.size
    cumulative = np.cumsum(counts)
    while start < n:
        offset = cumulative[start - 1] if start > 0 else 0
        stop = int(np.searchsorted(cumulative, offset + max_overlaps, side="right"))
        stop = max(stop, start + 1)
        batches.append(slice(start, stop))
        start = stop
    return batches


def _deposit(
    coords: np.ndarray,
    h: np.ndarray,
    weights: np.ndarray | None,
    origin: Sequence[float],
    cell_size: float,
    shape: Sequence[int],
    periodic: bool,
    pic_threshold: float,
    max_overlaps: int,
    nthreads: int,
    verbose: bool,
) -> np.ndarray:
    """
    Deposit particles onto a 2D or 3D grid (see :func:`project` and :func:`render`).

    Parameters
    ----------
    coords : ~numpy.ndarray
        Particle positions, shape ``(N, ndim)``.
    h : ~numpy.ndarray
        Smoothing lengths (SWIFT convention).
    weights : ~numpy.ndarray or None
        Particle weights (default 1).
    origin : sequence
        Lower corner of the grid.
    cell_size : float
        Side length of the (square or cubic) cells.
    shape : sequence
        Number of cells along each axis.
    periodic : bool
        Whether the grid is a periodic box.
    pic_threshold : float
        Compact support radius (in cells) below which particles are deposited in the
        cell containing them.
    max_overlaps : int
        Maximum number of particle-cell overlaps per batch.
    nthreads : int
        Number of threads, ``-1`` for as many as numba allows.
    verbose : bool
        If ``True``, print the number of batches and the timings of each step.

    Returns
    -------
    ~numpy.ndarray
        The grid, in units of weight per unit area (2D) or volume (3D).
    """
    t_start = time.perf_counter()
    ndim = len(shape)
    shape_arr = np.array([int(n) for n in shape], dtype=np.int64)
    coords = np.asarray(coords, dtype=np.float64)
    if coords.ndim != 2 or coords.shape[1] < ndim:
        raise ValueError(f"coords must have shape (N, {max(ndim, 3)}).")
    npart = coords.shape[0]
    h = np.broadcast_to(np.asarray(h, dtype=np.float64), (npart,))
    weights = (
        np.ones(npart)
        if weights is None
        else np.broadcast_to(np.asarray(weights, dtype=np.float64), (npart,))
    )
    if cell_size <= 0:
        raise ValueError("cell_size must be positive.")
    # cell units, with cell centres at integer coordinates:
    x = (coords[:, :ndim] - np.asarray(origin, dtype=np.float64)) / cell_size - 0.5
    H = KERNEL_GAMMA * h / cell_size
    is_pic = H < pic_threshold
    # a sphere of radius sqrt(ndim)/2 always reaches the centre of the containing cell:
    radii = np.where(is_pic, math.sqrt(ndim) / 2, H)
    index = np.arange(npart)
    if periodic:
        x, index = _periodic_images(x, radii, shape_arr)
        radii = radii[index]
    grid = np.zeros(tuple(shape_arr), dtype=np.float64)
    loop = _deposit_2d_loop if ndim == 2 else _deposit_3d_loop
    t_prep = time.perf_counter()
    counts = count_grid_intersections(shape_arr, x, radii, nthreads=nthreads)
    batches = _batches(counts, max_overlaps)
    t_count = time.perf_counter()
    with numba_threads(nthreads):
        threads = numba.get_num_threads()
        if verbose:
            print(
                f"Depositing {npart} particles ({x.shape[0] - npart} periodic ghosts, "
                f"{np.count_nonzero(is_pic)} particle-in-cell) on a {shape_arr.tolist()} "
                f"grid with {threads} threads: {int(counts.sum())} overlaps in "
                f"{len(batches)} batch(es)."
            )
            print(
                f"  Setup {t_prep - t_start:.3f}s, counting overlaps "
                f"{t_count - t_prep:.3f}s."
            )
        for b, batch in enumerate(batches):
            if counts[batch].sum() == 0:
                continue
            t0 = time.perf_counter()
            bx = np.ascontiguousarray(x[batch])
            bindex = index[batch]
            timings: dict[str, float] = {}
            hits = find_grid_intersections(
                shape_arr, bx, radii[batch], nthreads=nthreads, timings=timings
            )
            t1 = time.perf_counter()
            loop(
                grid,
                np.ascontiguousarray(weights[bindex]),
                bx,
                np.ascontiguousarray(H[bindex]),
                np.ascontiguousarray(is_pic[bindex]),
                hits.intersections,
                hits.cell_indices,
                hits.strides,
                balanced_blocks(np.diff(hits.strides, axis=1)[:, 0] + 1, n_blocks()),
            )
            t2 = time.perf_counter()
            if verbose:
                print(
                    f"  Batch {b + 1}/{len(batches)}: "
                    f"{batch.stop - batch.start} particles, "
                    f"{hits.intersections.size} overlaps. Search {t1 - t0:.3f}s "
                    f"(candidates {timings['candidates']:.3f}s [serial], count "
                    f"{timings['count']:.3f}s, fill {timings['fill']:.3f}s), "
                    f"deposit {t2 - t1:.3f}s."
                )
    grid /= cell_size**ndim
    if verbose:
        try:
            layer = numba.threading_layer()
        except ValueError:  # no parallel region has run yet
            layer = "unknown"
        print(
            f"  Total {time.perf_counter() - t_start:.3f}s (numba threading layer: "
            f"{layer})."
        )
    return grid


def project(
    coords: np.ndarray,
    h: np.ndarray,
    weights: np.ndarray | None = None,
    *,
    origin: Sequence[float],
    cell_size: float,
    shape: Sequence[int],
    periodic: bool = False,
    pic_threshold: float = DEFAULT_PIC_THRESHOLD_2D,
    max_overlaps: int = DEFAULT_MAX_OVERLAPS,
    nthreads: int = 1,
    verbose: bool = False,
) -> np.ndarray:
    """
    Project particles along the third axis onto an image.

    All particles are projected (no restriction along the third axis). The kernel is
    the cubic spline integrated along the line of sight, evaluated at pixel centres.

    Parameters
    ----------
    coords : ~numpy.ndarray
        Particle positions, shape ``(N, 3)`` (only the first two columns are used).
    h : ~numpy.ndarray
        Smoothing lengths in the SWIFT convention (compact support
        ``KERNEL_GAMMA * h``), shape ``(N,)`` or scalar.
    weights : ~numpy.ndarray, optional
        Particle weights (e.g. masses), shape ``(N,)`` or scalar. Default 1.
    origin : sequence
        Lower corner of the image, ``(x0, y0)``.
    cell_size : float
        Side length of the square pixels.
    shape : sequence
        Number of pixels ``(nx, ny)``.
    periodic : bool, optional
        If ``True``, the image spans a periodic box (``shape * cell_size``) and particles
        are wrapped into it.
    pic_threshold : float, optional
        Compact support radius (in pixels) below which a particle's whole weight goes
        into the pixel containing it.
    max_overlaps : int, optional
        Maximum number of particle-pixel overlaps per batch, limiting memory use.
    nthreads : int, optional
        Number of threads, ``-1`` for as many as numba allows.
    verbose : bool, optional
        If ``True``, print the number of batches and the timings of each step.

    Returns
    -------
    ~numpy.ndarray
        Image of shape ``(nx, ny)`` in units of weight per unit area.
    """
    if len(shape) != 2 or len(origin) != 2:
        raise ValueError("project needs a 2D shape and origin.")
    return _deposit(
        coords,
        h,
        weights,
        origin,
        cell_size,
        shape,
        periodic,
        pic_threshold,
        max_overlaps,
        nthreads,
        verbose,
    )


def render(
    coords: np.ndarray,
    h: np.ndarray,
    weights: np.ndarray | None = None,
    *,
    origin: Sequence[float],
    cell_size: float,
    shape: Sequence[int],
    periodic: bool = False,
    pic_threshold: float = DEFAULT_PIC_THRESHOLD_3D,
    max_overlaps: int = DEFAULT_MAX_OVERLAPS,
    nthreads: int = 1,
    verbose: bool = False,
) -> np.ndarray:
    """
    Deposit particles onto a 3D grid.

    The cubic spline kernel is evaluated at cell centres.

    Parameters
    ----------
    coords : ~numpy.ndarray
        Particle positions, shape ``(N, 3)``.
    h : ~numpy.ndarray
        Smoothing lengths in the SWIFT convention (compact support
        ``KERNEL_GAMMA * h``), shape ``(N,)`` or scalar.
    weights : ~numpy.ndarray, optional
        Particle weights (e.g. masses), shape ``(N,)`` or scalar. Default 1.
    origin : sequence
        Lower corner of the grid, ``(x0, y0, z0)``.
    cell_size : float
        Side length of the cubic cells.
    shape : sequence
        Number of cells ``(nx, ny, nz)``.
    periodic : bool, optional
        If ``True``, the grid spans a periodic box (``shape * cell_size``) and particles
        are wrapped into it.
    pic_threshold : float, optional
        Compact support radius (in cells) below which a particle's whole weight goes
        into the cell containing it.
    max_overlaps : int, optional
        Maximum number of particle-cell overlaps per batch, limiting memory use.
    nthreads : int, optional
        Number of threads, ``-1`` for as many as numba allows.
    verbose : bool, optional
        If ``True``, print the number of batches and the timings of each step.

    Returns
    -------
    ~numpy.ndarray
        Grid of shape ``(nx, ny, nz)`` in units of weight per unit volume.
    """
    if len(shape) != 3 or len(origin) != 3:
        raise ValueError("render needs a 3D shape and origin.")
    return _deposit(
        coords,
        h,
        weights,
        origin,
        cell_size,
        shape,
        periodic,
        pic_threshold,
        max_overlaps,
        nthreads,
        verbose,
    )
