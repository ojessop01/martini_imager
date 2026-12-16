"""
Tree-less search for particles overlapping a uniform 2D or 3D grid.

Ported from ``martini._grid_search`` (MARTINI), keeping only the uniform grid search.

The grid has square (2D) or cubic (3D) cells of unit size, with cell centres at integer
coordinates. The grid is treated as a set of "lines" (rows of the last axis). A sphere
intersects a line in a contiguous interval of cells, found directly from the chord
half-width. Hits are counted per line first, so their locations in the output are known
in advance and lines can be processed in parallel without write collisions. Output is
grouped by cell, in ascending particle index within each cell.
"""

import math
import time
from collections.abc import Sequence
from typing import NamedTuple

import numba
import numpy as np
from numba import njit, prange

from ._threads import numba_threads

_BLOCKS_PER_THREAD = 8


class GridIntersections(NamedTuple):
    """
    Particle-cell overlaps, grouped by cell.

    Attributes
    ----------
    intersections : ~numpy.ndarray
        Particle index of each overlap, grouped by cell (ascending particle index within
        each cell).

    cell_indices : ~numpy.ndarray
        The (flattened, C-order) index of each cell with overlaps, ascending.

    strides : ~numpy.ndarray
        Shape ``(n_cells, 2)``: the overlaps of cell ``cell_indices[c]`` are
        ``intersections[strides[c, 0]:strides[c, 1]]``.
    """

    intersections: np.ndarray
    cell_indices: np.ndarray
    strides: np.ndarray


@njit(cache=True, inline="always")
def _line_interval(
    coord: float, r2: float, dperp2: float, line_cells: int
) -> tuple[int, int]:
    """
    Find the interval of cells along a line within a search radius.

    Parameters
    ----------
    coord : float
        Coordinate of the search centre along the line.
    r2 : float
        Squared search radius.
    dperp2 : float
        Squared distance from the search centre to the line.
    line_cells : int
        Number of cells along the line.

    Returns
    -------
    tuple
        First and last cell (inclusive) within the search radius, empty if last < first.
    """
    half_chord = math.sqrt(max(r2 - dperp2, 0.0))
    lo = max(0, math.ceil(coord - half_chord) - 1)
    hi = min(line_cells - 1, math.floor(coord + half_chord) + 1)
    while lo <= hi and dperp2 + (coord - lo) * (coord - lo) > r2:
        lo += 1
    while hi >= lo and dperp2 + (coord - hi) * (coord - hi) > r2:
        hi -= 1
    return lo, hi


@njit(parallel=True, cache=True)
def _count_hits(coords: np.ndarray, radii: np.ndarray, shape: np.ndarray) -> np.ndarray:
    """
    Count the cells within the search radius of each coordinate.

    Parameters
    ----------
    coords : ~numpy.ndarray
        Search coordinates, shape ``(N, ndim)``, in cell units.
    radii : ~numpy.ndarray
        Search radii, shape ``(N,)``, in cell units.
    shape : ~numpy.ndarray
        Number of cells along each axis (length 2 or 3).

    Returns
    -------
    ~numpy.ndarray
        Number of cell centres within the search radius of each coordinate.
    """
    ndim = shape.size
    n_line_cells = shape[ndim - 1]
    n_coords = coords.shape[0]
    counts = np.zeros(n_coords, dtype=np.int64)
    for p in prange(n_coords):
        x = coords[p, 0]
        last_coord = coords[p, ndim - 1]
        r2 = radii[p] * radii[p]
        hits = 0
        i0, i1 = _line_interval(x, r2, 0.0, shape[0])
        for i in range(i0, i1 + 1):
            dx2 = (x - i) * (x - i)
            if ndim == 2:
                lo, hi = _line_interval(last_coord, r2, dx2, n_line_cells)
                hits += max(hi - lo + 1, 0)
            else:
                y = coords[p, 1]
                j0, j1 = _line_interval(y, r2, dx2, shape[1])
                for j in range(j0, j1 + 1):
                    lo, hi = _line_interval(
                        last_coord, r2, dx2 + (y - j) * (y - j), n_line_cells
                    )
                    hits += max(hi - lo + 1, 0)
        counts[p] = hits
    return counts


@njit(cache=True, inline="always")
def _candidate_rows(
    p: int, coords: np.ndarray, radii: np.ndarray, shape: np.ndarray
) -> tuple[int, int]:
    """
    Find the range along the first axis that a search radius may touch.

    Parameters
    ----------
    p : int
        Index of the particle.
    coords : ~numpy.ndarray
        Search coordinates, shape ``(N, ndim)``, in cell units.
    radii : ~numpy.ndarray
        Search radii, shape ``(N,)``, in cell units.
    shape : ~numpy.ndarray
        Number of cells along each axis (length 2 or 3).

    Returns
    -------
    tuple
        First and last index (inclusive), empty if the bounding box misses the grid.
    """
    r2 = radii[p] * radii[p]
    for d in range(1, shape.size):
        lo, hi = _line_interval(coords[p, d], r2, 0.0, shape[d])
        if hi < lo:
            return 0, -1
    return _line_interval(coords[p, 0], r2, 0.0, shape[0])


@njit(cache=True, inline="always")
def _candidate_lines(
    p: int, i: int, coords: np.ndarray, radii: np.ndarray, shape: np.ndarray
) -> tuple[int, int]:
    """
    Find the grid lines in one row of the first axis that a search radius may touch.

    In 2D line ``i`` is row ``i``, in 3D line ``i * shape[1] + j`` is at index ``i`` of
    the first axis and ``j`` of the second.

    Parameters
    ----------
    p : int
        Index of the particle.
    i : int
        Index along the first axis.
    coords : ~numpy.ndarray
        Search coordinates, shape ``(N, ndim)``, in cell units.
    radii : ~numpy.ndarray
        Search radii, shape ``(N,)``, in cell units.
    shape : ~numpy.ndarray
        Number of cells along each axis (length 2 or 3).

    Returns
    -------
    tuple
        First and last line (inclusive), empty if the sphere misses the row.
    """
    if shape.size == 2:
        return i, i
    x = coords[p, 0]
    j0, j1 = _line_interval(
        coords[p, 1], radii[p] * radii[p], (x - i) * (x - i), shape[1]
    )
    return i * shape[1] + j0, i * shape[1] + j1


@njit(parallel=True, cache=True)
def _build_line_candidates(
    coords: np.ndarray,
    radii: np.ndarray,
    shape: np.ndarray,
    particle_blocks: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    List the candidate particles for each grid line.

    Candidates are particles whose search radius may intersect the line; the exact
    intersection (possibly empty) is found later. Particles are processed in parallel in
    contiguous blocks, each with private per-line counters, so there are no write
    conflicts. Each block writes its particles to its own slots in each line's list, in
    block order, so the lists are in ascending particle order regardless of the blocks.

    Parameters
    ----------
    coords : ~numpy.ndarray
        Search coordinates, shape ``(N, ndim)``, in cell units.
    radii : ~numpy.ndarray
        Search radii, shape ``(N,)``, in cell units.
    shape : ~numpy.ndarray
        Number of cells along each axis (length 2 or 3).
    particle_blocks : ~numpy.ndarray
        Particles are processed in parallel in blocks
        ``particle_blocks[b]:particle_blocks[b + 1]``. Memory use is proportional to
        the number of blocks times the number of lines.

    Returns
    -------
    tuple
        The candidates of line ``L`` are ``line_particles[line_ptr[L]:line_ptr[L + 1]]``,
        in ascending order.
    """
    ndim = shape.size
    n_lines = shape[0] if ndim == 2 else shape[0] * shape[1]
    nb = particle_blocks.size - 1
    # per-block counts of candidates per line, later each block's offset within lines:
    block_counts = np.zeros((nb, n_lines + 1), dtype=np.int64)
    for b in prange(nb):
        diff = block_counts[b]
        # a particle's candidate lines are contiguous in each row of the first axis, so
        # counts are accumulated as differences:
        for p in range(particle_blocks[b], particle_blocks[b + 1]):
            i0, i1 = _candidate_rows(p, coords, radii, shape)
            for i in range(i0, i1 + 1):
                first, last = _candidate_lines(p, i, coords, radii, shape)
                if last >= first:
                    diff[first] += 1
                    diff[last + 1] -= 1
        running = 0
        for line in range(n_lines):
            running += diff[line]
            diff[line] = running
    line_totals = np.empty(n_lines, dtype=np.int64)
    for line in prange(n_lines):
        running = 0
        for b in range(nb):
            count = block_counts[b, line]
            block_counts[b, line] = running
            running += count
        line_totals[line] = running
    line_ptr = np.zeros(n_lines + 1, dtype=np.int64)
    line_ptr[1:] = np.cumsum(line_totals)
    line_particles = np.empty(line_ptr[-1], dtype=np.int32)
    for b in prange(nb):
        cursor = block_counts[b]
        for p in range(particle_blocks[b], particle_blocks[b + 1]):
            i0, i1 = _candidate_rows(p, coords, radii, shape)
            for i in range(i0, i1 + 1):
                first, last = _candidate_lines(p, i, coords, radii, shape)
                for line in range(first, last + 1):
                    line_particles[line_ptr[line] + cursor[line]] = p
                    cursor[line] += 1
    return line_ptr, line_particles


def _particle_blocks(radii: np.ndarray, ndim: int, n: int) -> np.ndarray:
    """
    Divide particles into blocks of similar work for :func:`_build_line_candidates`.

    The work of a particle is roughly its number of candidate lines.

    Parameters
    ----------
    radii : ~numpy.ndarray
        Search radii, in cell units.
    ndim : int
        Number of dimensions of the grid.
    n : int
        Target number of blocks.

    Returns
    -------
    ~numpy.ndarray
        Block edges, see :func:`balanced_blocks`.
    """
    return balanced_blocks((2 * radii + 1) ** (ndim - 1), n)


@njit(cache=True, inline="always")
def _line_dperp2(line: int, p: int, coords: np.ndarray, shape: np.ndarray) -> float:
    """
    Find the squared distance of a particle from a grid line.

    Parameters
    ----------
    line : int
        Index of the line.
    p : int
        Index of the particle.
    coords : ~numpy.ndarray
        Search coordinates, shape ``(N, ndim)``, in cell units.
    shape : ~numpy.ndarray
        Number of cells along each axis (length 2 or 3).

    Returns
    -------
    float
        The squared distance from the line.
    """
    if shape.size == 2:
        dx = coords[p, 0] - line
        return dx * dx
    dx = coords[p, 0] - line // shape[1]
    dy = coords[p, 1] - line % shape[1]
    return dx * dx + dy * dy


@njit(parallel=True, cache=True)
def _count_line_hits(
    coords: np.ndarray,
    radii: np.ndarray,
    shape: np.ndarray,
    line_ptr: np.ndarray,
    line_particles: np.ndarray,
    block_edges: np.ndarray,
    line_hits: np.ndarray,
    line_cells_hit: np.ndarray,
) -> None:
    """
    Count the hits and the number of distinct cells hit on each grid line.

    Parameters
    ----------
    coords : ~numpy.ndarray
        Search coordinates, shape ``(N, ndim)``, in cell units.
    radii : ~numpy.ndarray
        Search radii, shape ``(N,)``, in cell units.
    shape : ~numpy.ndarray
        Number of cells along each axis (length 2 or 3).
    line_ptr : ~numpy.ndarray
        Candidate list offsets, see :func:`_build_line_candidates`.
    line_particles : ~numpy.ndarray
        Candidate lists, see :func:`_build_line_candidates`.
    block_edges : ~numpy.ndarray
        Lines are processed in parallel in blocks ``block_edges[b]:block_edges[b + 1]``.
    line_hits : ~numpy.ndarray
        Output: number of hits on each line.
    line_cells_hit : ~numpy.ndarray
        Output: number of distinct cells hit on each line.
    """
    n_line_cells = shape[shape.size - 1]
    for b in prange(block_edges.size - 1):
        coverage_diff = np.zeros(n_line_cells + 1, dtype=np.int64)
        for line in range(block_edges[b], block_edges[b + 1]):
            hits = 0
            kmin = n_line_cells
            kmax = -1
            for m in range(line_ptr[line], line_ptr[line + 1]):
                p = line_particles[m]
                dperp2 = _line_dperp2(line, p, coords, shape)
                r2 = radii[p] * radii[p]
                lo, hi = _line_interval(
                    coords[p, shape.size - 1], r2, dperp2, n_line_cells
                )
                if hi >= lo:
                    hits += hi - lo + 1
                    coverage_diff[lo] += 1
                    coverage_diff[hi + 1] -= 1
                    kmin = min(kmin, lo)
                    kmax = max(kmax, hi)
            cells_hit = 0
            coverage = 0
            for k in range(kmin, kmax + 1):
                coverage += coverage_diff[k]
                if coverage > 0:
                    cells_hit += 1
                coverage_diff[k] = 0
            if kmax >= 0:
                coverage_diff[kmax + 1] = 0
            line_hits[line] = hits
            line_cells_hit[line] = cells_hit


@njit(parallel=True, cache=True)
def _fill_lines(
    coords: np.ndarray,
    radii: np.ndarray,
    shape: np.ndarray,
    line_ptr: np.ndarray,
    line_particles: np.ndarray,
    block_edges: np.ndarray,
    hit_ptr: np.ndarray,
    cell_ptr: np.ndarray,
    intersections: np.ndarray,
    cell_indices: np.ndarray,
    strides: np.ndarray,
) -> None:
    """
    Record the cell hits on each grid line, grouped by cell.

    Parameters
    ----------
    coords : ~numpy.ndarray
        Search coordinates, shape ``(N, ndim)``, in cell units.
    radii : ~numpy.ndarray
        Search radii, shape ``(N,)``, in cell units.
    shape : ~numpy.ndarray
        Number of cells along each axis (length 2 or 3).
    line_ptr : ~numpy.ndarray
        Candidate list offsets, see :func:`_build_line_candidates`.
    line_particles : ~numpy.ndarray
        Candidate lists, see :func:`_build_line_candidates`.
    block_edges : ~numpy.ndarray
        Lines are processed in parallel in blocks ``block_edges[b]:block_edges[b + 1]``.
    hit_ptr : ~numpy.ndarray
        Location in ``intersections`` where the hits of each line start.
    cell_ptr : ~numpy.ndarray
        Location in ``cell_indices`` and ``strides`` where the cells of each line start.
    intersections : ~numpy.ndarray
        Output: particle index of each hit.
    cell_indices : ~numpy.ndarray
        Output: flattened index of each cell hit.
    strides : ~numpy.ndarray
        Output: range of ``intersections`` for each cell.
    """
    ndim = shape.size
    n_line_cells = shape[ndim - 1]
    for b in prange(block_edges.size - 1):
        coverage_diff = np.zeros(n_line_cells + 1, dtype=np.int64)
        cursor = np.empty(n_line_cells, dtype=np.int64)
        for line in range(block_edges[b], block_edges[b + 1]):
            kmin = n_line_cells
            kmax = -1
            for m in range(line_ptr[line], line_ptr[line + 1]):
                p = line_particles[m]
                dperp2 = _line_dperp2(line, p, coords, shape)
                r2 = radii[p] * radii[p]
                lo, hi = _line_interval(coords[p, ndim - 1], r2, dperp2, n_line_cells)
                if hi >= lo:
                    coverage_diff[lo] += 1
                    coverage_diff[hi + 1] -= 1
                    kmin = min(kmin, lo)
                    kmax = max(kmax, hi)
            hit_slot = hit_ptr[line]
            cell_slot = cell_ptr[line]
            coverage = 0
            for k in range(kmin, kmax + 1):
                coverage += coverage_diff[k]
                coverage_diff[k] = 0
                if coverage > 0:
                    cursor[k] = hit_slot
                    cell_indices[cell_slot] = line * n_line_cells + k
                    strides[cell_slot, 0] = hit_slot
                    strides[cell_slot, 1] = hit_slot + coverage
                    cell_slot += 1
                    hit_slot += coverage
            if kmax >= 0:
                coverage_diff[kmax + 1] = 0
            for m in range(line_ptr[line], line_ptr[line + 1]):
                p = line_particles[m]
                dperp2 = _line_dperp2(line, p, coords, shape)
                r2 = radii[p] * radii[p]
                lo, hi = _line_interval(coords[p, ndim - 1], r2, dperp2, n_line_cells)
                for k in range(lo, hi + 1):
                    intersections[cursor[k]] = p
                    cursor[k] += 1


def balanced_blocks(weights: np.ndarray, n_blocks: int) -> np.ndarray:
    """
    Divide items into blocks of approximately equal total weight.

    Parameters
    ----------
    weights : ~numpy.ndarray
        Weight of each item.
    n_blocks : int
        Target number of blocks.

    Returns
    -------
    ~numpy.ndarray
        Block edges: block ``b`` contains items ``edges[b]:edges[b + 1]``.
    """
    cumulative = np.cumsum(weights)
    total = cumulative[-1] if cumulative.size > 0 else 0
    targets = np.linspace(0, total, n_blocks + 1)[1:-1]
    inner = np.minimum(
        np.searchsorted(cumulative, targets, side="left") + 1, weights.size
    )
    return np.unique(np.concatenate(([0], inner, [weights.size]))).astype(np.int64)


def n_blocks() -> int:
    """
    Get the number of blocks to split parallel work into (several per thread).

    Call within :func:`~martini_imager._threads.numba_threads`.

    Returns
    -------
    int
        The number of blocks.
    """
    return _BLOCKS_PER_THREAD * numba.get_num_threads()


def _prepare(
    grid_shape: Sequence[int], coords: np.ndarray, radii: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Validate and normalize the inputs of a search.

    Parameters
    ----------
    grid_shape : tuple or list
        Number of cells along each axis (length 2 or 3).
    coords : ~numpy.ndarray
        Search coordinates, shape ``(N, ndim)``, in cell units.
    radii : ~numpy.ndarray
        Search radii, shape ``(N,)``, in cell units.

    Returns
    -------
    tuple
        The shape as an int64 array, and C-contiguous float64 coordinates and radii.
    """
    shape = np.array([int(n) for n in grid_shape], dtype=np.int64)
    if shape.size not in (2, 3):
        raise ValueError("Grid search supports 2D or 3D grids only.")
    coords = np.ascontiguousarray(coords, dtype=np.float64)
    radii = np.ascontiguousarray(radii, dtype=np.float64)
    if coords.ndim != 2 or coords.shape[1] != shape.size:
        raise ValueError(f"coords must have shape (N, {shape.size}).")
    if radii.shape != (coords.shape[0],):
        raise ValueError("radii must have one entry per row of coords.")
    if not np.all(np.isfinite(coords)) or not np.all(np.isfinite(radii)):
        raise ValueError("coords and radii must be finite.")
    return shape, coords, radii


def count_grid_intersections(
    grid_shape: Sequence[int], coords: np.ndarray, radii: np.ndarray, nthreads: int = 1
) -> np.ndarray:
    """
    Count the grid cells whose centres are within the search radius of each coordinate.

    Parameters
    ----------
    grid_shape : tuple or list
        Number of cells along each axis (length 2 or 3).
    coords : ~numpy.ndarray
        Search coordinates, shape ``(N, ndim)``, in cell units (cell centres at integer
        coordinates).
    radii : ~numpy.ndarray
        Search radii, shape ``(N,)``, in cell units.
    nthreads : int, optional
        Number of threads, ``-1`` for as many as numba allows.

    Returns
    -------
    ~numpy.ndarray
        Number of cells overlapped by each coordinate.
    """
    shape, coords, radii = _prepare(grid_shape, coords, radii)
    with numba_threads(nthreads):
        return _count_hits(coords, radii, shape)


def find_grid_intersections(
    grid_shape: Sequence[int],
    coords: np.ndarray,
    radii: np.ndarray,
    nthreads: int = 1,
    timings: dict[str, float] | None = None,
) -> GridIntersections:
    """
    Find the grid cells whose centres are within the search radius of each coordinate.

    Parameters
    ----------
    grid_shape : tuple or list
        Number of cells along each axis (length 2 or 3).
    coords : ~numpy.ndarray
        Search coordinates, shape ``(N, ndim)``, in cell units (cell centres at integer
        coordinates).
    radii : ~numpy.ndarray
        Search radii, shape ``(N,)``, in cell units.
    nthreads : int, optional
        Number of threads, ``-1`` for as many as numba allows.
    timings : dict, optional
        If given, the wall-clock times (s) of the steps of the search are stored in it:
        ``"candidates"`` (listing candidate particles of each grid line),
        ``"count"`` (counting hits per line, parallel) and ``"fill"`` (recording the
        hits, parallel).

    Returns
    -------
    GridIntersections
        The overlaps, grouped by cell.
    """
    shape, coords, radii = _prepare(grid_shape, coords, radii)
    n_lines = int(np.prod(shape[:-1]))
    with numba_threads(nthreads):
        blocks = n_blocks()
        t0 = time.perf_counter()
        line_ptr, line_particles = _build_line_candidates(
            coords,
            radii,
            shape,
            _particle_blocks(radii, shape.size, numba.get_num_threads()),
        )
        t1 = time.perf_counter()
        line_hits = np.empty(n_lines, dtype=np.int64)
        line_cells_hit = np.empty(n_lines, dtype=np.int64)
        _count_line_hits(
            coords,
            radii,
            shape,
            line_ptr,
            line_particles,
            balanced_blocks(np.diff(line_ptr) + shape[-1], blocks),
            line_hits,
            line_cells_hit,
        )
        t2 = time.perf_counter()
        hit_ptr = np.zeros(n_lines + 1, dtype=np.int64)
        np.cumsum(line_hits, out=hit_ptr[1:])
        cell_ptr = np.zeros(n_lines + 1, dtype=np.int64)
        np.cumsum(line_cells_hit, out=cell_ptr[1:])
        intersections = np.empty(int(hit_ptr[-1]), dtype=np.int32)
        cell_indices = np.empty(int(cell_ptr[-1]), dtype=np.int64)
        strides = np.empty((int(cell_ptr[-1]), 2), dtype=np.int64)
        if intersections.size > 0:
            _fill_lines(
                coords,
                radii,
                shape,
                line_ptr,
                line_particles,
                balanced_blocks(line_hits + 1, blocks),
                hit_ptr,
                cell_ptr,
                intersections,
                cell_indices,
                strides,
            )
        t3 = time.perf_counter()
    if timings is not None:
        timings.update(candidates=t1 - t0, count=t2 - t1, fill=t3 - t2)
    return GridIntersections(intersections, cell_indices, strides)
