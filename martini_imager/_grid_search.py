"""
Tree-less search for particles overlapping a uniform 2D or 3D grid.

Ported from ``martini._grid_search`` (MARTINI), keeping only the uniform grid search.

The grid has square (2D) or cubic (3D) cells of unit size, with cell centres at integer
coordinates. The grid is treated as a set of "lines" (rows of the last axis). A sphere
intersects a line in a contiguous interval of cells, found directly from the chord
half-width. :func:`_build_line_candidates` lists the particles that may intersect each
line, so that lines can then be processed independently (and in parallel) without write
collisions (see :mod:`martini_imager.deposit`).
"""

import math

import numba
import numpy as np
from numba import njit, prange

from ._atomic import atomic_fetch_add

#: Target number of blocks of work per thread, for load balancing.
_BLOCKS_PER_THREAD = 16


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
def _count_hits(
    coords: np.ndarray,
    radii: np.ndarray,
    shape: np.ndarray,
    blocks: np.ndarray,
    n_workers: int,
) -> np.ndarray:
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
    blocks : ~numpy.ndarray
        Coordinates are processed in blocks ``blocks[b]:blocks[b + 1]``, claimed
        dynamically by the threads.
    n_workers : int
        Number of threads.

    Returns
    -------
    ~numpy.ndarray
        Number of cell centres within the search radius of each coordinate.
    """
    ndim = shape.size
    n_line_cells = shape[ndim - 1]
    counts = np.zeros(coords.shape[0], dtype=np.int64)
    nb = blocks.size - 1
    next_block = np.zeros(1, dtype=np.int64)
    for _ in prange(n_workers):
        while True:
            b = atomic_fetch_add(next_block, 1)
            if b >= nb:
                break
            for p in range(blocks[b], blocks[b + 1]):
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
    n_workers: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    List the candidate particles for each grid line.

    Candidates are particles whose search radius may intersect the line; the exact
    intersection (possibly empty) is found later. Particles are processed in parallel in
    contiguous blocks (claimed dynamically by the threads), each with private per-line
    counters, so there are no write conflicts. Each block writes its particles to its
    own slots in each line's list, in block order, so the lists are in ascending
    particle order regardless of the blocks.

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
    n_workers : int
        Number of threads.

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
    next_block = np.zeros(1, dtype=np.int64)
    for _ in prange(n_workers):
        while True:
            b = atomic_fetch_add(next_block, 1)
            if b >= nb:
                break
            diff = block_counts[b]
            # a particle's candidate lines are contiguous in each row of the first axis,
            # so counts are accumulated as differences:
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
    next_block[0] = 0
    for _ in prange(n_workers):
        while True:
            b = atomic_fetch_add(next_block, 1)
            if b >= nb:
                break
            cursor = block_counts[b]
            for p in range(particle_blocks[b], particle_blocks[b + 1]):
                i0, i1 = _candidate_rows(p, coords, radii, shape)
                for i in range(i0, i1 + 1):
                    first, last = _candidate_lines(p, i, coords, radii, shape)
                    for line in range(first, last + 1):
                        line_particles[line_ptr[line] + cursor[line]] = p
                        cursor[line] += 1
    return line_ptr, line_particles


@njit(parallel=True, cache=True)
def _cumsum(values: np.ndarray, n_chunks: int) -> np.ndarray:
    """
    Compute a cumulative sum in parallel.

    Integer sums are exact; floating point sums depend (slightly) on ``n_chunks``.

    Parameters
    ----------
    values : ~numpy.ndarray
        One-dimensional array to sum.
    n_chunks : int
        Number of chunks summed in parallel.

    Returns
    -------
    ~numpy.ndarray
        The cumulative sum (same dtype as ``values``).
    """
    n = values.size
    out = np.empty_like(values)
    sums = np.zeros(n_chunks, dtype=values.dtype)
    for c in prange(n_chunks):
        total = 0
        for i in range(c * n // n_chunks, (c + 1) * n // n_chunks):
            total += values[i]
            out[i] = total
        sums[c] = total
    offsets = np.zeros(n_chunks, dtype=values.dtype)
    for c in range(1, n_chunks):
        offsets[c] = offsets[c - 1] + sums[c - 1]
    for c in prange(1, n_chunks):
        for i in range(c * n // n_chunks, (c + 1) * n // n_chunks):
            out[i] += offsets[c]
    return out


@njit(parallel=True, cache=True)
def _candidate_lines_estimate(radii: np.ndarray, ndim: int) -> np.ndarray:
    """
    Estimate the number of candidate lines of each particle.

    Parameters
    ----------
    radii : ~numpy.ndarray
        Search radii, in cell units.
    ndim : int
        Number of dimensions of the grid.

    Returns
    -------
    ~numpy.ndarray
        ``(2 * radii + 1) ** (ndim - 1)``.
    """
    estimate = np.empty(radii.size, dtype=np.float64)
    for p in prange(radii.size):
        estimate[p] = (2 * radii[p] + 1) ** (ndim - 1)
    return estimate


def uniform_blocks(n: int, n_blocks: int) -> np.ndarray:
    """
    Divide items into blocks of (nearly) equal numbers of items.

    Parameters
    ----------
    n : int
        Number of items.
    n_blocks : int
        Target number of blocks.

    Returns
    -------
    ~numpy.ndarray
        Block edges: block ``b`` contains items ``edges[b]:edges[b + 1]``.
    """
    return np.unique(np.linspace(0, n, max(min(n_blocks, n), 1) + 1).astype(np.int64))


def _particle_blocks(radii: np.ndarray, ndim: int, n_lines: int) -> np.ndarray:
    """
    Divide particles into blocks of similar work for :func:`_build_line_candidates`.

    The work of a particle is roughly its number of candidate lines. There are several
    blocks per thread (for load balancing), unless the per-block line counters (one
    ``int64`` per line per block) would need more than about 256 MB.

    Parameters
    ----------
    radii : ~numpy.ndarray
        Search radii, in cell units.
    ndim : int
        Number of dimensions of the grid.
    n_lines : int
        Number of grid lines.

    Returns
    -------
    ~numpy.ndarray
        Block edges, see :func:`balanced_blocks`.
    """
    threads = numba.get_num_threads()
    n = max(threads, min(_BLOCKS_PER_THREAD * threads, 2**25 // (n_lines + 1)))
    return balanced_blocks(_candidate_lines_estimate(radii, ndim), n)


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
    cumulative = _cumsum(np.ascontiguousarray(weights), numba.get_num_threads())
    total = cumulative[-1] if cumulative.size > 0 else 0
    targets = np.linspace(0, total, n_blocks + 1)[1:-1]
    inner = np.minimum(
        np.searchsorted(cumulative, targets, side="left") + 1, weights.size
    )
    return np.unique(np.concatenate(([0], inner, [weights.size]))).astype(np.int64)
