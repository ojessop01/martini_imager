"""
Thread-safe deposition of SPH particles onto 2D images and 3D grids.

The approach is MARTINI's: particle-cell overlaps are found with a grid-first search
(:mod:`martini_imager._grid_search`) and grouped by cell, then each cell's sum is taken
by one thread, so no atomics or per-thread copies of the grid are needed, and the
summation order in each cell (ascending particle index) does not depend on the number of
threads. The grid is processed line by line (rows along its last axis): the overlaps of
a line are counted, listed by cell and summed in one go by one thread, so they never
need to be stored for the whole grid.
"""

import itertools
import math
import time
from collections.abc import Sequence

import numba
import numpy as np
from numba import njit, prange

from ._atomic import atomic_fetch_add
from ._grid_search import (
    _BLOCKS_PER_THREAD,
    _build_line_candidates,
    _count_hits,
    _cumsum,
    _line_dperp2,
    _line_interval,
    _particle_blocks,
    balanced_blocks,
    uniform_blocks,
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

#: Number of blocks of lines per thread (claimed dynamically, for load balancing).
_LINE_BLOCKS_PER_THREAD = 64

#: Default maximum number of particle-cell overlaps per batch (bounds the memory of the
#: candidate lists and per-thread buffers, typically a few hundred MB).
DEFAULT_MAX_OVERLAPS = 2**28


@njit(cache=True, inline="always")
def _cell_coord(
    coords: np.ndarray,
    p: int,
    d: int,
    origin: np.ndarray,
    cell_size: float,
    shape: np.ndarray,
    periodic: bool,
) -> float:
    """
    Convert a particle coordinate to cell units (cell centres at integer coordinates).

    Parameters
    ----------
    coords : ~numpy.ndarray
        Particle positions, shape ``(N, >=ndim)``.
    p : int
        Index of the particle.
    d : int
        Axis.
    origin : ~numpy.ndarray
        Lower corner of the grid.
    cell_size : float
        Side length of the cells.
    shape : ~numpy.ndarray
        Number of cells along each axis.
    periodic : bool
        Whether to wrap the coordinate into the grid (spanning the periodic box).

    Returns
    -------
    float
        The coordinate in cell units.
    """
    x = (coords[p, d] - origin[d]) / cell_size - 0.5
    if periodic:
        # cells span [-0.5, n - 0.5) along each axis:
        x = np.mod(x + 0.5, shape[d]) - 0.5
    return x


@njit(cache=True, inline="always")
def _faces_crossed(
    coords: np.ndarray,
    p: int,
    radius: float,
    origin: np.ndarray,
    cell_size: float,
    shape: np.ndarray,
) -> int:
    """
    Find the faces of a periodic box that a particle's search sphere crosses.

    Parameters
    ----------
    coords : ~numpy.ndarray
        Particle positions, shape ``(N, >=ndim)``.
    p : int
        Index of the particle.
    radius : float
        Search radius in cells.
    origin : ~numpy.ndarray
        Lower corner of the grid.
    cell_size : float
        Side length of the cells.
    shape : ~numpy.ndarray
        Number of cells along each axis (the box).

    Returns
    -------
    int
        Bit mask: bit ``2 * d`` is set if the lower face along axis ``d`` is crossed,
        bit ``2 * d + 1`` if the upper face is.
    """
    mask = 0
    for d in range(shape.size):
        x = _cell_coord(coords, p, d, origin, cell_size, shape, True)
        if x - radius < -0.5:
            mask |= 1 << (2 * d)
        if x + radius > shape[d] - 0.5:
            mask |= 1 << (2 * d + 1)
    return mask


def _shift_masks(shifts: np.ndarray) -> np.ndarray:
    """
    Find the faces a particle must cross for each periodic image to overlap the box.

    Parameters
    ----------
    shifts : ~numpy.ndarray
        Shifts of the images in box lengths, shape ``(n_shifts, ndim)``.

    Returns
    -------
    ~numpy.ndarray
        Bit masks of faces (see :func:`_faces_crossed`): an image shifted by ``+1``
        along an axis needs the lower face to be crossed, by ``-1`` the upper face.
    """
    masks = np.zeros(shifts.shape[0], dtype=np.int64)
    for d in range(shifts.shape[1]):
        masks |= np.where(shifts[:, d] == 1, 1 << (2 * d), 0)
        masks |= np.where(shifts[:, d] == -1, 1 << (2 * d + 1), 0)
    return masks


@njit(parallel=True, cache=True)
def _particle_arrays(
    coords: np.ndarray,
    h: np.ndarray,
    weights: np.ndarray,
    origin: np.ndarray,
    cell_size: float,
    shape: np.ndarray,
    pic_threshold: float,
    shifts: np.ndarray,
    shift_masks: np.ndarray,
    blocks: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """
    Convert particle properties to cell units, adding periodic ghosts if needed.

    Parameters
    ----------
    coords : ~numpy.ndarray
        Particle positions, shape ``(N, >=ndim)``.
    h : ~numpy.ndarray
        Smoothing lengths (SWIFT convention), shape ``(N,)`` or ``(1,)``.
    weights : ~numpy.ndarray
        Particle weights, shape ``(N,)`` or ``(1,)``.
    origin : ~numpy.ndarray
        Lower corner of the grid.
    cell_size : float
        Side length of the cells.
    shape : ~numpy.ndarray
        Number of cells along each axis.
    pic_threshold : float
        Compact support radius (in cells) below which particles are deposited in the
        cell containing them.
    shifts : ~numpy.ndarray
        The shifts (in box lengths) of the periodic images, shape ``(n_shifts, ndim)``.
        If not empty, the grid is a periodic box: particles are wrapped into it, and
        ghosts are appended (ordered by shift, then by particle) for those whose search
        spheres cross its faces.
    shift_masks : ~numpy.ndarray
        The faces that must be crossed for each image, see :func:`_shift_masks`.
    blocks : ~numpy.ndarray
        Particles are processed in parallel in blocks ``blocks[b]:blocks[b + 1]``.

    Returns
    -------
    tuple
        Positions in cell units (cell centres at integer coordinates), shape
        ``(N + n_ghosts, ndim)``, compact support radii in cells, search radii in cells,
        particle-in-cell flags and weights; and an error code: 0 for success, 1 for
        non-finite positions or smoothing lengths, 2 for search radii (in a periodic
        box) larger than the box.
    """
    n = coords.shape[0]
    ndim = shape.size
    periodic = shifts.shape[0] > 0
    n_shifts = shifts.shape[0]
    nb = blocks.size - 1
    # a sphere of radius sqrt(ndim)/2 always reaches the centre of the containing cell:
    pic_radius = math.sqrt(ndim) / 2
    counts = np.zeros((n_shifts, nb), dtype=np.int64)
    errors = np.zeros(nb, dtype=np.int64)
    for b in prange(nb):
        for p in range(blocks[b], blocks[b + 1]):
            Hp = KERNEL_GAMMA * (h[p] if h.size > 1 else h[0]) / cell_size
            radius = pic_radius if Hp < pic_threshold else Hp
            finite = math.isfinite(radius)
            for d in range(ndim):
                finite = finite and math.isfinite(coords[p, d])
            if not finite:
                errors[b] = 1
                continue
            if periodic:
                for d in range(ndim):
                    if radius > shape[d]:
                        errors[b] = 2
                faces = _faces_crossed(coords, p, radius, origin, cell_size, shape)
                if faces:
                    for s in range(n_shifts):
                        if (faces & shift_masks[s]) == shift_masks[s]:
                            counts[s, b] += 1
    error = errors.max() if nb > 0 else 0
    # each (shift, block) writes its ghosts from its own offset, ordered by shift, then
    # by block:
    offsets = np.empty((n_shifts, nb), dtype=np.int64)
    total = n
    for s in range(n_shifts):
        for b in range(nb):
            offsets[s, b] = total
            total += counts[s, b]
    if error:
        total = n
    x = np.empty((total, ndim), dtype=np.float64)
    H = np.empty(total, dtype=np.float64)
    radii = np.empty(total, dtype=np.float64)
    is_pic = np.empty(total, dtype=np.bool_)
    w = np.empty(total, dtype=np.float64)
    if error:
        return x, H, radii, is_pic, w, error
    for b in prange(nb):
        cursor = offsets[:, b].copy()
        for p in range(blocks[b], blocks[b + 1]):
            Hp = KERNEL_GAMMA * (h[p] if h.size > 1 else h[0]) / cell_size
            H[p] = Hp
            is_pic[p] = Hp < pic_threshold
            radii[p] = pic_radius if Hp < pic_threshold else Hp
            w[p] = weights[p] if weights.size > 1 else weights[0]
            for d in range(ndim):
                x[p, d] = _cell_coord(coords, p, d, origin, cell_size, shape, periodic)
            faces = (
                _faces_crossed(coords, p, radii[p], origin, cell_size, shape)
                if periodic
                else 0
            )
            if not faces:
                continue
            for s in range(n_shifts):
                if (faces & shift_masks[s]) == shift_masks[s]:
                    g = cursor[s]
                    cursor[s] += 1
                    for d in range(ndim):
                        x[g, d] = x[p, d] + shifts[s, d] * shape[d]
                    H[g] = H[p]
                    radii[g] = radii[p]
                    is_pic[g] = is_pic[p]
                    w[g] = w[p]
    return x, H, radii, is_pic, w, 0


@njit(parallel=True, cache=True)
def _deposit_lines(
    grid: np.ndarray,
    x: np.ndarray,
    H: np.ndarray,
    radii: np.ndarray,
    is_pic: np.ndarray,
    w: np.ndarray,
    shape: np.ndarray,
    line_ptr: np.ndarray,
    line_particles: np.ndarray,
    line_blocks: np.ndarray,
    n_workers: int,
) -> None:
    """
    Find the cells that the candidates of each grid line overlap and deposit into them.

    Blocks of lines are claimed dynamically by the threads. Each line is processed by
    one thread in three passes over its candidates: counting the overlaps of each cell,
    filling a (thread-local) list of the overlapping particles grouped by cell, and
    summing the kernel-weighted weights in each cell (in ascending particle index, so
    results do not depend on the number of threads). Each cell is written by exactly
    one thread, so no atomics or per-thread copies of the grid are needed.

    Parameters
    ----------
    grid : ~numpy.ndarray
        The flattened (C-order) grid, modified in place.
    x : ~numpy.ndarray
        Positions in cell units, shape ``(N, ndim)``.
    H : ~numpy.ndarray
        Compact support radii in cells.
    radii : ~numpy.ndarray
        Search radii in cells.
    is_pic : ~numpy.ndarray
        Particles deposited in the cell containing them.
    w : ~numpy.ndarray
        Weights.
    shape : ~numpy.ndarray
        Number of cells along each axis (length 2 or 3).
    line_ptr : ~numpy.ndarray
        Candidate list offsets, see :func:`_build_line_candidates`.
    line_particles : ~numpy.ndarray
        Candidate lists, see :func:`_build_line_candidates`.
    line_blocks : ~numpy.ndarray
        Lines are processed in blocks ``line_blocks[b]:line_blocks[b + 1]``.
    n_workers : int
        Number of threads.
    """
    ndim = shape.size
    n_line_cells = shape[ndim - 1]
    nb = line_blocks.size - 1
    max_candidates = 0
    for line in range(line_blocks[0], line_blocks[nb]):
        max_candidates = max(max_candidates, line_ptr[line + 1] - line_ptr[line])
    next_block = np.zeros(1, dtype=np.int64)
    for _ in prange(n_workers):
        coverage_diff = np.zeros(n_line_cells + 1, dtype=np.int64)
        cell_start = np.empty(n_line_cells, dtype=np.int64)
        cursor = np.empty(n_line_cells, dtype=np.int64)
        lo_of = np.empty(max_candidates, dtype=np.int64)
        hi_of = np.empty(max_candidates, dtype=np.int64)
        overlaps = np.empty(4 * max_candidates, dtype=np.int32)
        while True:
            b = atomic_fetch_add(next_block, 1)
            if b >= nb:
                break
            for line in range(line_blocks[b], line_blocks[b + 1]):
                first = line_ptr[line]
                n_candidates = line_ptr[line + 1] - first
                # count the overlaps of each cell:
                kmin = n_line_cells
                kmax = -1
                for m in range(n_candidates):
                    p = line_particles[first + m]
                    lo, hi = _line_interval(
                        x[p, ndim - 1],
                        radii[p] * radii[p],
                        _line_dperp2(line, p, x, shape),
                        n_line_cells,
                    )
                    lo_of[m] = lo
                    hi_of[m] = hi
                    if hi >= lo:
                        coverage_diff[lo] += 1
                        coverage_diff[hi + 1] -= 1
                        kmin = min(kmin, lo)
                        kmax = max(kmax, hi)
                if kmax < 0:
                    continue
                n_overlaps = 0
                coverage = 0
                for k in range(kmin, kmax + 1):
                    coverage += coverage_diff[k]
                    coverage_diff[k] = 0
                    cell_start[k] = n_overlaps
                    cursor[k] = n_overlaps
                    n_overlaps += coverage
                coverage_diff[kmax + 1] = 0
                if n_overlaps > overlaps.size:
                    overlaps = np.empty(2 * n_overlaps, dtype=np.int32)
                # list the overlapping particles grouped by cell, ascending in each:
                for m in range(n_candidates):
                    p = line_particles[first + m]
                    for k in range(lo_of[m], hi_of[m] + 1):
                        overlaps[cursor[k]] = p
                        cursor[k] += 1
                # sum over the particles in each cell:
                if ndim == 2:
                    i = line
                    j = 0
                else:
                    i = line // shape[1]
                    j = line - i * shape[1]
                for k in range(kmin, kmax + 1):
                    if cursor[k] == cell_start[k]:
                        continue
                    total = 0.0
                    for m in range(cell_start[k], cursor[k]):
                        p = overlaps[m]
                        if ndim == 2:
                            dx = x[p, 0] - i
                            dy = x[p, 1] - k
                            if is_pic[p]:
                                W = pic_2d(dx, dy)
                            else:
                                W = cubic_spline_2d(dx, dy, H[p])
                        else:
                            dx = x[p, 0] - i
                            dy = x[p, 1] - j
                            dz = x[p, 2] - k
                            if is_pic[p]:
                                W = pic_3d(dx, dy, dz)
                            else:
                                W = cubic_spline_3d(dx, dy, dz, H[p])
                        total += w[p] * W
                    grid[line * n_line_cells + k] += total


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
    cumulative = _cumsum(counts, numba.get_num_threads())
    while start < n:
        offset = cumulative[start - 1] if start > 0 else 0
        stop = int(np.searchsorted(cumulative, offset + max_overlaps, side="right"))
        stop = max(stop, start + 1)
        batches.append(slice(start, stop))
        start = stop
    return batches


def _as_1d(values: np.ndarray | float, npart: int, name: str) -> np.ndarray:
    """
    Check a per-particle property, given as an array or scalar.

    Parameters
    ----------
    values : ~numpy.ndarray or float
        The values, shape ``(npart,)`` or scalar.
    npart : int
        Number of particles.
    name : str
        Name of the property (for error messages).

    Returns
    -------
    ~numpy.ndarray
        Contiguous float64 array of shape ``(npart,)``, or ``(1,)`` for a scalar.
    """
    values = np.asarray(values, dtype=np.float64)
    if values.ndim == 0:
        return values.reshape(1)
    if values.shape != (npart,):
        raise ValueError(f"{name} must be a scalar or have shape (N,).")
    return np.ascontiguousarray(values)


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
    h = _as_1d(h, npart, "h")
    weights = _as_1d(1.0 if weights is None else weights, npart, "weights")
    if cell_size <= 0:
        raise ValueError("cell_size must be positive.")
    grid = np.zeros(int(np.prod(shape_arr)), dtype=np.float64)
    shifts = np.array(
        [s for s in itertools.product((-1, 0, 1), repeat=ndim) if any(s) and periodic],
        dtype=np.int64,
    ).reshape(-1, ndim)
    with numba_threads(nthreads):
        threads = numba.get_num_threads()
        x, H, radii, is_pic, w, error = _particle_arrays(
            coords,
            h,
            weights,
            np.asarray(origin, dtype=np.float64),
            float(cell_size),
            shape_arr,
            float(pic_threshold),
            shifts,
            _shift_masks(shifts),
            uniform_blocks(npart, _BLOCKS_PER_THREAD * threads),
        )
        if error == 1:
            raise ValueError("coords and h must be finite.")
        if error == 2:
            raise ValueError(
                "Periodic deposition requires search radii no larger than the box."
            )
        t_prep = time.perf_counter()
        counts = _count_hits(
            x,
            radii,
            shape_arr,
            uniform_blocks(x.shape[0], _BLOCKS_PER_THREAD * threads),
            threads,
        )
        batches = _batches(counts, max_overlaps)
        t_count = time.perf_counter()
        if verbose:
            print(
                f"Depositing {npart} particles ({x.shape[0] - npart} periodic ghosts, "
                f"{np.count_nonzero(is_pic[:npart])} particle-in-cell) on a "
                f"{shape_arr.tolist()} grid with {threads} threads: "
                f"{int(counts.sum())} overlaps in {len(batches)} batch(es)."
            )
            print(
                f"  Setup {t_prep - t_start:.3f}s, counting overlaps "
                f"{t_count - t_prep:.3f}s."
            )
        n_lines = int(np.prod(shape_arr[:-1]))
        for b, batch in enumerate(batches):
            if counts[batch].sum() == 0:
                continue
            t0 = time.perf_counter()
            bx = x[batch]
            bradii = radii[batch]
            line_ptr, line_particles = _build_line_candidates(
                bx, bradii, shape_arr, _particle_blocks(bradii, ndim, n_lines), threads
            )
            t1 = time.perf_counter()
            _deposit_lines(
                grid,
                bx,
                H[batch],
                bradii,
                is_pic[batch],
                w[batch],
                shape_arr,
                line_ptr,
                line_particles,
                balanced_blocks(
                    np.diff(line_ptr) + 1, _LINE_BLOCKS_PER_THREAD * threads
                ),
                threads,
            )
            t2 = time.perf_counter()
            if verbose:
                print(
                    f"  Batch {b + 1}/{len(batches)}: "
                    f"{batch.stop - batch.start} particles, "
                    f"{int(counts[batch].sum())} overlaps. Candidate lines "
                    f"{t1 - t0:.3f}s ({line_particles.size} candidates), "
                    f"deposit {t2 - t1:.3f}s."
                )
    grid = grid.reshape(tuple(shape_arr))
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
