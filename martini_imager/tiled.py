"""Tiled rendering entry points for square images and cubic grids."""

from operator import index

import numpy as np
from numba import get_num_threads

from . import _wendland
from ._project_tiles import project_tiles
from ._threads import numba_threads
from ._tiled_cubic import tiled
from .deposit import _as_1d
from .kernels import DEFAULT_PIC_THRESHOLD_2D, DEFAULT_PIC_THRESHOLD_3D, KERNEL_GAMMA


def _render(
    dim,
    coords,
    h,
    weights,
    origin,
    cell_size,
    shape,
    periodic,
    kernel,
    pic_threshold,
    nthreads,
    verbose,
    timings,
):
    shape = tuple(map(index, shape))
    if len(shape) != dim or min(shape) <= 0 or len(set(shape)) != 1:
        raise ValueError("tiled rendering requires a square image or cubic grid")
    origin = np.asarray(origin, dtype=np.float64)
    if origin.shape != (dim,) or not np.isfinite(origin).all():
        raise ValueError("origin must contain one finite coordinate per grid axis")
    if not np.isfinite(cell_size) or cell_size <= 0:
        raise ValueError("cell_size must be finite and positive")
    coords = np.asarray(coords, dtype=np.float64)
    if coords.ndim != 2 or coords.shape[1] < dim:
        raise ValueError("coords must have one column per grid axis")
    n = shape[0]
    if dim == 2 and kernel == "cubic_spline":
        # Project directly in pixel coordinates. The parallel preparation pass
        # wraps positions and builds the block masks without a dummy z array.
        return project_tiles(
            coords, h, weights, origin, cell_size, n, periodic,
            pic_threshold, nthreads, verbose, timings,
        )
    extent = n * cell_size
    lengths = np.broadcast_to(_as_1d(h, len(coords), "h"), (len(coords),)) / extent
    weights = np.broadcast_to(
        _as_1d(1.0 if weights is None else weights, len(coords), "weights"),
        (len(coords),),
    )
    if not np.isfinite(lengths).all() or np.any(lengths < 0):
        raise ValueError("h must be finite and nonnegative")
    positions = [(coords[:, axis] - origin[axis]) / extent for axis in range(dim)]
    if any(not np.isfinite(axis).all() for axis in positions):
        raise ValueError("coords must be finite")
    if periodic or (dim == 2 and kernel == "wendland_c2"):
        gamma = (
            KERNEL_GAMMA if kernel == "cubic_spline" else _wendland._kernel.kernel_gamma
        )
        if np.any(lengths * gamma > 1):
            raise ValueError("periodic support radius cannot exceed the box width")
    if periodic:
        positions = [axis % 1.0 for axis in positions]
    if dim == 2:
        # Cubic projection ignores z. Wendland samples a periodic column,
        # preserving the particle's phase relative to the voxel centres.
        if kernel == "wendland_c2" and coords.shape[1] >= 3:
            z = coords[:, 2] / extent
            if not np.isfinite(z).all():
                raise ValueError("Wendland z coordinates must be finite")
            positions.append(z % 1.0)
        else:
            positions.append(np.full(len(coords), 0.5))
    with numba_threads(nthreads):
        if kernel == "cubic_spline":
            output = tiled(
                *positions,
                weights,
                lengths,
                n,
                dim,
                get_num_threads(),
                periodic,
                pic_threshold,
                verbose=verbose,
                timings=timings,
            ).reshape(shape)
        elif kernel == "wendland_c2":
            render = _wendland.render_2d if dim == 2 else _wendland.render_3d
            output = render(
                *positions,
                weights,
                lengths,
                n,
                box_x=float(periodic),
                box_y=float(periodic),
                box_z=1.0 if dim == 2 else float(periodic),
                verbose=verbose,
                timings=timings,
            )
            if dim == 2:
                output /= n
        else:
            raise ValueError("kernel must be 'cubic_spline' or 'wendland_c2'")
    output /= extent**dim
    return output


def project_tiled(
    coords,
    h,
    weights=None,
    *,
    origin,
    cell_size,
    shape,
    periodic=False,
    kernel="cubic_spline",
    pic_threshold=DEFAULT_PIC_THRESHOLD_2D,
    nthreads=1,
    verbose=False,
    timings=None,
):
    """Project onto a square image in units of weight per area."""
    return _render(
        2,
        coords,
        h,
        weights,
        origin,
        cell_size,
        shape,
        periodic,
        kernel,
        pic_threshold,
        nthreads,
        verbose,
        timings,
    )


def render_tiled(
    coords,
    h,
    weights=None,
    *,
    origin,
    cell_size,
    shape,
    periodic=False,
    kernel="cubic_spline",
    pic_threshold=DEFAULT_PIC_THRESHOLD_3D,
    nthreads=1,
    verbose=False,
    timings=None,
):
    """Deposit onto a cubic grid in units of weight per volume."""
    return _render(
        3,
        coords,
        h,
        weights,
        origin,
        cell_size,
        shape,
        periodic,
        kernel,
        pic_threshold,
        nthreads,
        verbose,
        timings,
    )
