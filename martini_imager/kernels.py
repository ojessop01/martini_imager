"""
Cubic spline (M4) kernel, ported from ``martini.sph_kernels`` (MARTINI).

All functions take offsets and the compact support radius ``H`` in cell units (the
kernel is zero for ``r >= H``). Smoothing lengths in the SWIFT convention convert as
``H = KERNEL_GAMMA * h``.
"""

import math

import numpy as np
from numba import njit

#: Ratio of compact support radius to smoothing length for the cubic spline (SWIFT).
KERNEL_GAMMA = 1.825742

#: Ratio of compact support radius to FWHM of the cubic spline.
H_PER_FWHM = 1.3843671526381123

#: Default thresholds on ``H`` in cells, below which particles are deposited in the cell
#: containing them. Above these, the worst-case error in the total weight deposited by a
#: particle (over its position within a cell) stays below 1% for the point-evaluated
#: kernels, found numerically. (In FWHM, 1.23 cells for the projected kernel, MARTINI's
#: ``min_valid_size``, and 1.35 cells for the 3D kernel.)
DEFAULT_PIC_THRESHOLD_2D = 1.70
DEFAULT_PIC_THRESHOLD_3D = 1.87

# normalization of the projected kernel on the interval [0, 2), s.t. it integrates to 1
# (martini.sph_kernels uses 1.59689476201133, tuned to its slightly wrong expression for
# the inner region, see _ia_inner):
_NORM_2D = math.pi / 2


@njit(cache=True, inline="always")
def _ia_inner(R2: float) -> float:
    """
    Evaluate the cubic spline line-of-sight integral expression for ``0 < R2 <= 1``.

    Parameters
    ----------
    R2 : float
        Squared dimensionless cylindrical radius (on the interval ``[0, 2)``).

    Returns
    -------
    float
        Result of the expression (without normalization).
    """
    A = math.sqrt(1 - R2)
    B = math.sqrt(4 - R2)
    I1 = (
        A
        - 0.5 * A**3
        - 1.5 * R2 * A
        + 3.0 / 32.0 * A * (3 * R2 + 2)
        + 9.0 / 32.0 * R2 * R2 * (math.log(1 + A) - math.log(math.sqrt(R2)))
    )
    I3 = (
        -B * (3 * R2 + 56) / 4.0
        # (martini.sph_kernels has 4 * R2 in place of 3 * R2 here, up to 4.7% wrong)
        + A * (3 * R2 + 50) / 8.0
        - 3.0 / 8.0 * R2 * (R2 + 16) * math.log((2 + B) / (1 + A))
        + 2 * (3 * R2 + 4) * (B - A)
        + 2 * (B**3 - A**3)
    )
    return I1 + 0.25 * I3


@njit(cache=True, inline="always")
def _ia_outer(R2: float) -> float:
    """
    Evaluate the cubic spline line-of-sight integral expression for ``1 < R2 <= 4``.

    Parameters
    ----------
    R2 : float
        Squared dimensionless cylindrical radius (on the interval ``[0, 2)``).

    Returns
    -------
    float
        Result of the expression (without normalization).
    """
    B = math.sqrt(4 - R2)
    I2 = (
        -B * (3 * R2 + 56) / 4.0
        - 3.0 / 8.0 * R2 * (R2 + 16) * math.log((2 + B) / math.sqrt(R2))
        + 2 * (3 * R2 + 4) * B
        + 2 * B**3
    )
    return 0.25 * I2


@njit(cache=True, inline="always")
def cubic_spline_2d(dx: float, dy: float, H: float) -> float:
    """
    Evaluate the line-of-sight integral of the cubic spline kernel.

    Evaluated at the cell centre (not averaged over the cell), as in MARTINI.

    Parameters
    ----------
    dx : float
        Offset from the cell centre to the particle along the first axis, in cells.
    dy : float
        Offset from the cell centre to the particle along the second axis, in cells.
    H : float
        Compact support radius, in cells.

    Returns
    -------
    float
        Projected kernel, per unit cell area.
    """
    R2 = 4 * (dx * dx + dy * dy) / (H * H)
    if R2 == 0:
        retval = 11.0 / 16.0 + 0.25 * 0.25
    elif R2 <= 1:
        retval = _ia_inner(R2)
    elif R2 <= 4:
        retval = _ia_outer(R2)
    else:
        return 0.0
    # rescaling from interval [0, 2) to [0, 1) requires mult. by 4:
    return retval / _NORM_2D / (H * H) * 4


@njit(cache=True, inline="always")
def cubic_spline_3d(dx: float, dy: float, dz: float, H: float) -> float:
    """
    Evaluate the cubic spline kernel at the cell centre.

    Parameters
    ----------
    dx : float
        Offset from the cell centre to the particle along the first axis, in cells.
    dy : float
        Offset from the cell centre to the particle along the second axis, in cells.
    dz : float
        Offset from the cell centre to the particle along the third axis, in cells.
    H : float
        Compact support radius, in cells.

    Returns
    -------
    float
        Kernel value, per unit cell volume.
    """
    q = math.sqrt(dx * dx + dy * dy + dz * dz) / H
    if q < 0.5:
        W = 1 - 6 * q * q + 6 * q * q * q
    elif q <= 1:
        W = 2 * (1 - q) ** 3
    else:
        return 0.0
    return W * (8 / np.pi) / (H * H * H)


@njit(cache=True, inline="always")
def pic_2d(dx: float, dy: float) -> float:
    """
    Indicate whether a particle is in a cell (half-open, so each is in exactly one).

    Parameters
    ----------
    dx : float
        Offset from the cell centre to the particle along the first axis, in cells.
    dy : float
        Offset from the cell centre to the particle along the second axis, in cells.

    Returns
    -------
    float
        ``1`` if the particle is in the cell, else ``0`` (per unit cell area).
    """
    return 1.0 if (-0.5 <= dx < 0.5 and -0.5 <= dy < 0.5) else 0.0


@njit(cache=True, inline="always")
def pic_3d(dx: float, dy: float, dz: float) -> float:
    """
    Indicate whether a particle is in a cell (half-open, so each is in exactly one).

    Parameters
    ----------
    dx : float
        Offset from the cell centre to the particle along the first axis, in cells.
    dy : float
        Offset from the cell centre to the particle along the second axis, in cells.
    dz : float
        Offset from the cell centre to the particle along the third axis, in cells.

    Returns
    -------
    float
        ``1`` if the particle is in the cell, else ``0`` (per unit cell volume).
    """
    return 1.0 if (-0.5 <= dx < 0.5 and -0.5 <= dy < 0.5 and -0.5 <= dz < 0.5) else 0.0
