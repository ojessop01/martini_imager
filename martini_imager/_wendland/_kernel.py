"""Wendland C2 kernel adapted from swiftsimio (LGPL-3.0-or-later)."""

import numpy as np
from numba import njit

# Taken from Dehnen & Aly 2012
kernel_gamma = 1.936492
kernel_constant = 21.0 * 0.31830988618379067154 / 2.0


@njit(cache=True, fastmath=True)
def kernel(r: float | np.float32, H: float | np.float32) -> float:
    """
    Kernel implementation for swiftsimio.

    Parameters
    ----------
    r : float or np.float32
        Distance from particle.

    H : float or np.float32
        Kernel width (i.e. radius of compact support of kernel).

    Returns
    -------
    float
        Contribution to density by particle at distance `r`.

    Notes
    -----
    Swiftsimio uses the Wendland-C2 kernel as described in [1]_.

    References
    ----------
    .. [1] Dehnen W., Aly H., 2012, MNRAS, 425, 1068
    """
    inverse_H = 1.0 / H
    ratio = r * inverse_H

    kernel = 0.0

    if ratio < 1.0:
        one_minus_ratio = 1.0 - ratio
        one_minus_ratio_2 = one_minus_ratio * one_minus_ratio
        one_minus_ratio_4 = one_minus_ratio_2 * one_minus_ratio_2

        kernel = max(one_minus_ratio_4 * (1.0 + 4.0 * ratio), 0.0)

        kernel *= kernel_constant * inverse_H * inverse_H * inverse_H

    return kernel
