"""Control the number of threads used by numba."""

import contextlib
from collections.abc import Generator

import numba


def resolve_nthreads(nthreads: int) -> int:
    """
    Convert a requested thread count to an actual number of threads.

    Parameters
    ----------
    nthreads : int
        The requested number of threads. A value of ``-1`` means as many threads as
        numba allows.

    Returns
    -------
    int
        The number of threads to use.

    Raises
    ------
    ValueError
        If ``nthreads`` is not a positive integer or ``-1``.
    """
    if nthreads == -1:
        return int(numba.config.NUMBA_NUM_THREADS)
    if nthreads < 1:
        raise ValueError(f"nthreads must be a positive integer or -1, got {nthreads}.")
    return nthreads


@contextlib.contextmanager
def numba_threads(nthreads: int) -> Generator[None, None, None]:
    """
    Temporarily set the number of threads used by numba.

    Parameters
    ----------
    nthreads : int
        The number of threads to use, ``-1`` for as many as numba allows.
    """
    n = resolve_nthreads(nthreads)
    original = numba.get_num_threads()
    try:
        numba.set_num_threads(n)
        yield
    finally:
        numba.set_num_threads(original)
