"""Optional wall-clock measurements at Numba stage boundaries."""
from time import perf_counter

import numpy as np
from numba import njit, objmode


@njit(cache=True)
def clock():
    # Enter Python briefly to read the same monotonic clock used by the wrapper.
    with objmode(now="float64"):
        now = perf_counter()
    return now


@njit(cache=True)
def stamp(times, index):
    if times.size:
        times[index] = clock()


def start(labels, verbose, timings):
    if not verbose and timings is None:
        return np.empty(0)
    marks = np.empty(len(labels) + 1)
    marks[0] = perf_counter()
    return marks


def report(marks, labels, verbose, timings, workers=None):
    if not marks.size:
        return
    marks[-1] = perf_counter()
    stages = dict(zip(labels, np.diff(marks).tolist()))
    stages["total"] = float(marks[-1] - marks[0])
    # Workers overlap in time, so keep these statistics separate from wall time.
    if workers is not None:
        for label, value in zip(("clear", "deposit", "sum_z"), workers.mean(axis=0)):
            stages[f"worker_mean_{label}"] = float(value)
        stages["worker_max_busy"] = float(workers.sum(axis=1).max())
    if timings is not None:
        timings.update(stages)
    if verbose:
        for name, seconds in stages.items():
            print(f"{name:24s} {seconds:10.6f} s")
