# martini_imager

Thread-safe deposition of SPH particles onto 2D images (`project`) and 3D grids
(`render`), stripped down from MARTINI's numba-accelerated source insertion.

## Method

1. **Grid-first overlap search** (`_grid_search.py`, ported from `martini._grid_search`).
   The grid is treated as lines along its last axis. A particle's search sphere meets a
   line in a contiguous interval of cells, found from the chord half-width. The
   candidate particles of each line are listed first (in parallel over particles, with
   private per-line counters, so the lists are in ascending particle order). No tree is
   built.
2. **Line-parallel deposition** (`deposit.py`). Each line is processed by one thread, in
   three passes over its candidates: count the overlaps of each cell, list the
   overlapping particles grouped by cell (in a thread-local buffer), and sum the
   kernel-weighted weights in each cell. Each cell is written by one thread only, so no
   atomics or per-thread grids are needed. Summation within a cell is in ascending
   particle index, so results are bitwise identical for any `nthreads` (but not for
   different batching, which changes the rounding at the ~1e-14 level). The overlaps
   are never stored for the whole grid, so memory use is set by the candidate lists.
3. **Batching.** Particles are split into batches of at most `max_overlaps` overlaps
   (counted in advance), which limits the memory of the candidate lists and of the
   per-thread buffers.
4. **Load balancing.** numba's `prange` splits work statically between threads, which
   is slow on CPUs with performance and efficiency cores, or when work is uneven
   (clustered particles). Instead, threads claim blocks of work (particles or lines)
   from a shared atomic counter (`_atomic.py`) as they finish. The setup (unit
   conversion, periodic ghosts) is also parallel.

## Conventions

- `h` is the SWIFT smoothing length. The cubic spline's compact support is
  `H = KERNEL_GAMMA * h` (`KERNEL_GAMMA = 1.825742`).
- The grid has square or cubic cells of side `cell_size`, starting at `origin`, with
  `shape` cells along each axis. Kernels are evaluated at cell centres (no
  sub-sampling, no renormalisation).
- `project` integrates the 3D cubic spline analytically along the third axis, over all
  particles. Permute the coordinate columns to project along another axis.
- Particles with `H < pic_threshold` (in cells) are deposited entirely in the cell
  containing them (particle-in-cell). Cells are half-open, so each particle lands in
  exactly one cell. The defaults (1.70 cells for `project`, 1.87 for `render`) are where
  the worst-case error in the total weight deposited by a particle (over its position
  within a cell) drops below 1%. Below them, the point-evaluated kernel loses or gains
  up to ~90% (2D) or ~150% (3D) of the weight at H = 1 cell; PIC conserves it exactly.
- Output is `sum(weight * W)`: weight per unit area (2D) or per unit volume (3D).
- `periodic=True` treats the grid as the periodic box (`shape * cell_size`). It wraps
  particles into the box and adds ghost copies of those whose kernels cross a face.

## Usage

```python
import numpy as np
from martini_imager import project, render

coords = np.random.default_rng(0).uniform(0, 1, (10**6, 3))
h = np.full(10**6, 0.005)
masses = np.ones(10**6)

surface_density = project(
    coords,
    h,
    masses,
    origin=(0, 0),
    cell_size=1 / 1024,
    shape=(1024, 1024),
    periodic=True,
    nthreads=-1,
)
density = render(
    coords,
    h,
    masses,
    origin=(0, 0, 0),
    cell_size=1 / 256,
    shape=(256, 256, 256),
    periodic=True,
    nthreads=-1,
)
```

A mass-weighted mean of a field `f` is `project(..., masses * f) / project(..., masses)`.

## Notes

- Memory use beyond the inputs, for ~5e7 particles with ~4e9 overlaps (2D), is about
  3.7 GB with the default `max_overlaps` (2^28, 15 batches) and 5.3 GB in one batch
  (2^32); about 2 GB of that is the particle data in cell units. Batching adds little
  run time.
- The compiled functions are cached (`cache=True`). numba doesn't invalidate the cache
  of `deposit.py` when the inlined kernels in `kernels.py` change, so delete the
  `__pycache__` directories after editing the kernels.
- The projected kernel uses the exact analytic line-of-sight integral. This corrects a
  term in MARTINI's inner-region expression (`martini.sph_kernels._cubic_spline_ia_inner`),
  together with its normalisation constant.

## Tests

`python -m pytest tests`
