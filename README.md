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

## Tiled comparison

This branch adds `project_tiled` and `render_tiled` alongside the original
`project` and `render`. Pass the same particle arrays, grid origin, cell
size, periodic setting and thread count to compare the deposition methods.

```python
from martini_imager import project, project_tiled

options = dict(origin=(0, 0), cell_size=1 / 512, shape=(512, 512),
               periodic=True, nthreads=16)
reference = project(coords, h, masses, **options)
stats = {}
cubic = project_tiled(coords, h, masses, **options, timings=stats)
print(stats["spatial_index"], stats["deposit"])
wendland = project_tiled(coords, h, masses, **options, kernel="wendland_c2")
```

Use `render` and `render_tiled` with a three-element origin and shape for
the corresponding volume comparison.

- `kernel="cubic_spline"` is the default. It calls MARTINI's own cubic
  spline functions, including the analytic line-of-sight integral, and
  uses its float64 output and particle-in-cell thresholds. Floating-point
  sums can differ because contributions are accumulated in a different order.
- `kernel="wendland_c2"` uses the optimised tilescatter implementation with
  float32 voxels, its own single-cell cutoff, and float64 projection sums.
  The projection samples periodically along a line-of-sight domain starting
  at z = 0 and as deep as the image is wide. The third coordinate sets the
  phase within that domain. With two coordinate columns, particles are
  placed at mid-depth. Both projections return weight per unit area.
- The tiled entry points support square images and cubic grids. They process
  particles in input order, so keep the spatial ordering of SWIFT snapshots.
  `verbose=True` prints stage timings in seconds. Time the whole call for
  comparisons across methods.

### How the tiled cubic-spline projection works

1. **Prepare particles in parallel.** Each worker converts a block of 256
   particles to pixel coordinates, wraps periodic positions and records the
   strips of the image that their kernels can reach. Two 64-bit masks per
   block encode the x and y strips, including disjoint strips at opposite
   edges of a periodic box. This work appears under `spatial_index`.
2. **Assign tiles dynamically.** Workers claim 64 × 64 pixel tiles from a
   shared counter as they finish. Each tile has a single writer, so only
   the counter needs an atomic update.
3. **Deposit in input order.** A worker skips blocks whose masks miss its
   tile. For each remaining kernel it finds the interval of pixels inside
   the support circle on each row and evaluates `cubic_spline_2d` there.
   This keeps the summation order within a pixel independent of scheduling.

### Projection benchmarks

Elapsed seconds for a periodic 1024² gas-mass projection on COSMA's mad11
(Intel Xeon 6756E). Both methods used the same analytic cubic spline,
float64 accumulation and a particle-in-cell threshold of 1.70 pixels.
Each entry is one warmed call including coordinate preparation and
deposition, excluding snapshot loading and JIT compilation. No other
compute steps were active on the node when the benchmark runs started.

At 32 threads, `project_tiled` was 1.29× faster than `project` on L25m6
and 1.81× faster on L25m5. The two panels use different time scales.

![Wall time for MARTINI and tiled projections from 4 to 32 threads. Tiled took less time at every measured thread count on both snapshots.](docs/runtime.png)

The speedup curves divide each method's own four-thread time by its time
at the indicated thread count. The dashed line shows ideal linear scaling.
MARTINI scaled slightly better on L25m6, while tiled scaled better on L25m5.

![Speedup from 4 to 32 threads. On L25m6 MARTINI reached 7.42× and tiled 6.92×. On L25m5 MARTINI reached 7.08× and tiled 7.73×.](docs/speedup.png)

| Threads | L25m6 `project` | L25m6 `project_tiled` | L25m5 `project` | L25m5 `project_tiled` |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 59.08 | 42.56 | 187.24 | 112.81 |
| 8 | 29.84 | 22.17 | 94.62 | 56.62 |
| 16 | 15.38 | 11.62 | 49.88 | 29.06 |
| 24 | 10.52 | 7.92 | 34.28 | 19.50 |
| 32 | 7.96 | 6.15 | 26.44 | 14.59 |

The COLIBRE snapshots were L25m6 Thermal at z = 0 (49.9 million gas
particles) and L25m5 FID_VREL10 at z = 5 (424.5 million). Across the ten
comparisons, the sum of absolute pixel differences divided by the sum of
absolute reference pixel values was at most 2.1 × 10⁻¹⁵. The reference
was [upstream `project`](https://github.com/kyleaoman/martini_imager/tree/0d7577d627af1a9fe0366b5a9ce62b492339e279).

### Volume benchmarks

These runs use the same COLIBRE snapshots and mad11 CPU as the projection
benchmarks. Each point is one warmed call to `render` or `render_tiled`
on a periodic 512³ grid, including particle preparation and deposition.
Both methods sample the 3D cubic spline at voxel centres, accumulate in
float64 and use a particle-in-cell threshold of 1.87 cells.

At 32 threads, tiled rendering took 3.66 s versus 8.72 s on L25m6,
and 3.83 s versus 16.60 s on L25m5. Across all ten runs, the sum of
absolute voxel differences divided by the sum of absolute reference
values was below 1.3 × 10⁻¹⁷. The reference for each box was the
32-thread MARTINI volume. No other compute steps were active on mad11
when either sweep started.

`render_tiled` prepares particles in parallel and assigns 32 × 32
tiles dynamically. Each tile owns complete columns along z. The inner
loop visits only the segment of each column inside the kernel sphere,
splitting at periodic boundaries to keep writes contiguous.

![Wall time for MARTINI and tiled 512³ volume rendering on L25m6 and L25m5, from 4 to 32 threads.](docs/volume-runtime.png)

Each curve below uses its own four-thread time as the baseline. The
dashed line shows how speed would increase with perfect parallel scaling.

![Volume rendering speedup relative to four threads for both methods and both COLIBRE snapshots.](docs/volume-scaling.png)

### Throughput and relative performance

Throughput counts input gas particles per second. Each particle can
contribute to many pixels or voxels, so the amount of work per particle
depends on the snapshot, resolution and kernel.

![Million gas particles per second for 1024² projections with MARTINI and tiled deposition.](docs/projection-throughput.png)

![Million gas particles per second for 512³ volumes with MARTINI and tiled deposition.](docs/volume-throughput.png)

The time ratio compares the methods at the **same thread count**. Above
the dashed line, tiled is faster. Below it, MARTINI is faster. A ratio
of 2 means tiled takes half as long.

![Ratio of MARTINI wall time to tiled wall time for projection and volume rendering on both snapshots.](docs/relative-speed.png)

### Peak memory

Each measurement is the peak resident memory of a fresh process, including
input arrays, setup, working buffers and the output grid. Both renderers
used 32 threads on COSMA's mad12, with no other compute steps active at
launch. The snapshots, grid sizes, kernels and particle-in-cell thresholds
match the runtime benchmarks above.

| Snapshot | Render | MARTINI (GiB) | Tiled (GiB) | Peak memory saved |
| --- | --- | ---: | ---: | ---: |
| L25m6 | 1024² projection | 5.67 | 3.19 | 44% |
| L25m6 | 512³ volume | 6.74 | 4.53 | 33% |
| L25m5 | 1024² projection | 41.85 | 25.47 | 39% |
| L25m5 | 512³ volume | 45.14 | 29.63 | 34% |

### Attribution

The vendored code under `martini_imager/_wendland` derives from
[tilescatter](https://github.com/ojessop01/tilescatter) and is distributed
under LGPL-3.0-or-later. See `COPYING` and `COPYING.LESSER`.
