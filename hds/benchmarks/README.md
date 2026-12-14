# Comparison with the Gell program

[Gell](https://github.com/PhantomOtter/Gell) (Du et al., PLoS ONE 18(7): e0288721, 2023) is another GPU implementation of the same hanging-drop-spheroid benchmark. This directory holds a measured
baseline of the Gell program on the machine below, the workload it was run with, the numerical comparison with `hdsgpu`, and everything needed to repeat it. **Gell has no licence that permits
redistribution: nothing of Gell is in this repository.** The scripts fetch Gell's public commit archive over HTTPS onto your machine, patch a local copy (the patches only set run-time
configuration and measurement aids, listed below) and build it there.

## Measured baseline

Machine: NVIDIA GeForce RTX 4090 (driver 610.88), Docker container with CUDA 12.6 and PyTorch 2.14.1, 2026-12-14. Gell commit `8dbef194507e8326264b294c6ae22561cd2e8eb9` (2023-09-11), archive SHA-256
`81d82e38f4880f90d6f2cb0a6c4ee2b239cfc1cadb224bf7ba0948e25431f759` (the downloaded archive matched). Raw outputs: `baseline/`.

### Workload (identical for every row)

| item | value |
|---|---|
| domain | 100 x 100 x 100 voxels of 20 um (2 mm cube), oxygen with 38 mmHg Dirichlet border of two voxel layers |
| oxygen | D = 1e5 um^2/min, decay 0.1 /min, uptake 10 /min per live cell, dead-cell uptake factor 0.1 |
| clocks | diffusion step 0.01 min, mechanics step 0.1 min, phenotype step 6 min: 100 diffusion steps, 10 mechanics updates and 1/6 phenotype update per simulated minute |
| cells | 1,157 initial cells (Gell: its random ball; hdsgpu: the half spheroid of `SPECIFICATION.md`); the count stays 1,157 in the timed interval (no division yet) |
| timed interval | Gell: 66 simulated minutes = 11 iterations of 6 minutes, the first dropped (warm-up), three runs; hdsgpu: 15 interleaved windows of 6 simulated minutes per tier, two runs |
| Gell patches | `Voxel_length` 25 -> 20 um, `Cell_Init_num` 2347 -> 1157, `Max_Simulation_Time` 66 min, output path, per-iteration time print on, the final `pause` call removed, `clock()` -> elapsed wall time (`gell/gb_clock.h`); built with `nvcc -O3` for the GPU's architecture. See `gell/patch_gell.sh` |

### Diffusion step (one uptake application + three sweeps over the 100^3 field), microseconds

| implementation | per step | speed-up over Gell as shipped |
|---|---|---|
| Gell float32, as shipped (five kernels, a device synchronisation after each) | 196.0 | 1.00x |
| Gell float32, the same kernels launched back to back (one synchronisation) | 109.6 | 1.79x |
| Gell float32 mesh with the HDS-model sweeps of `gell/gb_equiv.cuh` (below), synchronised after every kernel / back to back | 242.3 / 62.4 | 0.81x / 3.14x |
| hdsgpu `fp32` (solver 49.4 + uptake pass 7.1) | **56.6** | **3.46x** |
| hdsgpu `fp64` (111.9 + 7.5) | 119.5 | 1.64x |

The synchronised timing of the Gell step varied between 196 and 242 us over four measurements of the two configurations (a first run of this baseline gave 206 / 197), the back-to-back timing between
62 and 64 us (HDS-model sweeps) and 109 and 110 us (shipped): the back-to-back figures are the stable ones.

### Full simulation, seconds per simulated minute (1,157 cells)

| implementation | median | best window | speed-up over Gell as shipped (median / best) |
|---|---|---|---|
| Gell float32, as shipped | 0.0361 | 0.0238 | 1.00x |
| Gell float32 mesh with the HDS-model sweeps | 0.0174 | 0.0162 | 2.08x / 1.47x |
| hdsgpu `fp32` | 0.0125 | 0.0104 | 2.88x / 2.28x |
| hdsgpu `fp64` | 0.0212 | 0.0165 | 1.71x / 1.44x |

(30 Gell iterations and 30 hdsgpu windows per row. The best window is the capability of the code; the median includes host-side jitter, which only ever adds time. The GPU clock was not locked: the
timings of one program drifted by up to 1.5x between runs, which is why the tiers are measured in interleaved rounds.)

**Reading the two comparisons.** Against Gell *as shipped*, both hdsgpu tiers are 1.7 to 2.9 times faster in the full simulation and 1.6 to 3.5 times faster in the diffusion step. Part of that is the five
device synchronisations per step of Gell's step and part is the kernel implementation: a Gell mesh with the sweeps of `gell/gb_equiv.cuh` (an independent implementation of the model's scheme, not Gell's
kernels) is itself 1.5 to 2.1 times faster than Gell as shipped. Against that same-numerics Gell configuration, `fp32` is 1.4x (median) to 1.55x (best) faster and `fp64` is about on par (0.8 to 1.0x).

## The numerical discrepancy, and its resolution

The requirement is the same for every implementation: the error of its field against the float64 evaluation of the *same algorithm* under a frozen oxygen sink (a ball of 6 voxels, rate 3 or 30 /min),
after 360 simulated minutes, below 2.55e-3 mmHg (the diffusion share of the 5.1e-3 mmHg oxygen validation budget of the whole model). Results (`baseline/frozen_accuracy.json`, mmHg):

| | rate 3 /min | rate 30 /min |
|---|---|---|
| hdsgpu fp32 vs the hdsgpu fp64 field | 1.27e-3 | 1.08e-3 |
| Gell float32 vs Gell float64 (arithmetic error), as shipped | 7.0e-4 | 6.0e-4 |
| Gell float32 vs Gell float64, HDS border semantics | 7.1e-4 | 6.1e-4 |
| **Gell float64 as shipped vs the hdsgpu fp64 field** (maximum / inside the central 60^3 voxels / at the ball centre) | **0.572 / 0.177 / 0.077** | **0.626 / 0.187 / 0.034** |
| **Gell float64 with the HDS border semantics vs the hdsgpu fp64 field** (maximum anywhere) | **8.0e-8** | **8.3e-8** |

* Gell's float32 arithmetic meets the requirement, like the hdsgpu `fp32` tier. **But the field Gell computes is not the field of the model**: it differs from the hdsgpu `fp64` field by 0.034 to 0.077 mmHg at
  the centre of the spheroid and by up to 0.63 mmHg at the border (6.7 to 15 times the 5.1e-3 mmHg budget of the whole model at the centre), although both solve the same equations.
* **Cause (demonstrated):** two details of the border handling, both in the line solves. (1) In Gell's sweeps the last voxel of a line is replaced by the boundary value *inside* the back-substitution
  and only the outermost layer is re-imposed after a sweep, so the second border layer keeps a solved value until the next step; the model (SPECIFICATION.md section 2) treats both border layers as part
  of the line system, solves them like any voxel, and overwrites them after every sweep. (2) The model sets lines lying in the border to the boundary value. `gell/gb_equiv.cuh` is an independent
  implementation of the sweeps from the specification, with exactly this behaviour, for Gell's mesh structure. With it, Gell's float64 field agrees with the hdsgpu `fp64` field to **8e-8 mmHg at every
  voxel** (the residue is probably Gell's float-rounded constants, not isolated), i.e. the discrepancy is fully explained and removed by these two changes taken together (they were not separated);
  Gell's float32 arithmetic error is unchanged (7e-4). The rows labelled "HDS-model sweeps" use Gell's mesh, its factorisation tables and its uptake kernel with the sweeps of `gb_equiv.cuh` (not Gell's
  sweep kernels): they are the comparison of speed at the same numerics, with the caveat that the sweep kernels are ours.
* The maximum difference of the shipped scheme lies in the boundary layer (voxel (49, 49, 1)); this agrees with cause (1).

## Reproduce

```
run-hds.bat benchmarks               REM everything: fetch + patch + build Gell, diffusion timing and accuracy, full simulation, report (about 8 minutes; needs network for the Gell archive)
run-hds.bat benchmarks prepare       REM stages: prepare | diffusion | full | report
```

Docker only (see `../README.md`). Outputs go to `benchmarks/results/` (git-ignored); `benchmarks/baseline/` is the measured baseline above. `gell/run_gell_benchmark.sh` is the orchestration,
`gell/gell_diffbench.cu` the diffusion harness (compiled against Gell's headers on your machine), `gell/frozen_accuracy.py` the numerical comparison, `gell/bench_ours.py` the hdsgpu timings (the same
functions as `../benchmark.py`), `gell/make_report.py` the summary. Expect different absolute times on another GPU; the ratios and the accuracy figures are the result.

## Limits

* The initial cell geometry differs (Gell's random ball against the half-spheroid lattice) and so do the details of each program's mechanics; the full-simulation comparison is of speed on a common
  workload, not of identical trajectories. Gell's iteration time includes its own birth and death kernels, as hdsgpu's phenotype update does.
* One GPU, clocks unlocked, three Gell runs and two hdsgpu runs; no confidence intervals beyond the spread of the windows (`baseline/*.json`).
* The Gell numbers were measured with the first iteration of each run dropped and 1,157 cells throughout; Gell's behaviour at the million-cell scale it was designed for is not covered.
