# Benchmark of the precision tiers

```
run-hds.bat bench                            # both tiers, 9 interleaved rounds, inside the container; writes benchmark-results.json
```
(or `python benchmark.py [--tiers fp32 fp64 --rounds 15 --minutes 6]` in the container). The comparison with the Gell program is in `benchmarks/README.md`.

## What is measured

For every tier, separately:

* **the diffusion step** on the 100^3 grid: the oxygen solver alone (three sweeps) and one uptake pass of the cells (the model performs two passes per diffusion step), each as 200 back-to-back
  launches on the field the model has after 30 simulated minutes;
* **the full simulation**: seconds per simulated minute of the whole model (diffusion, uptake, mechanics, phenotype, division) over windows of 6 simulated minutes (600 diffusion steps, 60 mechanics
  updates and one phenotype update per window), 1,157 cells, after a warm-up window.

The tiers are measured in **interleaved rounds** (each round measures every tier once, in a rotating order): the clock of a GPU drifts by tens of percent over seconds, and a tier measured
alone in a slow period looks slow. The median and the minimum over the rounds are reported. The full-simulation windows additionally contain host-side jitter (Python, kernel launches), so
the **minimum is the capability of the code and the median is the typical value on a busy machine**. All timings include the Python and launch overhead of this implementation.

## Result (RTX 4090, PyTorch 2.14.1, CUDA 12.6, Linux container, 9 rounds)

| tier | solver step, median (min) | uptake pass, median (min) | full simulation, s per simulated minute, median (min) |
|---|---|---|---|
| fp64 | 112.4 (110.4) us | 13.6 (7.5) us | 0.01887 (0.01672) |
| fp32 | 50.7 (46.7) us | 12.0 (8.8) us | 0.01933 (0.01101) |

(Raw output: `benchmark-results.json`. A second run of the same measurement on the same machine gave solver steps of 49.2 / 112.9 us for fp32 / fp64 and best
full-simulation times of 0.0109 / 0.0170 s per simulated minute.)

## Reading the numbers

* `fp32` is the fastest tier on this GPU: its sweeps are plain single-precision arithmetic.
* At this grid size the solver steps are about half (fp32: 100 steps = 5 ms of 11 ms) of the best full-simulation time per simulated minute; the rest is uptake,
  mechanics, phenotype and launch overhead.
