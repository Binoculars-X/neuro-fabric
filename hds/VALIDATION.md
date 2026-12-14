# Validation of the precision tiers

`hdsgpu` has two tiers (`fp64`, `fp32`). `fp64` is the reference; `fp32` is validated against it.
The commands below reproduce the tests and the whole-model table inside the Docker container (`run-hds.bat test`, `run-hds.bat validate 360`; see README.md).

```
run-hds.bat build                                              # kernels, inside the container
run-hds.bat test                                               # the self-contained tests
run-hds.bat validate 360                                       # the table below for seed 1 (about 1 minute); python validate.py --minutes 360 --seeds 1 2 in the container gives both seeds
```

## What is checked

1. **Self-contained tests (`tests/test_reference.py`).** Every reference is written from `SPECIFICATION.md` independently of the kernels: a dense linear solve for the oxygen sweeps,
   an all-pairs NumPy evaluation of the mechanics, a NumPy product for the uptake, closed-form checks of the volume and cell-cycle rules. For the tiers:
   * `fp64` solver against the dense solution to 1e-11 mmHg; `fp32` against `fp64` after 50 steps below 1e-3 mmHg;
   * every tier: a short run is exactly reproducible for a given seed.
2. **Whole-model agreement with `fp64` (`validate.py`).** For each seed the model runs 360 simulated minutes in each tier. The oxygen field of `fp32` must stay within **5.1e-3 mmHg** of the `fp64`
   field (the oxygen validation budget of the whole model: a constant-oxygen contour moves by less than one percent of a cell radius), and every discrete outcome (cell count,
   stage counts, divisions, removals) must be identical.

## Result (360 simulated minutes, 1,157 cells, RTX 4090, PyTorch 2.14.1 / CUDA 12.6)

| seed | tier | max abs oxygen difference to `fp64` (mmHg) | decisions identical to `fp64` | budget 5.1e-3 |
|---|---|---|---|---|
| 1 | fp32 | 1.324e-03 | yes | pass |
| 2 | fp32 | 1.269e-03 | yes | pass |

(Raw output: `validation-results.json` of `validate.py`.)

## Limits of this validation

* The reference is the `fp64` tier of the same program, not an independent simulator. Agreement with the original benchmark model is a property of the specification (SPECIFICATION.md), which
  was written to follow it; this repository does not contain a comparison with that simulator's output.
* The supported environment is the Docker image of this directory (Linux, CUDA 12.6, PyTorch 2.14.1); there is no native Windows build. The launchers `run-hds.bat` and `docker-entry.sh` run
  everything in the container.
* GPU timings are in `BENCHMARK.md`.
