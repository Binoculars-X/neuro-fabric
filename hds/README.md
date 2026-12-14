# hdsgpu: a GPU implementation of a hanging-drop tumour-spheroid model

`hdsgpu` simulates a half tumour spheroid growing in a hanging drop on one NVIDIA GPU, with PyTorch and CUDA: oxygen diffusion-decay with a fixed supply at the border
(a locally one-dimensional implicit scheme), oxygen uptake by the cells, overdamped cell mechanics (pairwise repulsion and adhesion, second-order Adams-Bashforth update),
volume, cell-cycle and cell-death behaviour, division and removal, with counter-based random numbers (a run is reproducible for a given seed).

Two precision tiers are provided:

| tier | field and mechanics | notes |
|---|---|---|
| `fp64` | float64 | reference arithmetic; the oxygen sweeps are direct tridiagonal eliminations |
| `fp32` | float32 | the same algorithms in single precision |

**`SPECIFICATION.md` is the definition of the model**: equations, parameter values, scheduling and numerical conventions. The code is written from that document.
`VALIDATION.md` records how `fp32` compares with `fp64`; `BENCHMARK.md` records timings and how to reproduce them; `benchmarks/` holds the measured comparison with the Gell program (a different GPU
implementation of the same benchmark) and everything needed to repeat it.

## Requirements

**Docker only.** Everything (building the kernels, tests, runs, benchmarks) happens inside a Docker container; nothing is installed on the host and no Python, CUDA toolkit, Visual Studio or Windows SDK is needed.
You need Docker (Docker Desktop on Windows, Docker Engine on Linux) with GPU support, i.e. an NVIDIA GPU and driver such that `docker run --gpus all ...` works, and network access for the first
image build (the public `pytorch/pytorch` CUDA 12.6 image and NVIDIA's compiler packages are downloaded once).

## Windows (and any host with Docker): `run-hds.bat`

```
run-hds.bat                         REM builds the image and the kernels once, then runs 60 simulated minutes with the fp32 tier
run-hds.bat fp64 120 5              REM tier (fp64 or fp32), simulated minutes, random seed
run-hds.bat test                    REM the self-contained tests
run-hds.bat validate [minutes]      REM fp32 against fp64 (default 120 minutes); writes validation-results.json
run-hds.bat bench                   REM timing of both tiers; writes benchmark-results.json
run-hds.bat benchmarks              REM the comparison with Gell (benchmarks\README.md)
run-hds.bat build                   REM (re)build the CUDA kernels into build\      run-hds.bat image: (re)build the Docker image      run-hds.bat shell: a shell in the container
```

The launcher builds the image `hds-gpu` from `Dockerfile` on first use and mounts this directory at `/hds`. The kernels are built for the GPU found by `nvidia-smi` (override with `set ARCH=sm_80`).

## Linux / macOS shells without the launcher

```
docker build -t hds-gpu .
docker run --rm --gpus all -v "$PWD:/hds" hds-gpu bash docker-entry.sh fp64 120 5          # the same modes as run-hds.bat: tier, test, validate, bench, build, shell, benchmarks
```

## Inside the container (or any Linux machine with PyTorch, `nvcc` and a GPU)

```
bash build.sh                       # builds build/lib*.so (ARCH from nvidia-smi, else sm_89; set ARCH for your GPU)
export PYTHONPATH=$PWD
python run_reference.py --precision fp32 --minutes 60 --every 15      # tiers: fp64, fp32
python -m pytest tests              # self-contained tests (GPU required)
python validate.py                  # fp32 against fp64 (120 simulated minutes); exit status 0 only if all checks pass
python benchmark.py                 # timings of the diffusion step and of the full simulation, per tier
```

## From Python

```python
from hdsgpu import Spheroid
model = Spheroid("fp32", seed=1)      # "fp64" or "fp32"
model.advance(60.0)                   # simulated minutes
print(model.observables())
```

`run_reference.py --radius R` scales the initial half spheroid (150 um gives 1,157 cells).

## Scientific background and references

The model is a re-implementation of the cell-based tumour-spheroid benchmark used with the PhysiCell simulator, and its diffusion scheme follows the BioFVM framework. Please cite the
original publications when you use this software for research on that benchmark:

* A. Ghaffarizadeh, R. Heiland, S. H. Friedman, S. M. Mumenthaler, P. Macklin. PhysiCell: an open source physics-based cell simulator for 3-D multicellular systems.
  PLoS Computational Biology 14(2): e1005991, 2018.
* A. Ghaffarizadeh, S. H. Friedman, P. Macklin. BioFVM: an efficient, parallelized diffusive transport solver for 3-D biological simulations. Bioinformatics 32(8): 1256-1258, 2016.

PhysiCell and BioFVM are projects of their authors; this software is independent of them and is not affiliated with or endorsed by them.

## Provenance

`hdsgpu` was written from the mathematical and behavioural description in `SPECIFICATION.md`, with its own data structures (one channel matrix per cell table), vectorised formulation and
CUDA kernels. It contains no source code of PhysiCell, BioFVM or any other third-party simulator.

## Licence

MIT, see `LICENSE`. PyTorch, NumPy and the CUDA toolkit are separate packages with their own licences and are not distributed here.
