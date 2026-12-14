# SPDX-License-Identifier: MIT
"""Numerical requirement of the diffusion step, the same for every implementation: the error of its field against the float64 evaluation of THE SAME algorithm, under a frozen oxygen
sink (a ball of 6 voxels radius, uptake rate S), after 360 simulated minutes (36,000 steps); limit 2.55e-3 mmHg (the diffusion share of the 5.1e-3 mmHg oxygen validation budget of the
whole model).

    python frozen_accuracy.py sinks            write the sink cubes read by the Gell harness
    python frozen_accuracy.py compare [min]    run the hdsgpu tiers and compare with the dumps of the Gell harness

For Gell, two things are reported separately: its float32 field against its own float64 field (arithmetic error), and its float64 field against the hdsgpu fp64 field (a difference of the
discrete scheme, not of the arithmetic), for the step as Gell ships it and for the step with the border semantics of the HDS model.
"""
import json
import os
import sys
import time

import numpy as np
import torch

from hdsgpu import config as cfg, oxygen
from hdsgpu.cuda.bindings import OxygenSolver

DEV = torch.device("cuda")
N, DT, VALUE = cfg.GRID, cfg.DT_FIELD, cfg.BOUNDARY_VALUE
SCENARIOS = {"A": 3.0, "B": 30.0}
LIMIT = 0.5 * 5.1e-3
WORK, OUT = os.environ.get("GB_WORK", "work"), os.environ.get("GB_OUT", "results")
VARIANTS = (("shipped", "gell"), ("equivalent", "gelleq"))


def ball(rate):
    c = torch.arange(N, device=DEV).double()
    r2 = (c[:, None, None] - 50) ** 2 + (c[None, :, None] - 50) ** 2 + (c[None, None, :] - 50) ** 2
    return torch.where(r2 < 36.0, rate, 0.0).double()


def load(path, dtype):
    return torch.tensor(np.fromfile(path, dtype=dtype).reshape(N, N, N), device=DEV).double()


def main():
    if sys.argv[1] == "sinks":
        for name, rate in SCENARIOS.items():
            ball(rate).float().cpu().numpy().tofile(os.path.join(WORK, f"sink_{name}.bin"))
        print("sink cubes written")
        return
    minutes = float(sys.argv[2]) if len(sys.argv) > 2 else 360.0
    steps = int(round(minutes / DT))
    f, border = oxygen.line_factors(), oxygen.border_layers()
    out = {"minutes": minutes, "limit_mmHg": LIMIT, "scenarios": {}}
    for name, rate in SCENARIOS.items():
        S = ball(rate)
        fac64, fac32 = 1.0 / (1.0 + DT * S), (1.0 / (1.0 + DT * S)).float()
        runners = {"fp64": (torch.full((N,) * 3, VALUE, dtype=torch.float64, device=DEV), fac64, OxygenSolver(f, DEV, "fp64", border)),
                   "fp32": (torch.full((N,) * 3, VALUE, dtype=torch.float32, device=DEV), fac32, OxygenSolver(f, DEV, "fp32", border))}
        t0 = time.time()
        for _ in range(steps):
            for u, fac, solver in runners.values():
                u.mul_(fac)
                solver.step(u)
        torch.cuda.synchronize()
        ref = runners["fp64"][0]
        row = {"hdsgpu_vs_own_fp64": {t: float((runners[t][0].double() - ref).abs().max()) for t in ("fp32",)}, "gell": {}}
        for label, prefix in VARIANTS:
            g32, g64 = os.path.join(WORK, f"{prefix}32_{name}.bin"), os.path.join(WORK, f"{prefix}64_{name}.bin")
            if os.path.exists(g32) and os.path.exists(g64):
                a, b = load(g32, np.float32), load(g64, np.float64)
                d = (b - ref).abs()
                idx = int(d.argmax())
                row["gell"][label] = {"float32_vs_own_float64": float((a - b).abs().max()), "float64_vs_hdsgpu_fp64": float(d.max()),
                                      "float64_vs_hdsgpu_fp64_at_ball_centre": float(d[50, 50, 50]), "float64_vs_hdsgpu_fp64_inside_20_80": float(d[20:80, 20:80, 20:80].max()),
                                      "argmax_voxel": [idx // (N * N), (idx // N) % N, idx % N], "float32_vs_hdsgpu_fp64": float((a - ref).abs().max())}
        out["scenarios"][name] = row
        print(f"scenario {name} (S = {rate:g}/min, {minutes:g} min, {time.time() - t0:.0f} s)")
        for t, e in row["hdsgpu_vs_own_fp64"].items():
            print(f"   hdsgpu {t:<5} max |field - fp64 field| {e:.3e}  {'PASS' if e <= LIMIT else 'above limit'}")
        for label, g in row["gell"].items():
            e = g["float32_vs_own_float64"]
            print(f"   Gell ({label:<10}) float32 vs its own float64: {e:.3e}  {'PASS' if e <= LIMIT else 'above limit'};  float64 vs hdsgpu fp64: max {g['float64_vs_hdsgpu_fp64']:.3e} "
                  f"at {g['argmax_voxel']}, inside [20,80)^3 {g['float64_vs_hdsgpu_fp64_inside_20_80']:.3e}, ball centre {g['float64_vs_hdsgpu_fp64_at_ball_centre']:.3e}")
    with open(os.path.join(OUT, "frozen_accuracy.json"), "w") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
