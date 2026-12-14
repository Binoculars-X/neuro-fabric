# SPDX-License-Identifier: MIT
"""Timing of the precision tiers on the GPU in this machine.

    python benchmark.py [--tiers fp64 fp32] [--rounds 9] [--minutes 6] [--out benchmark-results.json]

Two things are measured separately, for every tier:

* the diffusion step: the oxygen solver alone (three sweeps over the 100^3 grid, on the field the model reaches after 30 simulated minutes) and one uptake pass of the cells
  (the model performs two passes per step), each as 200 back-to-back launches;
* the full simulation: seconds per simulated minute of the whole model (diffusion, uptake, mechanics, phenotype, division) over windows of ``--minutes`` simulated minutes after a warm-up
  window; a window contains 100 diffusion steps per minute, 10 mechanics updates per minute and one phenotype update per 6 minutes.

The tiers are measured in *interleaved rounds* (every round measures every tier once, in a rotating order), because the clock of a GPU drifts by tens of percent between seconds-long
measurements; the median and the minimum over the rounds are reported. All timings include the Python and kernel-launch overhead of this implementation; the GPU is synchronised
before and after every timed region.
"""
from __future__ import annotations

import argparse
import json
import platform
import statistics
import time

import torch

from hdsgpu import Spheroid


def _timed(fn, reps: int) -> float:
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / reps


class _Diffusion:
    """The solver and the uptake pass of one tier on the field of the model after ``warm_minutes``."""

    def __init__(self, tier: str, warm_minutes: float) -> None:
        self.m = Spheroid(tier, seed=1)
        self.m.advance(warm_minutes)
        self.m._apply_sink()                                    # prepares the uptake pass for the current cells
        self.base = self.m.field.clone().contiguous()
        self.field, self.other = self.base.clone(), self.base.clone()   # working copies, reset before every timing so that the field does not drift
        for _ in range(3):
            self.m.solver.step(self.field)
            self.m.sink.apply(self.other.view(-1))

    def measure(self, reps: int) -> tuple[float, float]:
        self.field.copy_(self.base)
        solver = _timed(lambda: self.m.solver.step(self.field), reps)
        self.other.copy_(self.base)
        sink = _timed(lambda: self.m.sink.apply(self.other.view(-1)), reps)
        return solver, sink


def compare_tiers(tiers, rounds: int = 9, minutes: float = 6.0, reps: int = 200, warm_minutes: float = 30.0, seed: int = 3) -> dict:
    """Interleaved measurement of the diffusion step and of the full simulation for every tier; returns {tier: {"diffusion": ..., "full": ...}}."""
    tiers = list(tiers)
    diff = {t: _Diffusion(t, warm_minutes) for t in tiers}
    solver_t, sink_t = {t: [] for t in tiers}, {t: [] for t in tiers}
    for r in range(rounds + 1):                                 # round 0 is a warm-up
        for t in tiers[r % len(tiers):] + tiers[:r % len(tiers)]:
            s, u = diff[t].measure(reps)
            if r:
                solver_t[t].append(s)
                sink_t[t].append(u)
    models = {t: Spheroid(t, seed=seed) for t in tiers}
    windows = {t: [] for t in tiers}
    for r in range(rounds + 1):
        for t in tiers[r % len(tiers):] + tiers[:r % len(tiers)]:
            m = models[t]
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            m.advance(m.t + minutes)
            torch.cuda.synchronize()
            if r:
                windows[t].append((time.perf_counter() - t0) / minutes)
    out = {}
    for t in tiers:
        med = statistics.median(windows[t])
        out[t] = {"diffusion": {"solver_step_us": statistics.median(solver_t[t]) * 1e6, "solver_step_us_min": min(solver_t[t]) * 1e6,
                                "uptake_pass_us": statistics.median(sink_t[t]) * 1e6, "uptake_pass_us_min": min(sink_t[t]) * 1e6, "cells": int(diff[t].m.cells.n)},
                  "full": {"s_per_sim_min": med, "s_per_sim_min_min": min(windows[t]), "steps_per_s": 100.0 / med, "windows": windows[t], "cells": int(models[t].cells.n)}}
    return out


def environment() -> dict:
    return {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "cuda": torch.version.cuda, "python": platform.python_version(), "platform": platform.platform(),
            "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiers", nargs="+", default=["fp64", "fp32"], choices=["fp64", "fp32"])
    ap.add_argument("--rounds", type=int, default=9)
    ap.add_argument("--minutes", type=float, default=6.0, help="simulated minutes per timed window")
    ap.add_argument("--out", default="benchmark-results.json")
    args = ap.parse_args()
    out = {"environment": environment()}
    print(f"GPU: {out['environment']['gpu']}   torch {out['environment']['torch']}   CUDA {out['environment']['cuda']}")
    out["tiers"] = compare_tiers(args.tiers, rounds=args.rounds, minutes=args.minutes)
    print(f"{'tier':<6}{'solver step (median / min)':>30}{'uptake pass (median / min)':>30}{'s per simulated minute (median / min)':>40}")
    for t, r in out["tiers"].items():
        d, f = r["diffusion"], r["full"]
        print(f"{t:<6}{d['solver_step_us']:>16.1f} /{d['solver_step_us_min']:>8.1f} us{d['uptake_pass_us']:>16.1f} /{d['uptake_pass_us_min']:>8.1f} us"
              f"{f['s_per_sim_min']:>24.5f} /{f['s_per_sim_min_min']:>9.5f}")
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"results written to {args.out}")


if __name__ == "__main__":
    main()
