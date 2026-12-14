# SPDX-License-Identifier: MIT
"""Reproducible validation of the fp32 tier against the float64 tier.

    python validate.py [--minutes 120] [--seeds 1 2] [--out validation-results.json]

For every seed the model is run with the fp64 tier and with fp32; the script reports, at the end of the run,

* the largest absolute difference of the oxygen field to the fp64 run, which must not exceed the oxygen validation budget of the whole model, 5.1e-3 mmHg, and
* whether every discrete outcome (cell count, stage counts, divisions, removals) is identical to the fp64 run.

The exit status is 0 only if every check passes. ``--minutes 360 --seeds 1 2`` reproduces the figures recorded in VALIDATION.md.
"""
from __future__ import annotations

import argparse
import json
import sys
import time

import torch

from hdsgpu import Spheroid

BUDGET = 5.1e-3
KEYS = tuple("cells live apoptotic necrotic quiescent cycling divisions removals".split())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=120.0)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1])
    ap.add_argument("--out", default="validation-results.json")
    args = ap.parse_args()
    results, ok = [], True
    print(f"{'seed':>4} {'tier':<5} {'max |oxygen - fp64| (mmHg)':>28} {'decisions identical to fp64':>29} {'budget 5.1e-3':>14}")
    for seed in args.seeds:
        runs = {}
        for tier in ("fp64", "fp32"):
            m = Spheroid(tier, seed=seed)
            t0 = time.perf_counter()
            m.advance(args.minutes)
            torch.cuda.synchronize()
            runs[tier] = {"field": m.field.double().clone(), "obs": m.observables(), "seconds": time.perf_counter() - t0}
        ref = runs["fp64"]
        for tier in ("fp32",):
            err = float((runs[tier]["field"] - ref["field"]).abs().max())
            same = all(runs[tier]["obs"][k] == ref["obs"][k] for k in KEYS)
            passed = err <= BUDGET and same
            ok = ok and passed
            results.append({"seed": seed, "tier": tier, "minutes": args.minutes, "max_oxygen_error": err, "decisions_identical": same, "pass": passed,
                            "counts": {k: runs[tier]["obs"][k] for k in KEYS}})
            print(f"{seed:>4} {tier:<5} {err:>28.3e} {str(same):>29} {'PASS' if passed else 'FAIL':>14}")
    with open(args.out, "w") as fh:
        json.dump({"minutes": args.minutes, "budget": BUDGET, "results": results, "all_pass": ok}, fh, indent=1)
    print("VALIDATION:", "PASS" if ok else "FAIL", f"(written to {args.out})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
