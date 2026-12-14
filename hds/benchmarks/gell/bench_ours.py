# SPDX-License-Identifier: MIT
"""Timing of the hdsgpu tiers on the workload of the Gell comparison, with the same measurement functions as the benchmark.py of this distribution (interleaved rounds).
    python bench_ours.py <tag> [rounds]      writes $GB_OUT/ours_bench_<tag>.json"""
import json
import os
import sys

import benchmark as bm

tag = sys.argv[1] if len(sys.argv) > 1 else "run"
rounds = int(sys.argv[2]) if len(sys.argv) > 2 else 15
env = bm.environment()
print(f"GPU {env['gpu']}  torch {env['torch']}  CUDA {env['cuda']}  ({rounds} interleaved rounds)")
res = bm.compare_tiers(("fp32", "fp64"), rounds=rounds)
for tier, r in res.items():
    d, f = r["diffusion"], r["full"]
    print(f"hdsgpu {tier:<5} solver step {d['solver_step_us']:7.1f} us (min {d['solver_step_us_min']:6.1f})   uptake pass {d['uptake_pass_us']:6.1f} us   "
          f"full simulation {f['s_per_sim_min']:.5f} s per simulated minute (best {f['s_per_sim_min_min']:.5f}), cells {f['cells']}")
with open(os.path.join(os.environ.get("GB_OUT", "results"), f"ours_bench_{tag}.json"), "w") as fh:
    json.dump({"environment": env, "rounds": rounds, "tiers": res}, fh, indent=1)
