# SPDX-License-Identifier: MIT
"""Collects a Gell comparison run (results/) into results/gell_baseline.json and results/gell_baseline.md.   python make_report.py"""
import json
import os
import re
import statistics

OUT = os.environ.get("GB_OUT", "results")


def gell_iterations(variant):
    runs = []
    for i in (1, 2, 3):
        path = os.path.join(OUT, f"gell_full_{variant}_{i}.txt")
        if not os.path.exists(path):
            continue
        text = open(path, errors="replace").read()
        t = [float(x) for x in re.findall(r"Simulation Iter \d+ Finished, takes ([0-9.eE+-]+)s", text)]
        cells = [int(x) for x in re.findall(r"Cell Num: (\d+)", text)]
        runs.append({"iteration_seconds": t, "cells_end": cells[-1] if cells else None})
    return runs


def main():
    diff_log = open(os.path.join(OUT, "diffusion.log"), errors="replace").read()
    timing = {(m.group(1), m.group(2)): {"synced_us": float(m.group(3)), "launch_optimised_us": float(m.group(4))}
              for m in re.finditer(r"TIMING variant=(\w+) precision=(\w+) synced_us=([0-9.]+) launch_optimised_us=([0-9.]+)", diff_log)}
    acc = json.load(open(os.path.join(OUT, "frozen_accuracy.json")))
    ours = [json.load(open(os.path.join(OUT, f"ours_bench_{t}.json"))) for t in ("A", "B") if os.path.exists(os.path.join(OUT, f"ours_bench_{t}.json"))]
    gell = {}
    for variant in ("shipped", "equivalent"):
        runs = gell_iterations(variant if variant == "shipped" else "equivalent")
        pooled = [t / 6.0 for r in runs for t in r["iteration_seconds"][1:]]      # the first iteration of a run is a warm-up; one iteration = 6 simulated minutes
        gell[variant] = {"diffusion_float32": timing.get((variant, "float32")), "runs": runs, "full_s_per_sim_min_median": statistics.median(pooled) if pooled else None,
                         "full_s_per_sim_min_best": min(pooled) if pooled else None, "iterations": len(pooled)}
    rows = {}
    for tier in ("fp32", "fp64"):
        sol = min(o["tiers"][tier]["diffusion"]["solver_step_us"] for o in ours)          # per-run medians; the quieter of the two runs (host noise only ever adds time)
        sink = min(o["tiers"][tier]["diffusion"]["uptake_pass_us"] for o in ours)
        win = [w for o in ours for w in o["tiers"][tier]["full"]["windows"]]
        rows[tier] = {"solver_step_us": sol, "uptake_pass_us": sink, "step_with_one_uptake_pass_us": sol + sink, "full_s_per_sim_min_median": statistics.median(win),
                      "full_s_per_sim_min_best": min(win), "windows": len(win)}
    out = {"environment": ours[0]["environment"], "gell": gell, "hdsgpu": rows, "frozen_accuracy": acc}
    with open(os.path.join(OUT, "gell_baseline.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    s, e = gell["shipped"], gell["equivalent"]
    L = [f"GPU {out['environment']['gpu']}, PyTorch {out['environment']['torch']}, CUDA {out['environment']['cuda']}, {out['environment']['time_utc']}", "",
         "Diffusion step (100^3 voxels; one uptake application + three sweeps), microseconds per step"]
    for label, v in (("Gell as shipped", s), ("Gell, HDS border semantics", e)):
        d = v["diffusion_float32"]
        if d:
            L.append(f"  {label:<28} float32: {d['synced_us']:7.1f} (a synchronisation after every kernel)   {d['launch_optimised_us']:7.1f} (same kernels back to back)")
    ref = s["diffusion_float32"]["synced_us"]
    for tier, r in rows.items():
        L.append(f"  hdsgpu {tier:<21} solver {r['solver_step_us']:7.1f} + uptake pass {r['uptake_pass_us']:5.1f} = {r['step_with_one_uptake_pass_us']:7.1f}   ({ref / r['step_with_one_uptake_pass_us']:.2f}x faster than Gell as shipped)")
    L += ["", "Full simulation, seconds per simulated minute (best = fastest window)"]
    for label, v in (("Gell as shipped", s), ("Gell, HDS border semantics", e)):
        if v["iterations"]:
            L.append(f"  {label:<28} median {v['full_s_per_sim_min_median']:.5f}, best {v['full_s_per_sim_min_best']:.5f}  ({v['iterations']} iterations)")
    for tier, r in rows.items():
        L.append(f"  hdsgpu {tier:<21} median {r['full_s_per_sim_min_median']:.5f}, best {r['full_s_per_sim_min_best']:.5f}  ({r['windows']} windows)   "
                 f"{s['full_s_per_sim_min_median'] / r['full_s_per_sim_min_median']:.2f}x (median), {s['full_s_per_sim_min_best'] / r['full_s_per_sim_min_best']:.2f}x (best) faster than Gell as shipped")
    text = "\n".join(L)
    print(text)
    with open(os.path.join(OUT, "gell_baseline.md"), "w") as fh:
        fh.write(text + "\n")


if __name__ == "__main__":
    main()
