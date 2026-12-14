# SPDX-License-Identifier: MIT
"""Run the HDS simulation. Usage: python run_reference.py [--precision fp64|fp32] [--seed N] [--minutes T] [--every M] [--radius R]
Prints summary statistics every M simulated minutes."""
import argparse
import time

import torch

from hdsgpu import Spheroid

ap = argparse.ArgumentParser()
ap.add_argument("--precision", default="fp64", choices=["fp64", "fp32"])
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--minutes", type=float, default=60.0)
ap.add_argument("--every", type=float, default=15.0)
ap.add_argument("--radius", type=float, default=150.0, help="initial half-spheroid radius in um (150: 1,157 cells)")
args = ap.parse_args()

model = Spheroid(args.precision, args.seed, cut_radius=args.radius)
times = [args.every * k for k in range(1, int(args.minutes / args.every) + 1)]


def show(t, m):
    o = m.observables()
    print(f"t={t:7.1f} min  cells={o['cells']:6d} live={o['live']:6d} apoptotic={o['apoptotic']:4d} necrotic={o['necrotic']:4d}  mean volume={o['volume_mean']:8.1f}  "
          f"radius of gyration={o['radius_of_gyration']:7.2f}  oxygen min={o['oxygen_min']:6.2f} mean={o['oxygen_mean']:6.2f}  mean pressure={o['pressure_mean']:.4f}")


t0 = time.perf_counter()
model.advance(args.minutes, times, show)
torch.cuda.synchronize()
print(f"{args.minutes:g} simulated minutes in {time.perf_counter() - t0:.2f} s")
