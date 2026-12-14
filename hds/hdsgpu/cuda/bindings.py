# SPDX-License-Identifier: MIT
"""Python wrappers of the three CUDA libraries: oxygen line solver, cell contacts and the uptake sink."""
from __future__ import annotations

import ctypes
import math

import torch

from .. import config as cfg
from ..oxygen import LineFactors
from . import runtime as rt


class OxygenSolver:
    """One field step (three sweeps, section 2) in place on a contiguous (n, n, n) cube of the given precision."""

    def __init__(self, factors: LineFactors, device, precision: str, border: int, fixed_value: float = cfg.BOUNDARY_VALUE,
                 lines_per_block: int | None = None) -> None:
        self.lib = rt.library("oxygen")
        self.n, self.border, self.precision, self.value = factors.n, border, precision, fixed_value
        self.a = factors.a
        if lines_per_block is None:
            lines_per_block = 32
            word = 8 if precision == "fp64" else 4
            while word * (self.n * lines_per_block + 2 * self.n) > 96 * 1024 and lines_per_block > 1:
                lines_per_block //= 2
        self.lines_per_block = lines_per_block
        real = torch.float64 if precision == "fp64" else torch.float32
        pivot = factors.pivot if precision == "fp64" else 1.0 / factors.pivot
        self.pivot = torch.tensor(pivot, dtype=torch.float64).to(device=device, dtype=real).contiguous()
        self.lower = torch.tensor(factors.lower, dtype=torch.float64).to(device=device, dtype=real).contiguous()

    def step(self, field: torch.Tensor, repeats: int = 1) -> None:
        if self.precision == "fp64":
            code = self.lib.oxygen_step_f64(rt.ptr(field), self.n, self.border, ctypes.c_double(self.value), ctypes.c_double(self.a), rt.ptr(self.pivot), rt.ptr(self.lower),
                                            self.lines_per_block, rt.stream(), repeats)
        else:
            code = self.lib.oxygen_step_f32(rt.ptr(field), self.n, self.border, ctypes.c_float(self.value), ctypes.c_float(self.a), rt.ptr(self.pivot), rt.ptr(self.lower),
                                            self.lines_per_block, rt.stream(), repeats)
        rt.check(code, "oxygen solver")


class ContactSolver:
    """One mechanics update (section 3) of all cells: forces, pressure, Adams-Bashforth position update and the oxygen voxel of the new position."""

    def __init__(self, precision: str, dt: float = cfg.DT_MECH, grid: int = cfg.GRID, origin: float = cfg.ORIGIN, h: float = cfg.VOXEL_EDGE) -> None:
        self.lib = rt.library("contacts")
        self.real = torch.float64 if precision == "fp64" else torch.float32
        self.suffix = {"fp64": "f64", "fp32": "f32"}[precision]
        self.keys = getattr(self.lib, f"contact_keys_{self.suffix}")
        self.pack = getattr(self.lib, f"contact_pack_{self.suffix}")
        self.step = getattr(self.lib, f"contact_step_{self.suffix}")
        self.k_now, self.k_prev = 1.5 * dt, -0.5 * dt
        self.grid, self.origin, self.h = grid, origin, h
        self.c_rep = cfg.REPULSION
        self.c_adh = cfg.ADHESION * cfg.ADHESION_AFFINITY
        # scalar launch arguments that never change
        self._scalars = tuple(ctypes.c_double(v) for v in (self.c_rep, self.c_adh, cfg.ADHESION_RANGE, self.k_now, self.k_prev, cfg.PRESSURE_NORM, origin, h))

    def update(self, pos: torch.Tensor, radius: torch.Tensor, vprev: torch.Tensor):
        """Inputs: positions (n, 3), radii (n,), previous velocities (n, 3), contiguous and of the solver's precision. Returns (new positions, velocities, pressures, voxel indices)."""
        n = pos.shape[0]
        dev = pos.device
        stream = rt.stream()
        # one synchronisation: the largest radius and the bounding box of the cells (the bin grid covers only the occupied region)
        probe = torch.cat([radius.max().double().reshape(1), pos.min(0).values.double(), pos.max(0).values.double()]).tolist()
        rmax, low, high = probe[0], probe[1:4], probe[4:7]
        edge = 2.5 * rmax * (1.0 + 1e-12)                              # every interacting pair (distance < 1.25 (r_i + r_j)) lies in adjacent bins
        base = [v - edge for v in low]
        bins = int(math.ceil(max(h - l for h, l in zip(high, low)) / edge)) + 3
        key = torch.empty(n, dtype=torch.int32, device=dev)
        rt.check(self.keys(rt.ptr(pos), rt.ptr(key), n, bins, ctypes.c_double(base[0]), ctypes.c_double(base[1]), ctypes.c_double(base[2]), ctypes.c_double(edge), stream),
                 "contact solver (keys)")
        order = torch.argsort(key, stable=True)
        bin_end = torch.cumsum(torch.bincount(key, minlength=bins ** 3), 0)          # inclusive prefix sum of the bin counts
        bodies = torch.empty(n, 4, dtype=self.real, device=dev)
        slot_key = torch.empty(n, dtype=torch.int32, device=dev)
        rt.check(self.pack(rt.ptr(pos), rt.ptr(radius), rt.ptr(order), rt.ptr(key), rt.ptr(bodies), rt.ptr(slot_key), n, stream), "contact solver (pack)")
        pos_out, vel = torch.empty_like(pos), torch.empty_like(pos)
        pressure = torch.empty(n, dtype=self.real, device=dev)
        voxel = torch.empty(n, dtype=torch.int32, device=dev)
        code = self.step(rt.ptr(bodies), rt.ptr(order), rt.ptr(slot_key), rt.ptr(bin_end), rt.ptr(vprev), rt.ptr(pos_out), rt.ptr(vel), rt.ptr(pressure), rt.ptr(voxel), n, bins,
                         *self._scalars, self.grid, stream)
        rt.check(code, "contact solver")
        return pos_out, vel, pressure, voxel.long()


class UptakeSink:
    """The oxygen sink of the cells: ``prepare`` after any change of voxel or constants, ``apply`` for every uptake pass."""

    def __init__(self, precision: str) -> None:
        self.lib = rt.library("sink")
        self.pass_fn = {"fp64": self.lib.sink_pass_f64, "fp32": self.lib.sink_pass_f32}[precision]
        self.voxel_sorted = None
        self.constant_sorted = None

    def prepare(self, voxel: torch.Tensor, constants: torch.Tensor) -> None:
        order = torch.argsort(voxel, stable=True)
        self.voxel_sorted = voxel[order].contiguous()
        self.constant_sorted = constants[order].contiguous()

    def apply(self, density_flat: torch.Tensor) -> None:
        n = int(self.voxel_sorted.numel())
        if n:
            rt.check(self.pass_fn(rt.ptr(density_flat), rt.ptr(self.voxel_sorted), rt.ptr(self.constant_sorted), n, rt.stream()), "uptake sink")
