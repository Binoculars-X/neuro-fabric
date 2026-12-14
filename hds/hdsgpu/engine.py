# SPDX-License-Identifier: MIT
"""GPU-resident HDS simulation: the schedule and bookkeeping of SPECIFICATION.md, section 1, tying the field, the cells and their mechanics together."""
from __future__ import annotations

import math

import torch

from . import config as cfg
from . import initial, oxygen, phenotype, population
from .cellstate import APOPTOTIC, CYCLE_FIRST, CYCLE_SECOND, NECRO_LYSED, NECRO_SWELLING, QUIESCENT, Cells, Ch, reference_channels
from .cuda.bindings import ContactSolver, OxygenSolver, UptakeSink
from .rng import deviates

# random streams (section 4.5)
_STREAM_APOPTOSIS, _STREAM_NECROSIS, _STREAM_CYCLE, _STREAM_DIRECTION, _STREAM_AZIMUTH = 1, 2, 3, 4, 5


def voxel_of(pos: torch.Tensor) -> torch.Tensor:
    """Linear oxygen-voxel index (x fastest) of each position, clamped into the domain."""
    ijk = torch.floor((pos - cfg.ORIGIN) / cfg.VOXEL_EDGE).to(torch.int64).clamp_(0, cfg.GRID - 1)
    return (ijk[:, 2] * cfg.GRID + ijk[:, 1]) * cfg.GRID + ijk[:, 0]


class Spheroid:
    """The hanging-drop spheroid. ``precision`` is ``"fp64"`` or ``"fp32"`` (section 1); ``seed`` fixes every random decision."""

    def __init__(self, precision: str = "fp64", seed: int = 1, offset=cfg.LATTICE_OFFSET, cut_radius: float = cfg.CUT_RADIUS, device: str = "cuda") -> None:
        if precision not in ("fp64", "fp32"):
            raise ValueError("precision must be 'fp64' or 'fp32'")
        self.precision, self.seed, self.device = precision, seed, torch.device(device)
        real = torch.float64 if precision == "fp64" else torch.float32
        self.real = real
        n_vox = cfg.GRID
        self.field = torch.full((n_vox, n_vox, n_vox), cfg.BOUNDARY_VALUE, dtype=real, device=self.device)
        factors = oxygen.line_factors()
        border = oxygen.border_layers()
        self.solver = OxygenSolver(factors, self.device, precision, border)
        self.contacts = ContactSolver(precision)
        self.sink = UptakeSink(precision)

        pts = initial.half_spheroid(cut_radius=cut_radius)
        pos = torch.tensor(pts, dtype=torch.float64, device=self.device) + torch.tensor(offset, dtype=torch.float64, device=self.device)
        if precision != "fp64":
            pos = pos.float().double()
        n = pos.shape[0]
        dev = self.device
        self.cells = Cells(ids=torch.arange(n, dtype=torch.int64, device=dev), pos=pos, vprev=torch.zeros(n, 3, dtype=torch.float64, device=dev),
                           S=reference_channels(n, dev), stage=torch.zeros(n, dtype=torch.int64, device=dev), voxel=voxel_of(pos),
                           uptake_c=torch.ones(n, dtype=torch.float64, device=dev), fresh=torch.ones(n, dtype=torch.bool, device=dev),
                           pressure=torch.zeros(n, dtype=torch.float64, device=dev))
        self.next_id = n
        self.t = 0.0
        self.divisions = 0
        self.removals = 0
        self._updates = 0              # phenotype-update counter (section 4.5)
        self._started = False
        self._last_pheno = 0.0
        self._last_mech = 0.0
        self._sink_stale = True        # the sink must be re-prepared (cell voxels or constants changed)
        self._has_fresh = True         # some cells still have to compute their uptake constant

    # --- uptake ---------------------------------------------------------------------------------------------------------------------------------
    def _constants(self) -> torch.Tensor:
        S = self.cells.S
        return 1.0 + (cfg.DT_FIELD * S[Ch.VOLUME] / cfg.VOXEL_VOLUME) * S[Ch.UPTAKE]

    def _apply_sink(self) -> None:
        if self._sink_stale:
            self.sink.prepare(self.cells.voxel, self.cells.uptake_c)
            self._sink_stale = False
        self.sink.apply(self.field.view(-1))

    def _refresh_fresh_constants(self) -> None:
        if self._has_fresh:
            c = self.cells
            c.uptake_c = torch.where(c.fresh, self._constants(), c.uptake_c)
            c.fresh = torch.zeros_like(c.fresh)
            self._has_fresh = False
            self._sink_stale = True

    # --- phenotype update -----------------------------------------------------------------------------------------------------------------------
    def _phenotype_update(self, dt: float) -> None:
        self._updates += 1
        c = self.cells
        p = self.field.view(-1)[c.voxel].double()
        u = [deviates(self.seed, s, self._updates, c.ids) for s in (_STREAM_APOPTOSIS, _STREAM_NECROSIS, _STREAM_CYCLE)]
        divide, remove = phenotype.phenotype_update(c, p, dt, *u)
        parents = torch.nonzero(divide).squeeze(1)
        doomed = torch.nonzero(remove).squeeze(1)
        if parents.numel():
            ids = c.ids[parents]
            z = 2.0 * deviates(self.seed, _STREAM_DIRECTION, self._updates, ids) - 1.0
            azimuth = cfg.TWO_PI * deviates(self.seed, _STREAM_AZIMUTH, self._updates, ids)
            s = torch.sqrt(1.0 - z * z)
            direction = torch.stack([torch.cos(azimuth) * s, torch.sin(azimuth) * s, z], dim=1)
            old_n = c.n
            c = population.divide(c, parents, direction, self.next_id)
            if self.precision != "fp64":
                c.pos = c.pos.float().double()
            touched = torch.cat([parents, torch.arange(old_n, c.n, device=self.device)])
            c.voxel[touched] = voxel_of(c.pos[touched])
            self.next_id += int(parents.numel())
            self.divisions += int(parents.numel())
            self._has_fresh = True
        if doomed.numel():
            c = population.remove(c, doomed)
            self.removals += int(doomed.numel())
        self.cells = c
        # surviving pre-existing cells take their new constants now (they are used from the next uptake on); daughters keep c = 1 until the next step's second uptake
        c.uptake_c = torch.where(c.fresh, c.uptake_c, self._constants())
        self._sink_stale = True

    # --- mechanics update -----------------------------------------------------------------------------------------------------------------------
    def _mechanics_update(self) -> None:
        c = self.cells
        real = self.real
        new, vel, pressure, voxel = self.contacts.update(c.pos.to(real).contiguous(), c.S[Ch.RADIUS].to(real).contiguous(), c.vprev.to(real).contiguous())
        c.pos, c.vprev, c.pressure, c.voxel = new.double(), vel.double(), pressure.double(), voxel
        if float(c.pos.abs().max().item()) >= 1000.0:
            raise RuntimeError("a cell left the domain")
        self._sink_stale = True

    # --- driver ---------------------------------------------------------------------------------------------------------------------------------
    def step(self) -> None:
        """One field step with the updates that are due (section 1)."""
        t = self.t
        first = not self._started
        self._apply_sink()
        self.solver.step(self.field)
        self._refresh_fresh_constants()
        self._apply_sink()
        elapsed = t - self._last_pheno
        if first or elapsed > cfg.DT_PHENO - 0.5 * cfg.DT_FIELD:
            self._phenotype_update(cfg.DT_PHENO if first else elapsed)
            self._last_pheno = t
        if first or t - self._last_mech > cfg.DT_MECH - 0.5 * cfg.DT_FIELD:
            self._mechanics_update()
            self._last_mech = t
        self.t = t + cfg.DT_FIELD
        self._started = True

    def advance(self, t_end: float, report_at=(), on_report=None) -> None:
        """Advance to ``t_end`` simulated minutes; ``on_report(time, model)`` is called at time 0 (when starting) and at each time in ``report_at``."""
        pending = list(report_at)
        if on_report is not None and not self._started:
            on_report(0.0, self)
        while self.t < t_end - 0.5 * cfg.DT_FIELD:
            self.step()
            for tr in list(pending):
                if abs(self.t - tr) < 0.5 * cfg.DT_FIELD:
                    if on_report is not None:
                        on_report(tr, self)
                    pending.remove(tr)

    def observables(self) -> dict:
        """Summary statistics of the state (section 6)."""
        c = self.cells
        S = c.S
        live = c.stage <= CYCLE_SECOND
        centroid = c.pos.mean(0)
        rho = self.field.double().view(-1)
        o = {"t": self.t, "cells": c.n, "live": int(live.sum()), "apoptotic": int((c.stage == APOPTOTIC).sum()),
             "necrotic": int(((c.stage == NECRO_SWELLING) | (c.stage == NECRO_LYSED)).sum()), "quiescent": int((c.stage == QUIESCENT).sum()),
             "cycling": int(((c.stage == CYCLE_FIRST) | (c.stage == CYCLE_SECOND)).sum()), "volume_mean": float(S[Ch.VOLUME].mean()),
             "radius_mean": float(S[Ch.RADIUS].mean()), "radius_of_gyration": float(torch.sqrt(((c.pos - centroid) ** 2).sum(1).mean())),
             "pressure_mean": float(c.pressure.mean()), "oxygen_mean": float(rho.mean()), "oxygen_min": float(rho.min()), "divisions": self.divisions,
             "removals": self.removals}
        return o
