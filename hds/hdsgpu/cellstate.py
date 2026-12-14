# SPDX-License-Identifier: MIT
"""Cell table: all per-cell float64 quantities live in one channel matrix so that gathering, appending and compacting cells is a single index operation."""
from __future__ import annotations

from dataclasses import dataclass

import torch

from . import config as cfg


class Ch:
    """Row indices of the channel matrix ``S`` (shape (CHANNELS, cells))."""

    VOLUME, FLUID, NUCLEAR, NUC_SOLID, CYT_SOLID, CALCIFIED, RADIUS = range(7)
    TARGET_NUC_SOLID, TARGET_FLUID_FRAC, TARGET_C2N = 7, 8, 9
    RATE_CYT, RATE_NUC, RATE_FLUID, RATE_CALC = 10, 11, 12, 13
    RUPTURE, UPTAKE, CLOCK = 14, 15, 16
    COUNT = 17


# stage identifiers (SPECIFICATION.md, section 4.3)
QUIESCENT, CYCLE_FIRST, CYCLE_SECOND, APOPTOTIC, NECRO_SWELLING, NECRO_LYSED = range(6)


def radius_of(volume: torch.Tensor) -> torch.Tensor:
    return torch.pow(volume / cfg.FOUR_THIRDS_PI, 1.0 / 3.0)


@dataclass
class Cells:
    ids: torch.Tensor        # int64 (n,)
    pos: torch.Tensor        # float64 (n, 3)
    vprev: torch.Tensor      # float64 (n, 3)   velocity of the previous mechanics update
    S: torch.Tensor          # float64 (Ch.COUNT, n)
    stage: torch.Tensor      # int64 (n,)
    voxel: torch.Tensor      # int64 (n,)       oxygen voxel of the cell
    uptake_c: torch.Tensor   # float64 (n,)     uptake constant (section 2)
    fresh: torch.Tensor      # bool (n,)        constant not yet computed (initial and daughter cells)
    pressure: torch.Tensor   # float64 (n,)     simple pressure of the latest mechanics update

    @property
    def n(self) -> int:
        return int(self.ids.numel())

    def rows(self, idx: torch.Tensor) -> "Cells":
        """The cells at ``idx`` (any order, repeats allowed) as a new table."""
        return Cells(self.ids[idx], self.pos[idx], self.vprev[idx], self.S[:, idx], self.stage[idx], self.voxel[idx], self.uptake_c[idx], self.fresh[idx],
                     self.pressure[idx])

    def joined(self, other: "Cells") -> "Cells":
        return Cells(torch.cat([self.ids, other.ids]), torch.cat([self.pos, other.pos]), torch.cat([self.vprev, other.vprev]), torch.cat([self.S, other.S], dim=1),
                     torch.cat([self.stage, other.stage]), torch.cat([self.voxel, other.voxel]), torch.cat([self.uptake_c, other.uptake_c]),
                     torch.cat([self.fresh, other.fresh]), torch.cat([self.pressure, other.pressure]))


def reference_channels(n: int, device) -> torch.Tensor:
    """Channel matrix of ``n`` identical reference cells (SPECIFICATION.md, section 4)."""
    total, nuclear = cfg.REFERENCE_VOLUME, cfg.REFERENCE_NUCLEAR_VOLUME
    fluid = cfg.FLUID_FRACTION * total
    nuc_solid = nuclear - cfg.FLUID_FRACTION * nuclear
    cyt = total - nuclear
    cyt_solid = cyt - cfg.FLUID_FRACTION * cyt
    column = torch.zeros(Ch.COUNT, dtype=torch.float64)
    values = {Ch.VOLUME: total, Ch.FLUID: fluid, Ch.NUCLEAR: nuclear, Ch.NUC_SOLID: nuc_solid, Ch.CYT_SOLID: cyt_solid, Ch.CALCIFIED: 0.0,
              Ch.RADIUS: float(radius_of(torch.tensor(total, dtype=torch.float64))), Ch.TARGET_NUC_SOLID: nuc_solid, Ch.TARGET_FLUID_FRAC: cfg.FLUID_FRACTION, Ch.TARGET_C2N: cyt / (1e-16 + nuclear),
              Ch.RATE_CYT: 0.27 / 60.0, Ch.RATE_NUC: 0.33 / 60.0, Ch.RATE_FLUID: 3.0 / 60.0, Ch.RATE_CALC: 0.0, Ch.RUPTURE: 2.0 * total,
              Ch.UPTAKE: cfg.UPTAKE_RATE, Ch.CLOCK: 0.0}
    for row, v in values.items():
        column[row] = v
    return column[:, None].repeat(1, n).to(device)
