# SPDX-License-Identifier: MIT
"""Division and removal of cells (SPECIFICATION.md, section 5)."""
from __future__ import annotations

import torch

from .cellstate import Cells, Ch, radius_of

_HALVED_ROWS = (Ch.VOLUME, Ch.FLUID, Ch.NUCLEAR) + (Ch.NUC_SOLID, Ch.CYT_SOLID) + (Ch.RUPTURE, Ch.TARGET_NUC_SOLID)


def divide(cells: Cells, parents: torch.Tensor, directions: torch.Tensor, next_id: int) -> Cells:
    """Divide the cells at the (ascending, unique) indices ``parents`` along the unit vectors ``directions``; daughters are appended with ids next_id, next_id + 1, ...

    The daughters' voxel indices are left as copies of their parents' and must be refreshed by the caller after the positions are final.
    """
    k = int(parents.numel())
    S = cells.S
    reach = S[Ch.RADIUS, parents].unsqueeze(1) * directions
    centre = cells.pos[parents]
    rows = torch.tensor(_HALVED_ROWS, device=S.device).unsqueeze(1)
    cols = parents.unsqueeze(0)
    S[rows, cols] = S[rows, cols] * 0.5
    S[Ch.RADIUS, parents] = radius_of(S[Ch.VOLUME, parents])
    daughters = cells.rows(parents)
    daughters.ids = torch.arange(next_id, next_id + k, dtype=torch.int64, device=cells.ids.device)
    daughters.pos = centre + reach
    daughters.vprev = torch.zeros_like(daughters.vprev)
    daughters.uptake_c = torch.ones_like(daughters.uptake_c)
    daughters.fresh = torch.ones_like(daughters.fresh)
    cells.pos[parents] = centre - 0.5 * reach
    return cells.joined(daughters)


def remove(cells: Cells, doomed: torch.Tensor) -> Cells:
    """Delete the cells at the indices ``doomed``; the others keep their order."""
    keep = torch.ones(cells.n, dtype=torch.bool, device=cells.ids.device)
    keep[doomed] = False
    return cells.rows(torch.nonzero(keep).squeeze(1))
