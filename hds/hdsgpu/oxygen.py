# SPDX-License-Identifier: MIT
"""Oxygen field: LU factors of the line system (SPECIFICATION.md, section 2) and the Dirichlet border."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import config as cfg


@dataclass(frozen=True)
class LineFactors:
    """LU factors of the tridiagonal matrix T (order n; ends 1 + a + b, interior 1 + 2a + b, off-diagonals -a).

    T = L U with L unit lower bidiagonal, L[i, i-1] = -lower[i], and U upper bidiagonal, U[i, i] = pivot[i], U[i, i+1] = -a. A line r is solved by
        z[0] = r[0],  z[i] = r[i] + lower[i] z[i-1]            (forward)
        x[n-1] = z[n-1] / pivot[n-1],  x[i] = (z[i] + a x[i+1]) / pivot[i]   (backward)
    """

    n: int
    a: float
    b: float
    pivot: np.ndarray
    lower: np.ndarray


def line_factors(n: int = cfg.GRID, diffusivity: float = cfg.DIFFUSIVITY, decay: float = cfg.DECAY_RATE, dt: float = cfg.DT_FIELD,
                 h: float = cfg.VOXEL_EDGE) -> LineFactors:
    a = diffusivity * dt / (h * h)
    b = decay * dt / 3.0
    diag = np.full(n, 1.0 + 2.0 * a + b)
    diag[0] = diag[-1] = 1.0 + a + b
    pivot = np.empty(n)
    lower = np.zeros(n)
    pivot[0] = diag[0]
    for i in range(1, n):
        lower[i] = a / pivot[i - 1]
        pivot[i] = diag[i] - lower[i] * a
    return LineFactors(n, a, b, pivot, lower)


def border_layers(n: int = cfg.GRID, h: float = cfg.VOXEL_EDGE, origin: float = cfg.ORIGIN, width: float = cfg.BOUNDARY_WIDTH) -> int:
    """Number of voxel layers at each domain face whose centre is closer than ``width`` to that face (the Dirichlet border)."""
    centre = origin + (np.arange(n) + 0.5) * h
    near_low = (centre - origin) < width
    near_high = (origin + n * h - centre) < width
    near = near_low | near_high
    layers = int(near_low.sum())
    if int(near_high.sum()) != layers or not near[:layers].all() or not near[n - layers:].all() or int(near.sum()) != 2 * layers:
        raise ValueError("the Dirichlet border must be the same number of layers at both faces of an axis")
    return layers


def border_mask(n: int, layers: int) -> np.ndarray:
    """Boolean (n, n, n) cube, True for Dirichlet voxels (a voxel is Dirichlet if it lies in the border layers along any axis)."""
    edge = np.zeros(n, dtype=bool)
    edge[:layers] = edge[n - layers:] = True
    return edge[:, None, None] | edge[None, :, None] | edge[None, None, :]
