# SPDX-License-Identifier: MIT
"""Initial cell positions (SPECIFICATION.md, section 3a): a staggered lattice cut by a sphere, then by a plane."""
from __future__ import annotations

import numpy as np

from . import config as cfg


def _running_sums(first: float, step: float, bound: float) -> np.ndarray:
    """first, first + step, ... where every value is the previous one plus step in double precision, kept while < bound."""
    count = int((bound - first) / step) + 3
    sums = np.cumsum(np.concatenate(([first], np.full(count, step))))
    return sums[sums < bound]


def lattice_points(packing_radius: float = cfg.CELL_RADIUS0, cut_radius: float = cfg.CUT_RADIUS) -> np.ndarray:
    """All lattice points inside the cutting sphere, layer by layer, rows within layers, points within rows."""
    sx = packing_radius * np.sqrt(3.0)
    sy = packing_radius * 2.0
    layers = _running_sums(-cut_radius, sx, cut_radius)
    rows = _running_sums(-cut_radius, sx, cut_radius)
    cols = _running_sums(-cut_radius, sy, cut_radius)
    k = np.arange(layers.size)[:, None, None]
    i = np.arange(rows.size)[None, :, None]
    row_counter = k * rows.size + i
    x = rows[None, :, None] + (k % 2) * 0.5 * packing_radius
    y = cols[None, None, :] + (row_counter % 2) * packing_radius
    z = layers[:, None, None]
    x, y, z = np.broadcast_arrays(x, y, z)
    inside = np.sqrt(x * x + y * y + z * z) < cut_radius
    return np.stack([x[inside], y[inside], z[inside]], axis=1)


def half_spheroid(packing_radius: float = cfg.CELL_RADIUS0, cut_radius: float = cfg.CUT_RADIUS) -> np.ndarray:
    """The lattice points with x <= 0, in lattice order."""
    pts = lattice_points(packing_radius, cut_radius)
    return pts[pts[:, 0] <= 0.0]
