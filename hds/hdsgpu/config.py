# SPDX-License-Identifier: MIT
"""Constants of the HDS model (SPECIFICATION.md, sections 1-4)."""
from __future__ import annotations

import math

# domain and clocks (section 1)
GRID = 100
ORIGIN = -1000.0
VOXEL_EDGE = 20.0
VOXEL_VOLUME = VOXEL_EDGE * VOXEL_EDGE * VOXEL_EDGE
DT_FIELD = 0.01
DT_MECH = 0.1
DT_PHENO = 6.0

# oxygen field (section 2)
DIFFUSIVITY = 1.0e5
DECAY_RATE = 0.1
BOUNDARY_WIDTH = 40.0
BOUNDARY_VALUE = 38.0

# mechanics (section 3)
REPULSION = 10.0
ADHESION = 0.4
ADHESION_AFFINITY = 1.0
ADHESION_RANGE = 1.25
PRESSURE_NORM = 12.0 * (1.0 - math.sqrt(math.pi / (2.0 * math.sqrt(3.0)))) ** 2     # = 0.0272888...: twelve touching neighbours at hexagonal packing density (section 3)
MIN_DISTANCE = 1.0e-5
NEGLIGIBLE_FORCE = 1.0e-16

# initial condition (section 3a)
CELL_RADIUS0 = 10.0
CUT_RADIUS = 150.0
LATTICE_OFFSET = (0.37, 0.53, 0.29)

# phenotype (section 4)
FOUR_THIRDS_PI = 4.0 * math.pi / 3.0
REFERENCE_VOLUME = 2494.0
REFERENCE_NUCLEAR_VOLUME = 540.0
FLUID_FRACTION = 0.75
UPTAKE_RATE = 10.0
DEATH_UPTAKE_FACTOR = 0.10

O2_NO_PROLIFERATION = 5.0
O2_FULL_PROLIFERATION = 160.0
O2_NECROSIS = 5.0
ENTRY_RATE_Q = 1.0 / (8.5 * 60.0)
RATE_APOPTOSIS = 1.0 / (7.0 * 24.0 * 60.0)

TWO_PI = 2.0 * math.pi
