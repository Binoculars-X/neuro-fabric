# SPDX-License-Identifier: MIT
"""Counter-based random deviates (SPECIFICATION.md, section 4.5): a pure function of (seed, stream, counter, identifier).

The mixing function is the SplitMix64 output function (G. L. Steele, D. Lea, C. H. Flood, "Fast splittable pseudorandom number generators", OOPSLA 2014; S. Vigna, 2015), an
algorithm placed in the public domain by its authors; this module is an independent tensor implementation of it."""
from __future__ import annotations

import torch


def _signed(v: int) -> int:
    return v - (1 << 64) if v >= (1 << 63) else v


_INCREMENT = _signed(0x9E3779B97F4A7C15)
_MULT_A = _signed(0xBF58476D1CE4E5B9)
_MULT_B = _signed(0x94D049BB133111EB)


def _shift_right(z: torch.Tensor, k: int) -> torch.Tensor:
    """Logical right shift of int64 values (the sign bit is not propagated)."""
    return (z >> k) & ((1 << (64 - k)) - 1)


def finalise(x: torch.Tensor) -> torch.Tensor:
    """The SplitMix64 output function on int64 tensors, 64-bit wrap-around arithmetic."""
    z = x + _INCREMENT
    z = (z ^ _shift_right(z, 30)) * _MULT_A
    z = (z ^ _shift_right(z, 27)) * _MULT_B
    return z ^ _shift_right(z, 31)


def deviates(seed: int, stream: int, counter: int, ids: torch.Tensor) -> torch.Tensor:
    """Uniform float64 deviates in [0, 1) with 53 random bits, one per identifier."""
    key = finalise(torch.full_like(ids, seed) ^ finalise(torch.full_like(ids, 1000003 * stream + counter)))
    bits = finalise(key ^ finalise(ids))
    return _shift_right(bits, 11).to(torch.float64) * (1.0 / 9007199254740992.0)
