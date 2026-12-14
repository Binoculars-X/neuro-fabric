# SPDX-License-Identifier: MIT
"""hdsgpu: a PyTorch / CUDA implementation of a hanging-drop tumour-spheroid model (see SPECIFICATION.md)."""
from .engine import Spheroid

__all__ = ["Spheroid"]
