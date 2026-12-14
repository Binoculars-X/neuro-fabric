# SPDX-License-Identifier: MIT
"""ctypes access to the compiled CUDA libraries (built from the .cu files in this directory by build.sh / build.bat into ``<release>/build``).

The kernels are plain ``extern "C"`` launchers taking raw device pointers, so they do not depend on the PyTorch C++ ABI; launches use the current PyTorch CUDA stream.
Library files: ``lib<name>.so`` (built by build.sh inside the Docker image).
"""
from __future__ import annotations

import ctypes
import os

import torch

_SEARCH = [os.environ.get("HDSGPU_CUDA_LIB", ""), os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "build")]
_cache: dict = {}


def _file_name(name: str) -> str:
    return f"lib{name}.so"


def library(name: str) -> ctypes.CDLL:
    if name not in _cache:
        for d in _SEARCH:
            path = os.path.join(d, _file_name(name)) if d else ""
            if path and os.path.exists(path):
                _cache[name] = ctypes.CDLL(path)
                break
        else:
            raise FileNotFoundError(f"{_file_name(name)} not found in {_SEARCH}; build the kernels first (bash build.sh, or run-hds.bat build)")
    return _cache[name]


def ptr(t: torch.Tensor) -> ctypes.c_void_p:
    return ctypes.c_void_p(t.data_ptr())


def stream() -> ctypes.c_void_p:
    return ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)


def check(code: int, what: str) -> None:
    if code:
        raise RuntimeError(f"{what}: CUDA error {code}")
