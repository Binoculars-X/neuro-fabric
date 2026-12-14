#!/bin/bash
# SPDX-License-Identifier: MIT
# Build the CUDA libraries into ./build (CUDA toolkit with nvcc required; default architecture sm_89, override with ARCH=sm_80 etc.).
set -euo pipefail
ARCH=${ARCH:-sm_89}
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$HERE/build"
for k in oxygen contacts sink; do
  nvcc -O3 -std=c++17 -arch="$ARCH" -fmad=false -Xcompiler -fPIC -shared -o "$HERE/build/lib$k.so" "$HERE/hdsgpu/cuda/$k.cu"
  echo "built build/lib$k.so"
done
