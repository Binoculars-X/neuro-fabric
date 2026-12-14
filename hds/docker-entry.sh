#!/bin/bash
# SPDX-License-Identifier: MIT
# Entry point inside the hds-gpu container (run-hds.bat starts it with the source tree mounted at /hds).
#   docker-entry.sh [tier] [minutes] [seed]   run the simulation (tier: fp32 (default) or fp64)
#   docker-entry.sh test | validate [minutes] | bench | build | shell | benchmarks
# The kernels are built into /hds/build when they are missing; the GPU architecture is read from nvidia-smi unless ARCH is set.
set -euo pipefail
cd /hds
export PYTHONPATH=/hds
if [ -z "${ARCH:-}" ]; then
  cc=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n 1 | tr -d '. \r' || true)
  export ARCH="sm_${cc:-89}"
fi
build() { tr -d '\r' < /hds/build.sh | ARCH="$ARCH" bash; }
if [ ! -f build/liboxygen.so ] || [ ! -f build/libcontacts.so ] || [ ! -f build/libsink.so ]; then
  echo "building the CUDA kernels for $ARCH (first run)..."
  build
fi
mode="${1:-fp32}"
case "$mode" in
  build)      build ;;
  test)       python -m pytest -p no:cacheprovider -q tests ;;
  validate)   python validate.py --minutes "${2:-120}" ;;
  bench)      python benchmark.py ;;
  shell)      exec bash ;;
  benchmarks) shift; tr -d '\r' < benchmarks/gell/run_gell_benchmark.sh > /tmp/gell_benchmark.sh; bash /tmp/gell_benchmark.sh "$@" ;;
  fp64|fp32)
    minutes="${2:-60}"
    every=$(( ${minutes%.*} / 4 )); [ "$every" -lt 1 ] && every=1
    python run_reference.py --precision "$mode" --minutes "$minutes" --every "$every" --seed "${3:-1}" ;;
  *) echo "unknown mode: $mode (tier fp64|fp32, or test, validate, bench, build, shell, benchmarks)"; exit 2 ;;
esac
