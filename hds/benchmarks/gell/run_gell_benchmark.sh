#!/bin/bash
# SPDX-License-Identifier: MIT
# Comparison of the hdsgpu tiers with the Gell program on the same GPU (benchmarks/README.md). Runs inside the hds-gpu container (run-hds.bat benchmarks).
#   run_gell_benchmark.sh [all|prepare|diffusion|full|report]
# Gell is fetched from its public repository (commit archive over HTTPS, no Git) into benchmarks/results/work, patched there (patch_gell.sh) and built; nothing of Gell is stored elsewhere.
# Gell has no licence that permits redistribution: it is used here only on your machine, for this comparison.
set -euo pipefail
HDS=/hds; GB=$HDS/benchmarks/gell; OUT=$HDS/benchmarks/results; WORK=$OUT/work
COMMIT=8dbef194507e8326264b294c6ae22561cd2e8eb9
ARCHIVE_SHA256=81d82e38f4880f90d6f2cb0a6c4ee2b239cfc1cadb224bf7ba0948e25431f759
STAGE=${1:-all}
if [ -z "${ARCH:-}" ]; then cc=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1 | tr -d '. \r'); ARCH="sm_${cc:-89}"; fi
export PYTHONPATH=$HDS HDSGPU_CUDA_LIB=$HDS/build GB_WORK=$WORK GB_OUT=$OUT
mkdir -p "$OUT" "$WORK" "$WORK/gell_data"
NVCC="nvcc -O3 -std=c++17 -arch=$ARCH"

prepare() {
  if [ ! -f "$WORK/gell_clean/Main.cu" ]; then
    echo "== fetching Gell $COMMIT"
    curl -sSL -o "$WORK/gell.zip" "https://github.com/PhantomOtter/Gell/archive/$COMMIT.zip"
    got=$(sha256sum "$WORK/gell.zip" | cut -d' ' -f1)
    echo "archive sha256 $got"
    [ "$got" = "$ARCHIVE_SHA256" ] || echo "WARNING: the archive differs from the one this baseline was measured with ($ARCHIVE_SHA256)"
    rm -rf "$WORK/src"; unzip -q -o "$WORK/gell.zip" 'Gell-*/Main.cu' 'Gell-*/include/*' -d "$WORK/src"
    mkdir -p "$WORK/gell_clean"; cp -r "$WORK"/src/Gell-*/Main.cu "$WORK"/src/Gell-*/include "$WORK/gell_clean/"
  fi
  echo "== patching and building"
  rm -rf "$WORK/gell" "$WORK/gell_eq"
  cp -r "$WORK/gell_clean" "$WORK/gell"; cp -r "$WORK/gell_clean" "$WORK/gell_eq"
  GB_DIR=$GB bash <(tr -d '\r' < "$GB/patch_gell.sh") "$WORK/gell" "$WORK/gell_data"
  GB_DIR=$GB bash <(tr -d '\r' < "$GB/patch_gell.sh") "$WORK/gell_eq" "$WORK/gell_data" equivalent
  ( cd "$WORK/gell" && $NVCC -o HDS Main.cu 2>&1 | grep -i " error" || true )
  ( cd "$WORK/gell_eq" && $NVCC -o HDS Main.cu 2>&1 | grep -i " error" || true )
  ( cd "$WORK/gell" && $NVCC -I. -I"$GB" -o diffbench "$GB/gell_diffbench.cu" 2>&1 | grep -i " error" || true
    $NVCC -I. -I"$GB" -DGB_DOUBLE -o diffbench_64 "$GB/gell_diffbench.cu" 2>&1 | grep -i " error" || true
    $NVCC -I. -I"$GB" -DGB_EQUIV -o diffbench_eq "$GB/gell_diffbench.cu" 2>&1 | grep -i " error" || true
    $NVCC -I. -I"$GB" -DGB_EQUIV -DGB_DOUBLE -o diffbench_eq_64 "$GB/gell_diffbench.cu" 2>&1 | grep -i " error" || true )
  ls "$WORK/gell" "$WORK/gell_eq" | grep -E "^HDS|diffbench"
}

diffusion() {
  : > "$OUT/diffusion.log"
  python "$GB/frozen_accuracy.py" sinks
  cd "$WORK/gell"
  for sc in A B; do
    t=0; [ "$sc" = A ] && t=1000
    ./diffbench          "$WORK/sink_$sc.bin" 36000 "$WORK/gell32_$sc.bin"   $t | tee -a "$OUT/diffusion.log" | grep -E "TIMING|FIELD"
    ./diffbench_64       "$WORK/sink_$sc.bin" 36000 "$WORK/gell64_$sc.bin"   0 | grep FIELD
    ./diffbench_eq       "$WORK/sink_$sc.bin" 36000 "$WORK/gelleq32_$sc.bin" $t | tee -a "$OUT/diffusion.log" | grep -E "TIMING|FIELD"
    ./diffbench_eq_64    "$WORK/sink_$sc.bin" 36000 "$WORK/gelleq64_$sc.bin" 0 | grep FIELD
  done
  python "$GB/frozen_accuracy.py" compare 360 | tee -a "$OUT/diffusion.log"
}

full() {
  for i in 1 2 3; do
    ( cd "$WORK/gell"    && ./HDS > "$OUT/gell_full_shipped_$i.txt" 2>&1 )
    ( cd "$WORK/gell_eq" && ./HDS > "$OUT/gell_full_equivalent_$i.txt" 2>&1 )
    if [ "$i" -le 2 ]; then python "$GB/bench_ours.py" $([ "$i" = 1 ] && echo A || echo B) 15; fi
    tail -n 2 "$OUT/gell_full_shipped_$i.txt" | head -n 1
  done
}

case "$STAGE" in
  prepare) prepare ;;
  diffusion) diffusion ;;
  full) full ;;
  report) python "$GB/make_report.py" ;;
  all) prepare; diffusion; full; python "$GB/make_report.py" ;;
  *) echo "usage: run_gell_benchmark.sh [all|prepare|diffusion|full|report]"; exit 2 ;;
esac
