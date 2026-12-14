#!/bin/bash
# SPDX-License-Identifier: MIT
# Benchmark patch of a LOCAL COPY of the Gell sources (fetched by run_gell_benchmark.sh; Gell is not part of this repository and has no licence that allows redistribution).
# Every change is a run-time configuration or a measurement aid; none touches the numerical code:
#   Voxel_length 25 -> 20 um, Cell_Init_num 2347 -> 1157, Max_Simulation_Time -> 66 min     (the workload of the HDS model: 100^3 voxels of 20 um, 1,157 cells; see benchmarks/README.md)
#   output path -> $DATA;  per-iteration time print on;  the final pause call removed;  clock() -> elapsed wall time (gb_clock.h)
# and a float64 copy of the mesh solver header (include/LODkernel64.cuh: every `float` replaced by `double`; same algorithm and constants), the accuracy reference of Gell's float32 solver.
# With the third argument `equivalent`, the diffusion call of the main program is replaced by the step with the HDS border semantics (gb_equiv.cuh).
#   patch_gell.sh <gell_dir> <output_dir_for_gell_csv> [equivalent]
set -euo pipefail
D=$1; DATA=$2; MODE=${3:-shipped}
GB=${GB_DIR:-$(cd "$(dirname "$0")" && pwd)}
cd "$D"
sed -i 's/\r$//' Main.cu include/*
sed -i 's/^#define Voxel_length 25.*/#define Voxel_length 20/' include/Definitions.h
sed -i 's/^#define Cell_Init_num 2347/#define Cell_Init_num 1157/' include/Definitions.h
sed -i 's/^#define Max_Simulation_Time .*/#define Max_Simulation_Time 66.f/' include/Definitions.h
sed -i "s#std::string datapath = \"D:/Gell_Data/HDS/test/\";#std::string datapath = \"$DATA/\";#" Main.cu
sed -i 's/^#define show_time_every_iter .*/#define show_time_every_iter   true/' Main.cu
sed -i 's/system("pause");//' Main.cu
cp "$GB/gb_clock.h" "$GB/gb_equiv.cuh" .
sed -i 's|#include <time.h>|#include <time.h>\n#include "gb_clock.h"|' Main.cu
if [ ! -f include/LODkernel64.cuh ]; then sed 's/\bfloat\b/double/g' include/LODkernel.cuh > include/LODkernel64.cuh; fi
if [ "$MODE" = "equivalent" ]; then
  sed -i 's|#include "./include/LODkernel.cuh"|#include "./include/LODkernel.cuh"\n#include "gb_equiv.cuh"|' Main.cu
  sed -i 's|O2Mesh.LODsolver(GC, currentnum);|gb_equiv_step(O2Mesh);|' Main.cu
  grep -c "gb_equiv_step" Main.cu
fi
grep -n "^#define Voxel_length\|^#define Cell_Init_num\|^#define Max_Simulation_Time" include/Definitions.h
