// SPDX-License-Identifier: MIT
// Benchmark harness for the diffusion step of the Gell program. It includes the mesh structure of a locally fetched and patched copy of Gell (compile time only; no Gell code is part of
// this repository) and times its diffusion step or dumps its field after a number of steps under a frozen oxygen sink.
//   diffbench <sink.bin> <steps> <out.bin> [timing_reps]
//   sink.bin: float32 cube (Voxel_num^3, x fastest) of the uptake rate S >= 0 (1/min); the solver sees the rate -S
//   steps > 0: reset the field to the boundary value, run `steps` steps, write the field (float32, or float64 with -DGB_DOUBLE) to out.bin
//   timing_reps > 0: microseconds per diffusion step, (a) exactly as the step is called (a device synchronisation after every kernel) and (b) the same kernels launched back to back
//   with a single synchronisation (the launch-optimised bound for the same kernels); median of seven timings.
// Variants: default = the step as Gell ships it; -DGB_EQUIV = the step with the border semantics of the HDS model (gb_equiv.cuh); -DGB_DOUBLE = float64 (the accuracy reference of
// the same algorithm; the mesh header is converted by sed to double precision by patch_gell.sh).
#include "cuda_runtime.h"
#include "device_launch_parameters.h"
#include <thrust/host_vector.h>
#include <thrust/device_vector.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "include/Definitions.h"
#include "include/RandomFunctions.cuh"
#include "include/BasicFunctions.cuh"
#include "include/Cells.cuh"
#ifdef GB_DOUBLE
#include "include/LODkernel64.cuh"
typedef double Real;
#else
#include "include/LODkernel.cuh"
typedef float Real;
#endif
#include "gb_equiv.cuh"

#ifdef GB_EQUIV
#define GB_VARIANT "equivalent"
#else
#define GB_VARIANT "shipped"
#endif

static void step_synced(Mesh_struct& m) {
#ifdef GB_EQUIV
    gb_equiv_step(m, true);
#else
    m.LODsolver(nullptr, 0);
#endif
}

static void step_lean(Mesh_struct& m) {
#ifdef GB_EQUIV
    gb_equiv_step(m, false);
#else
    const dim3 b2(BlockWidth2d, BlockWidth2d), b3(BlockWidth3d, BlockWidth3d, BlockWidth3d);
    const int g2 = (Voxel_num + BlockWidth2d - 1) / BlockWidth2d, g3 = (Voxel_num + BlockWidth3d - 1) / BlockWidth3d;
    const dim3 gs2(g2, g2), gs3(g3, g3, g3);
    Setboundary<<<gs2, b2>>>(m.p, O2_Default_Concentration);
    meshupdatekernel<<<gs3, b3>>>(m.p, m.p_rate);
    LODkernel_x<<<gs2, b2>>>(m.p, m.E, m.F);
    LODkernel_y<<<gs2, b2>>>(m.p, m.E, m.F);
    LODkernel_z<<<gs2, b2>>>(m.p, m.E, m.F);
#endif
}

int main(int argc, char** argv) {
    if (argc < 4) { fprintf(stderr, "usage: diffbench sink.bin steps out.bin [timing_reps]\n"); return 2; }
    const int steps = atoi(argv[2]);
    const int reps = argc > 4 ? atoi(argv[4]) : 0;
    const size_t n3 = (size_t)Voxel_num * Voxel_num * Voxel_num;
    std::vector<float> sink(n3);
    FILE* fi = fopen(argv[1], "rb");
    if (!fi || fread(sink.data(), sizeof(float), n3, fi) != n3) { fprintf(stderr, "cannot read the sink file\n"); return 2; }
    fclose(fi);
    std::vector<Real> rate(n3);
    for (size_t i = 0; i < n3; ++i) rate[i] = -(Real)sink[i];

    Mesh_struct m(O2_Default_Concentration, O2_Diffusion_coef, O2_Decay_rate);
    cudaMemcpy(m.p_rate, rate.data(), n3 * sizeof(Real), cudaMemcpyHostToDevice);

    if (reps > 0) {
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0);
        cudaEventCreate(&e1);
        double synced[7], lean[7];
        for (int rep = 0; rep < 7; ++rep) {
            m.move_to_GPU();
            for (int w = 0; w < 100; ++w) step_synced(m);
            cudaDeviceSynchronize();
            cudaEventRecord(e0);
            for (int r = 0; r < reps; ++r) step_synced(m);
            cudaEventRecord(e1);
            cudaEventSynchronize(e1);
            float ms;
            cudaEventElapsedTime(&ms, e0, e1);
            synced[rep] = 1000.0 * ms / reps;
            m.move_to_GPU();
            for (int w = 0; w < 100; ++w) step_lean(m);
            cudaDeviceSynchronize();
            cudaEventRecord(e0);
            for (int r = 0; r < reps; ++r) step_lean(m);
            cudaEventRecord(e1);
            cudaEventSynchronize(e1);
            cudaEventElapsedTime(&ms, e0, e1);
            lean[rep] = 1000.0 * ms / reps;
        }
        for (int i = 0; i < 7; ++i) for (int j = i + 1; j < 7; ++j) {
            if (synced[j] < synced[i]) { double t = synced[i]; synced[i] = synced[j]; synced[j] = t; }
            if (lean[j] < lean[i]) { double t = lean[i]; lean[i] = lean[j]; lean[j] = t; }
        }
        printf("TIMING variant=%s precision=%s synced_us=%.2f launch_optimised_us=%.2f (median of 7 x %d steps)\n", GB_VARIANT, sizeof(Real) == 8 ? "float64" : "float32", synced[3], lean[3], reps);
    }
    if (steps > 0) {
        m.move_to_GPU();                                                    // cp holds the boundary value everywhere
        for (int s = 0; s < steps; ++s) step_synced(m);
        cudaDeviceSynchronize();
        std::vector<Real> field(n3);
        cudaMemcpy(field.data(), m.p, n3 * sizeof(Real), cudaMemcpyDeviceToHost);
        FILE* fo = fopen(argv[3], "wb");
        fwrite(field.data(), sizeof(Real), n3, fo);
        fclose(fo);
        printf("FIELD written %s after %d steps (%s, %s)\n", argv[3], steps, GB_VARIANT, sizeof(Real) == 8 ? "float64" : "float32");
    }
    return 0;
}
