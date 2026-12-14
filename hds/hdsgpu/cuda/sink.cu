// SPDX-License-Identifier: MIT
// Oxygen uptake (SPECIFICATION.md, section 2). The cells are sorted by oxygen voxel (done by the host once per change of voxels or constants). In an uptake pass
// every sorted cell whose voxel differs from its predecessor's is the head of a segment: it multiplies the constants of the segment's cells in sorted order (starting
// from 1, deterministic) and applies the voxel's uptake factor f (the product). No segment table is built, so a pass is a single launch without host synchronisation.
// Variants: f64 and f32 divide the density by f.
#include <cuda_runtime.h>
#include <cstdint>
#include "hds_export.h"

namespace {

template <typename Real>
__global__ void sink_pass(Real* __restrict__ density, const long long* __restrict__ voxel_sorted, const double* __restrict__ constant_sorted, int n) {
    const int k = threadIdx.x + blockDim.x * blockIdx.x;
    if (k >= n) return;
    const long long v = voxel_sorted[k];
    if (k > 0 && voxel_sorted[k - 1] == v) return;                 // not the head of its voxel's segment
    double f = 1.0;
    for (int j = k; j < n && voxel_sorted[j] == v; ++j) f *= constant_sorted[j];
    density[v] = density[v] / (Real)f;
}

}  // namespace

HDS_EXPORT int sink_pass_f64(double* density, const long long* voxel_sorted, const double* constant_sorted, int n, void* stream) {
    sink_pass<double><<<(n + 127) / 128, 128, 0, (cudaStream_t)stream>>>(density, voxel_sorted, constant_sorted, n);
    return (int)cudaGetLastError();
}

HDS_EXPORT int sink_pass_f32(float* density, const long long* voxel_sorted, const double* constant_sorted, int n, void* stream) {
    sink_pass<float><<<(n + 127) / 128, 128, 0, (cudaStream_t)stream>>>(density, voxel_sorted, constant_sorted, n);
    return (int)cudaGetLastError();
}
