// SPDX-License-Identifier: MIT
// Oxygen line solver (SPECIFICATION.md, section 2). One thread per grid line; the line's work array lives in shared memory next to the pivot and
// multiplier tables. A line is solved from its LU factors:
//   forward  z[0] = r[0],  z[i] = r[i] + lower[i] z[i-1]
//   backward x[n-1] = z[n-1] / pivot[n-1],  x[i] = (z[i] + a x[i+1]) / pivot[i]
// Dirichlet voxels form a border of `border` layers along every axis; they enter the solve with the boundary value and leave with it, and a line that lies
// entirely in the border is just set to the boundary value. Compile with -fmad=false (fused operations only where fma() is written).
//   Real = double, kDivide = true : division by the pivots
//   Real = float,  kDivide = false: multiplication by float reciprocal pivots (the table then holds 1 / pivot)
#include <cuda_runtime.h>
#include <cstdint>
#include "hds_export.h"

namespace {

__device__ __forceinline__ void line_origin(int axis, int hi, int lo, int n, size_t& base, size_t& stride) {
    // `axis` is the array axis the line runs along (2: contiguous x); (hi, lo) are the other two coordinates in array order
    if (axis == 2) { base = ((size_t)hi * n + lo) * n; stride = 1; }
    else if (axis == 1) { base = (size_t)hi * n * n + lo; stride = n; }
    else { base = (size_t)hi * n + lo; stride = (size_t)n * n; }
}

// shared memory: [work: n * L Real][pivot: n Real][lower: n Real]
template <typename Real, bool kDivide>
__global__ void solve_lines(Real* __restrict__ u, int n, int border, Real value, Real a, const Real* __restrict__ pivot, const Real* __restrict__ lower, int axis) {
    extern __shared__ __align__(16) unsigned char shared_raw[];
    const int L = blockDim.x, t = threadIdx.x;
    Real* work = reinterpret_cast<Real*>(shared_raw);
    Real* piv = work + (size_t)n * L;
    Real* low = piv + n;
    for (int i = t; i < n; i += L) { piv[i] = pivot[i]; low[i] = lower[i]; }
    __syncthreads();

    const int line = blockIdx.x * L + t;
    if (line >= n * n) return;
    const int hi = line / n, lo = line % n;
    size_t base, stride;
    line_origin(axis, hi, lo, n, base, stride);
    const bool all_border = hi < border || hi >= n - border || lo < border || lo >= n - border;
    if (all_border) {
        for (int p = 0; p < n; ++p) u[base + (size_t)p * stride] = value;
        return;
    }
    Real z = 0;
    #pragma unroll 8
    for (int p = 0; p < n; ++p) {
        const bool fixed = p < border || p >= n - border;
        const Real r = fixed ? value : u[base + (size_t)p * stride];
        z = (p == 0) ? r : fma(low[p], z, r);
        work[(size_t)p * L + t] = z;
    }
    Real x = kDivide ? z / piv[n - 1] : z * piv[n - 1];
    u[base + (size_t)(n - 1) * stride] = (n - 1 >= n - border) ? value : x;
    #pragma unroll 4
    for (int p = n - 2; p >= 0; --p) {
        const Real s = fma(a, x, work[(size_t)p * L + t]);
        x = kDivide ? s / piv[p] : s * piv[p];
        u[base + (size_t)p * stride] = (p < border || p >= n - border) ? value : x;
    }
}

template <typename Real, bool kDivide>
int launch_step(Real* u, int n, int border, Real value, Real a, const Real* pivot, const Real* lower, int lines_per_block, void* stream, int repeats) {
    cudaStream_t s = (cudaStream_t)stream;
    const size_t smem = sizeof(Real) * ((size_t)n * lines_per_block + 2 * (size_t)n);
    static bool configured = false;
    if (!configured) {
        cudaFuncSetAttribute(solve_lines<Real, kDivide>, cudaFuncAttributeMaxDynamicSharedMemorySize, 99 * 1024);
        configured = true;
    }
    const int blocks = (n * n + lines_per_block - 1) / lines_per_block;
    for (int r = 0; r < repeats; ++r)
        for (int axis = 2; axis >= 0; --axis)
            solve_lines<Real, kDivide><<<blocks, lines_per_block, smem, s>>>(u, n, border, value, a, pivot, lower, axis);
    return (int)cudaGetLastError();
}

}  // namespace

HDS_EXPORT int oxygen_step_f64(double* u, int n, int border, double value, double a, const double* pivot, const double* lower, int lines_per_block, void* stream, int repeats) {
    return launch_step<double, true>(u, n, border, value, a, pivot, lower, lines_per_block, stream, repeats);
}

HDS_EXPORT int oxygen_step_f32(float* u, int n, int border, float value, float a, const float* inv_pivot, const float* lower, int lines_per_block, void* stream, int repeats) {
    return launch_step<float, false>(u, n, border, value, a, inv_pivot, lower, lines_per_block, stream, repeats);
}
