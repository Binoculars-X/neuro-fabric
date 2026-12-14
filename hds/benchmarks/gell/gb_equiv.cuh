// SPDX-License-Identifier: MIT
// The diffusion step of the HDS model (SPECIFICATION.md, section 2) for the mesh structure of the Gell program, so that Gell's field can be computed with the same discrete scheme as hdsgpu.
// It is written from the specification, in the form of hdsgpu/cuda/oxygen.cu (forward elimination z_i = r_i + l_i z_{i-1}, back-substitution x_i = (z_i + a x_{i+1}) / p_i); the only
// input taken from the mesh structure are its field, its uptake-rate array and its factorisation tables (E = -l, F = p), plus Gell's uptake application, which is called unchanged.
// The scheme differs from the sweeps Gell ships in two details of the border, and only these:
//   (1) the kBorder voxel layers at every face belong to the line system: they enter with the boundary value, are solved like every other voxel, the back-substitution continues from
//       the solved value of the last voxel, and the layers are overwritten with the boundary value after the sweep (Gell replaces the last voxel by the boundary value inside the
//       back-substitution and re-imposes only the outermost layer, so its second layer keeps a solved value until the next step);
//   (2) a line that lies in the border is set to the boundary value.
// Needs the macros and the mesh structure of the patched Gell headers: Voxel_num, BlockWidth2d, BlockWidth3d, Diffusion_dt, O2_Diffusion_coef, Voxel_length,
// O2_Default_Concentration, meshupdatekernel and Mesh_struct (members p, p_rate, E, F).
#pragma once
#include <cuda_runtime.h>
#include <type_traits>

namespace gbeq {

constexpr int kBorder = 2;

__device__ __forceinline__ bool in_border(int i) { return i < kBorder || i >= Voxel_num - kBorder; }
__device__ __forceinline__ int coord(int block, int extent, int thread) { return block * extent + thread; }
constexpr int ceil_div(int a, int b) { return (a + b - 1) / b; }

// One thread per line of the cube (index = i + j n + k n^2). `axis` is the direction of the line (0: x, 1: y, 2: z); (u, v) are the two other coordinates in index order.
template <typename R>
__global__ void line_solve(R* field, const R* neg_lower, const R* pivot, R a, R value, int axis) {
    const int n = Voxel_num;
    const int u = coord(blockIdx.x, blockDim.x, threadIdx.x);
    const int v = coord(blockIdx.y, blockDim.y, threadIdx.y);
    if (u >= n || v >= n) return;
    const long step = axis == 0 ? 1L : (axis == 1 ? (long)n : (long)n * n);
    const long origin = axis == 0 ? (long)u * n + (long)v * n * n : (axis == 1 ? (long)u + (long)v * n * n : (long)u + (long)v * n);
    if (in_border(u) || in_border(v)) {
        for (int pos = 0; pos < n; ++pos) field[origin + pos * step] = value;
        return;
    }
    R z[Voxel_num];
    R carry = 0;
    for (int pos = 0; pos < n; ++pos) {
        const R r = in_border(pos) ? value : field[origin + pos * step];
        carry = (pos == 0) ? r : r - neg_lower[pos] * carry;
        z[pos] = carry;
    }
    R x = z[n - 1] / pivot[n - 1];
    field[origin + (long)(n - 1) * step] = value;
    for (int pos = n - 2; pos >= 0; --pos) {
        x = (z[pos] + a * x) / pivot[pos];
        field[origin + pos * step] = in_border(pos) ? value : x;
    }
}

}  // namespace gbeq

// One diffusion step: Gell's uptake application, then the three sweeps. `sync`: a device synchronisation after every kernel (as Gell runs its own step).
template <typename M>
void gb_equiv_step(M& mesh, bool sync = true) {
    typedef typename std::remove_pointer<decltype(mesh.p)>::type R;
    dim3 block2, block3, grid2, grid3;
    block2.x = block2.y = BlockWidth2d;
    block3.x = block3.y = block3.z = BlockWidth3d;
    grid2.x = grid2.y = gbeq::ceil_div(Voxel_num, BlockWidth2d);
    grid3.x = grid3.y = grid3.z = gbeq::ceil_div(Voxel_num, BlockWidth3d);
    const R a = (R)Diffusion_dt * (R)O2_Diffusion_coef / (R)(Voxel_length * Voxel_length);
    const R value = (R)O2_Default_Concentration;
    meshupdatekernel<<<grid3, block3>>>(mesh.p, mesh.p_rate);
    if (sync) cudaDeviceSynchronize();
    for (int axis = 0; axis < 3; ++axis) {
        gbeq::line_solve<R><<<grid2, block2>>>(mesh.p, mesh.E, mesh.F, a, value, axis);
        if (sync) cudaDeviceSynchronize();
    }
}
