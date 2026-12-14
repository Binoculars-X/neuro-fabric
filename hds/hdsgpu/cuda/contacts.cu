// SPDX-License-Identifier: MIT
// Cell mechanics (SPECIFICATION.md, section 3). Three launches per update:
//   contact_keys  : cell-grid bin of every cell
//   contact_pack  : cells gathered into bin order as "bodies" (x, y, z, radius) after the host has sorted the bin keys
//   contact_step  : one thread per body accumulates the pair interactions with every body in the 27 surrounding bins, then performs the position update of that cell and
//                   the oxygen-voxel lookup of its new position. The three bins that differ only in x are adjacent in the sorted order, so a body scans nine contiguous
//                   ranges instead of 27 bins. The sum over a cell's neighbours is taken in sorted order (deterministic, no atomics).
// Variants: f64 and f32.
// Compile with -fmad=false (fused operations only where fma() is written).
#include <cuda_runtime.h>
#include <cstdint>
#include <math.h>
#include "hds_export.h"

namespace {

__device__ __forceinline__ int thread_rank() { return threadIdx.x + blockDim.x * blockIdx.x; }

template <typename Real>
struct alignas(4 * sizeof(Real)) Body { Real x, y, z, r; };

template <typename Real>
__global__ void bin_keys(const Real* __restrict__ pos, int* __restrict__ key, int n, int G, double base_x, double base_y, double base_z, double edge) {
    const int i = thread_rank();
    if (i >= n) return;
    const double base[3] = {base_x, base_y, base_z};
    int c[3];
    for (int k = 0; k < 3; ++k) {
        const int b = (int)floor(((double)pos[3 * i + k] - base[k]) / edge);
        c[k] = b < 0 ? 0 : (b > G - 1 ? G - 1 : b);
    }
    key[i] = (c[2] * G + c[1]) * G + c[0];
}

template <typename Real>
__global__ void pack_bodies(const Real* __restrict__ pos, const Real* __restrict__ radius, const long long* __restrict__ order, const int* __restrict__ key,
                            Body<Real>* __restrict__ body, int* __restrict__ slot_key, int n) {
    const int s = thread_rank();
    if (s >= n) return;
    const long long i = order[s];
    body[s] = Body<Real>{pos[3 * i], pos[3 * i + 1], pos[3 * i + 2], radius[i]};
    slot_key[s] = key[i];
}

template <typename Real>
__global__ void contact_update(const Body<Real>* __restrict__ body, const long long* __restrict__ slot_id, const int* __restrict__ slot_key,
                               const long long* __restrict__ bin_end, const Real* __restrict__ vprev, Real* __restrict__ pos_out, Real* __restrict__ vel_out,
                               Real* __restrict__ pressure_out, int* __restrict__ voxel_out, int n, int G, Real c_rep, Real c_adh, Real reach, Real k_now, Real k_prev,
                               Real pressure_norm, double domain_min, double h, int grid) {
    const int s = thread_rank();
    if (s >= n) return;
    const Body<Real> me = body[s];
    const int key = slot_key[s];
    const int cx = key % G, cy = (key / G) % G, cz = key / (G * G);
    const int x_lo = cx > 0 ? cx - 1 : 0, x_hi = cx < G - 1 ? cx + 1 : G - 1;      // inclusive bin range along x
    Real vx = 0, vy = 0, vz = 0, overlap = 0;
    for (int gz = cz - 1; gz <= cz + 1; ++gz) {
        if (gz < 0 || gz >= G) continue;
        for (int gy = cy - 1; gy <= cy + 1; ++gy) {
            if (gy < 0 || gy >= G) continue;
            const int row = (gz * G + gy) * G;
            const int first = (row + x_lo > 0) ? (int)bin_end[row + x_lo - 1] : 0;     // bin_end is the inclusive prefix sum of the bin counts
            const int last = (int)bin_end[row + x_hi];
            for (int q = first; q < last; ++q) {
                if (q == s) continue;
                const Body<Real> o = body[q];
                const Real ex = me.x - o.x, ey = me.y - o.y, ez = me.z - o.z;
                const Real R = me.r + o.r;
                const Real S = reach * R;
                Real dist_sq = fma(ez, ez, fma(ey, ey, ex * ex));    // fused products: fewer roundings than separate multiply and add
                if (!(dist_sq < S * S)) continue;                  // beyond the adhesion range: no interaction
                Real d = sqrt(dist_sq);
                d = d < (Real)1e-5 ? (Real)1e-5 : d;
                Real net = 0, a = 0;
                if (d <= R) {
                    const Real f = (R - d) / R;
                    a = f * f;
                    net = c_rep * a;
                }
                const Real w = (S - d) / S;
                net = fma(-c_adh, w * w, net);
                overlap += a;
                if (fabs(net) >= (Real)1e-16) {
                    const Real c = net / d;
                    vx = fma(c, ex, vx);
                    vy = fma(c, ey, vy);
                    vz = fma(c, ez, vz);
                }
            }
        }
    }
    const long long i = slot_id[s];
    vel_out[3 * i] = vx; vel_out[3 * i + 1] = vy; vel_out[3 * i + 2] = vz;
    pressure_out[i] = overlap / pressure_norm;
    const Real px = (me.x + k_now * vx) + k_prev * vprev[3 * i];
    const Real py = (me.y + k_now * vy) + k_prev * vprev[3 * i + 1];
    const Real pz = (me.z + k_now * vz) + k_prev * vprev[3 * i + 2];
    pos_out[3 * i] = px; pos_out[3 * i + 1] = py; pos_out[3 * i + 2] = pz;
    int v[3];
    const double p[3] = {(double)px, (double)py, (double)pz};
    for (int k = 0; k < 3; ++k) {
        int c = (int)floor((p[k] - domain_min) / h);
        v[k] = c < 0 ? 0 : (c > grid - 1 ? grid - 1 : c);
    }
    voxel_out[i] = (v[2] * grid + v[1]) * grid + v[0];
}

}  // namespace

#define CONTACT_EXPORT(SUFFIX, REAL)                                                                                                                                \
    HDS_EXPORT int contact_keys_##SUFFIX(const REAL* pos, int* key, int n, int G, double base_x, double base_y, double base_z, double edge, void* stream) {          \
        bin_keys<REAL><<<(n + 127) / 128, 128, 0, (cudaStream_t)stream>>>(pos, key, n, G, base_x, base_y, base_z, edge);                                             \
        return (int)cudaGetLastError();                                                                                                                              \
    }                                                                                                                                                                \
    HDS_EXPORT int contact_pack_##SUFFIX(const REAL* pos, const REAL* radius, const long long* order, const int* key, void* body, int* slot_key, int n, void* stream) {  \
        pack_bodies<REAL><<<(n + 127) / 128, 128, 0, (cudaStream_t)stream>>>(pos, radius, order, key, (Body<REAL>*)body, slot_key, n);                               \
        return (int)cudaGetLastError();                                                                                                                              \
    }                                                                                                                                                                \
    HDS_EXPORT int contact_step_##SUFFIX(const void* body, const long long* slot_id, const int* slot_key, const long long* bin_end, const REAL* vprev, REAL* pos_out,     \
                                         REAL* vel_out, REAL* pressure_out, int* voxel_out, int n, int G, double c_rep, double c_adh, double reach, double k_now,     \
                                         double k_prev, double pressure_norm, double domain_min, double h, int grid, void* stream) {                                 \
        contact_update<REAL><<<(n + 63) / 64, 64, 0, (cudaStream_t)stream>>>((const Body<REAL>*)body, slot_id, slot_key, bin_end, vprev, pos_out, vel_out,                  \
            pressure_out, voxel_out, n, G, (REAL)c_rep, (REAL)c_adh, (REAL)reach, (REAL)k_now, (REAL)k_prev, (REAL)pressure_norm, domain_min, h, grid);              \
        return (int)cudaGetLastError();                                                                                                                              \
    }

CONTACT_EXPORT(f64, double)
CONTACT_EXPORT(f32, float)
