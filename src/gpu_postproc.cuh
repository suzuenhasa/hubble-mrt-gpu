#pragma once
// gpu_postproc.cuh — 100% Pure-CUDA Zero-Roundtrip Post-Processing & Persistent GPU Workspace
//   - Big-endian FITS SCI (f32) + DQ (i16) GPU byte-swap & DQ mask (__byte_perm)
//   - Persistent GPU buffer pool (zero per-chip cudaMalloc/cudaFree thrashing)
//   - Shared-memory tiled 2D separable Frangi Gaussian blurs
//   - GPU 3x3 sinogram NMS peak extractor (<15 KB D2H vs 42 MB)
//   - GPU coherent PSF quadrupole star-trailing detector (df64 hi-lo moments, FP64_OPS = 0)
//   - GPU native-resolution 241-offset profile median sampler + Frangi/DQ meta sampler
//   - GPU 10-segment continuity, centroid tracking & uniformity sampler
//   - GPU Vesuvius-style directional Frangi curved-arc marcher (0 bytes Frangi D2H!)
//   - Strict FP64_OPS = 0 across all device code!

#include "mrt_types.hpp"
#include "df64.cuh"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>

namespace hubblemrt {
namespace gpupost {

constexpr int kMaxGpuPeaks   = 8192;
constexpr int kMaxPsfTiles   = 1024;
constexpr int kMaxTrailCands = 16;
constexpr int kHalfD         = 120;
constexpr int kProfN         = 2 * kHalfD + 1; // 241
constexpr int kMaxFrangiSeeds = 4096;
constexpr int kMaxMarchSeeds  = 128;
constexpr int kMaxMarchPts    = 1204;
constexpr int kMaxGpuArcs     = 64;

struct GpuPeak {
    int   r;
    int   t;
    int   ray_len;
    float score;
    float mrt_val;
    float snr;
    float mf_snr;
    float mf_sig;
};

struct GpuTrailReq {
    float x0_full, y0_full, x1_full, y1_full;
    float x0_bin,  y0_bin,  x1_bin,  y1_bin;
};

struct GpuTrailMeta {
    float bad_dq_frac;
    float frangi_score;
};

struct GpuSegReq {
    float x0_full, y0_full, x1_full, y1_full;
    int   inner_hw;
    int   outer_lo;
    int   outer_hi;
    int   scan_hw;
    int   run_segs;
};

struct GpuSegOut {
    int   valid;
    int   best_d;
    int   in_cnt;
    float in_med;
    float out_med;
    float o_sig;
};

struct GpuFrangiSeed {
    int   x;
    int   y;
    float v;
};

struct GpuMrtLine {
    float x0, y0, x1, y1;
};

struct GpuArcOut {
    int   npix;
    float span_nat;
    float sag_nat;
    float bend_deg;
    float rms_nat;
    float agree;
    float mean_r;
    float x0_full, y0_full, x1_full, y1_full;
};

// ============================================================================
// 1. Fused GPU Big-Endian FITS Byte-Swap + DQ Mask (__byte_perm, FP64_OPS = 0)
// ============================================================================
__global__ void gpu_bswap_and_dq_mask_kernel(
    int n, const uint32_t* __restrict__ raw_sci_be, const uint16_t* __restrict__ raw_dq_be,
    uint16_t ignore_mask,
    float* __restrict__ out_sci, int16_t* __restrict__ out_dq, float* __restrict__ out_masked)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint32_t u_be = raw_sci_be[i];
    uint32_t u_le = __byte_perm(u_be, 0u, 0x0123u);
    float fv = __uint_as_float(u_le);

    uint16_t d_be = raw_dq_be[i];
    uint16_t d_le = static_cast<uint16_t>((d_be >> 8) | (d_be << 8));
    uint16_t bad  = d_le & static_cast<uint16_t>(~ignore_mask);

    out_sci[i]    = fv;
    out_dq[i]     = static_cast<int16_t>(d_le);
    out_masked[i] = (bad == 0u) ? fv : __int_as_float(0x7FC00000);
}

// ============================================================================
// 2. Shared-Memory Tiled Separable Frangi Gaussian Blurs (FP64_OPS = 0)
// ============================================================================
__global__ void gpu_frangi_gauss_x_smem_kernel(
    int W, int H, const float* __restrict__ in, float* __restrict__ out,
    const float* __restrict__ k, int rad)
{
    constexpr int kTileX = 128;
    constexpr int kMaxR  = 28;
    __shared__ float s_row[2][kTileX + 2 * kMaxR];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int y  = blockIdx.y * 2 + ty;
    if (y >= H) return;
    int x0 = blockIdx.x * kTileX;
    const float* src = in + y * W;

    int total = kTileX + 2 * rad;
    for (int lx = tx; lx < total; lx += kTileX) {
        int gx = min(W - 1, max(0, x0 - rad + lx));
        s_row[ty][lx] = src[gx];
    }
    __syncthreads();

    int x = x0 + tx;
    if (x >= W) return;
    float acc = 0.0f;
    int base = tx + rad;
    for (int d = -rad; d <= rad; ++d) {
        acc = fmaf(s_row[ty][base + d], k[d + rad], acc);
    }
    out[y * W + x] = acc;
}

__global__ void gpu_frangi_gauss_y_smem_kernel(
    int W, int H, const float* __restrict__ in, float* __restrict__ out,
    const float* __restrict__ k, int rad)
{
    constexpr int kTileX = 16;
    constexpr int kTileY = 16;
    constexpr int kMaxR  = 28;
    __shared__ float s_tile[kTileY + 2 * kMaxR][kTileX];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int x  = blockIdx.x * kTileX + tx;
    int y0 = blockIdx.y * kTileY;
    if (x >= W) return;

    int total = kTileY + 2 * rad;
    for (int ly = ty; ly < total; ly += kTileY) {
        int gy = min(H - 1, max(0, y0 - rad + ly));
        s_tile[ly][tx] = in[gy * W + x];
    }
    __syncthreads();

    int y = y0 + ty;
    if (y >= H) return;
    float acc = 0.0f;
    int base = ty + rad;
    for (int d = -rad; d <= rad; ++d) {
        acc = fmaf(s_tile[base + d][tx], k[d + rad], acc);
    }
    out[y * W + x] = acc;
}

// ============================================================================
// 3. GPU 3x3 Sinogram Non-Maximum Suppression Peak Extractor (FP64_OPS = 0)
// ============================================================================
__global__ void gpu_sino_nms_peaks_kernel(
    int P, int n_theta,
    const float* __restrict__ d_mrt, const int32_t* __restrict__ d_len,
    const float* __restrict__ d_snr, const float* __restrict__ d_mf_snr,
    const float* __restrict__ d_mf_sig, float snr_thresh,
    GpuPeak* __restrict__ d_peaks, int* __restrict__ d_peak_cnt, int max_peaks)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    int r = blockIdx.y * blockDim.y + threadIdx.y;
    if (t >= n_theta || r <= 0 || r >= P - 1) return;

    int idx = r * n_theta + t;
    float s_raw = d_snr[idx];
    float s_mf  = d_mf_snr[idx];
    float s     = fmaxf(s_raw, s_mf);
    if (s < snr_thresh) return;

    for (int dr = -1; dr <= 1; ++dr) {
        int rr = r + dr;
        for (int dt = -1; dt <= 1; ++dt) {
            if (dr == 0 && dt == 0) continue;
            int tt = t + dt;
            if (tt < 0) tt += n_theta;
            else if (tt >= n_theta) tt -= n_theta;
            int nb_i = rr * n_theta + tt;
            float nb = fmaxf(d_snr[nb_i], d_mf_snr[nb_i]);
            if (nb > s) return;
        }
    }
    int pos = atomicAdd(d_peak_cnt, 1);
    if (pos < max_peaks) {
        GpuPeak pk;
        pk.r       = r;
        pk.t       = t;
        pk.ray_len = d_len[idx];
        pk.score   = s;
        pk.mrt_val = d_mrt[idx];
        pk.snr     = s_raw;
        pk.mf_snr  = s_mf;
        pk.mf_sig  = d_mf_sig[idx];
        d_peaks[pos] = pk;
    }
}

// ============================================================================
// 4. GPU Coherent PSF Quadrupole Star-Trailing Detector (df64, FP64_OPS = 0)
// ============================================================================
__device__ __forceinline__ void smem_bitonic_sort_f32(float* s_arr, int n_pow2, int tid, int nthreads) {
    for (int k = 2; k <= n_pow2; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = tid; i < n_pow2; i += nthreads) {
                int ixj = i ^ j;
                if (ixj > i) {
                    float a = s_arr[i], b = s_arr[ixj];
                    bool asc = ((i & k) == 0);
                    if ((a > b) == asc) { s_arr[i] = b; s_arr[ixj] = a; }
                }
            }
            __syncthreads();
        }
    }
}

__global__ void gpu_coherent_psf_trailing_kernel(
    int W, int H, const float* __restrict__ sci, const int16_t* __restrict__ dq,
    uint16_t bad_mask, float bg_median, float img_std_nat,
    float2* __restrict__ d_e_out, int* __restrict__ d_e_cnt, int max_out)
{
    constexpr int kTile = 128;
    constexpr int kRad  = 14;
    constexpr int kThreads = 128;

    int tid = threadIdx.x;
    int tx  = (kRad + 2) + blockIdx.x * kTile;
    int ty  = (kRad + 2) + blockIdx.y * kTile;
    int tx1 = min(W - kRad - 2, tx + kTile);
    int ty1 = min(H - kRad - 2, ty + kTile);
    if (tx >= tx1 || ty >= ty1) return;

    float peak_thresh = bg_median + fmaxf(50.0f, 12.0f * img_std_nat);

    // Step 1: Parallel stride-2 scan of tile for brightest clean pixel
    float best_v = peak_thresh;
    int   bx = -1, by = -1;
    int   ny = (ty1 - ty + 1) / 2;
    int   nx = (tx1 - tx + 1) / 2;
    int   ntot = nx * ny;
    for (int idx = tid; idx < ntot; idx += kThreads) {
        int iy = idx / nx;
        int ix = idx - iy * nx;
        int y  = ty + iy * 2;
        int x  = tx + ix * 2;
        size_t p = static_cast<size_t>(y) * W + x;
        if ((static_cast<uint16_t>(dq[p]) & bad_mask) != 0u) continue;
        float v = sci[p];
        if (isfinite(v) && v > best_v) { best_v = v; bx = x; by = y; }
    }

    __shared__ float s_v[kThreads];
    __shared__ int   s_x[kThreads];
    __shared__ int   s_y[kThreads];
    __shared__ int   s_ok;
    __shared__ float s_sky[64];
    __shared__ int   s_sky_cnt;

    s_v[tid] = best_v; s_x[tid] = bx; s_y[tid] = by;
    __syncthreads();
    for (int off = kThreads / 2; off > 0; off >>= 1) {
        if (tid < off) {
            if (s_x[tid + off] >= 0 && (s_x[tid] < 0 || s_v[tid + off] > s_v[tid])) {
                s_v[tid] = s_v[tid + off];
                s_x[tid] = s_x[tid + off];
                s_y[tid] = s_y[tid + off];
            }
        }
        __syncthreads();
    }

    // Step 2: Thread 0 refines 5x5 local peak & checks 3x3 saturation
    if (tid == 0) {
        int px = s_x[0], py = s_y[0];
        float pv = s_v[0];
        int ok = (px >= 0) ? 1 : 0;
        if (ok) {
            for (int dy = -2; dy <= 2; ++dy) {
                for (int dx = -2; dx <= 2; ++dx) {
                    int gx = px + dx, gy = py + dy;
                    size_t p = static_cast<size_t>(gy) * W + gx;
                    if ((static_cast<uint16_t>(dq[p]) & bad_mask) != 0u) continue;
                    float v = sci[p];
                    if (isfinite(v) && v > pv) { pv = v; px = gx; py = gy; }
                }
            }
            if (px < kRad || px >= W - kRad || py < kRad || py >= H - kRad) ok = 0;
            if (ok) {
                for (int dy = -1; dy <= 1 && ok; ++dy)
                    for (int dx = -1; dx <= 1; ++dx)
                        if ((static_cast<uint16_t>(dq[static_cast<size_t>(py + dy) * W + (px + dx)]) & bad_mask) != 0u)
                            ok = 0;
            }
        }
        s_x[0] = px; s_y[0] = py; s_v[0] = pv; s_ok = ok; s_sky_cnt = 0;
    }
    __syncthreads();
    if (!s_ok) return;

    int px = s_x[0], py = s_y[0];
    float pv = s_v[0];

    // Step 3: Local perimeter sky median on 29x29 border (stride 2 -> 60 border positions)
    if (tid < 64) s_sky[tid] = 3.4e38f;
    __syncthreads();
    if (tid < 60) {
        int side = tid / 15;       // 0..3
        int step = (tid % 15) * 2; // 0..28 -> d = -14..+14
        int d = -kRad + step;
        int gx = px + ((side == 0 || side == 1) ? d : ((side == 2) ? -kRad : kRad));
        int gy = py + ((side == 2 || side == 3) ? d : ((side == 0) ? -kRad : kRad));
        size_t p = static_cast<size_t>(gy) * W + gx;
        if ((static_cast<uint16_t>(dq[p]) & bad_mask) == 0u) {
            float v = sci[p];
            if (isfinite(v)) {
                int pos = atomicAdd(&s_sky_cnt, 1);
                if (pos < 64) s_sky[pos] = v;
            }
        }
    }
    __syncthreads();
    int scnt = s_sky_cnt;
    if (scnt < 12) return;
    smem_bitonic_sort_f32(s_sky, 64, tid, kThreads);
    float loc_sky = s_sky[scnt >> 1];
    float pix_cut = fmaxf(3.0f * img_std_nat, 0.08f * (pv - loc_sky));

    // Step 4: Parallel first & second moments over 29x29 = 841 pixels (df64 hi-lo, FP64_OPS = 0!)
    df64 sw(0.0f, 0.0f), sx(0.0f, 0.0f), sy(0.0f, 0.0f);
    df64 sxx(0.0f, 0.0f), syy(0.0f, 0.0f), sxy(0.0f, 0.0f);
    int np = 0;
    constexpr int kBox = 2 * kRad + 1;
    for (int i = tid; i < kBox * kBox; i += kThreads) {
        int dy = (i / kBox) - kRad;
        int dx = (i % kBox) - kRad;
        size_t p = static_cast<size_t>(py + dy) * W + (px + dx);
        if ((static_cast<uint16_t>(dq[p]) & bad_mask) != 0u) continue;
        float wv = sci[p] - loc_sky;
        if (isfinite(wv) && wv > pix_cut) {
            float fdx = __int2float_rn(dx);
            float fdy = __int2float_rn(dy);
            sw  = df64_add_f32(sw,  wv);
            sx  = df64_add_f32(sx,  wv * fdx);
            sy  = df64_add_f32(sy,  wv * fdy);
            sxx = df64_add_f32(sxx, wv * fdx * fdx);
            syy = df64_add_f32(syy, wv * fdy * fdy);
            sxy = df64_add_f32(sxy, wv * fdx * fdy);
            ++np;
        }
    }

    __shared__ float sm_hi[6][kThreads];
    __shared__ float sm_lo[6][kThreads];
    __shared__ int   sm_np[kThreads];
    sm_hi[0][tid] = sw.hi;  sm_lo[0][tid] = sw.lo;
    sm_hi[1][tid] = sx.hi;  sm_lo[1][tid] = sx.lo;
    sm_hi[2][tid] = sy.hi;  sm_lo[2][tid] = sy.lo;
    sm_hi[3][tid] = sxx.hi; sm_lo[3][tid] = sxx.lo;
    sm_hi[4][tid] = syy.hi; sm_lo[4][tid] = syy.lo;
    sm_hi[5][tid] = sxy.hi; sm_lo[5][tid] = sxy.lo;
    sm_np[tid]    = np;
    __syncthreads();

    for (int off = kThreads / 2; off > 0; off >>= 1) {
        if (tid < off) {
            #pragma unroll
            for (int m = 0; m < 6; ++m) {
                df64 a(sm_hi[m][tid],       sm_lo[m][tid]);
                df64 b(sm_hi[m][tid + off], sm_lo[m][tid + off]);
                df64 c = df64_add(a, b);
                sm_hi[m][tid] = c.hi; sm_lo[m][tid] = c.lo;
            }
            sm_np[tid] += sm_np[tid + off];
        }
        __syncthreads();
    }

    if (tid == 0) {
        float tsw = sm_hi[0][0];
        if (sm_np[0] >= 6 && tsw > 0.0f) {
            float inv_sw = 1.0f / tsw;
            float cx  = sm_hi[1][0] * inv_sw;
            float cy  = sm_hi[2][0] * inv_sw;
            float mxx = sm_hi[3][0] * inv_sw - cx * cx;
            float myy = sm_hi[4][0] * inv_sw - cy * cy;
            float mxy = sm_hi[5][0] * inv_sw - cx * cy;
            float tr  = mxx + myy;
            if (tr >= 1.8f) {
                float e1 = (mxx - myy) / tr;
                float e2 = (2.0f * mxy) / tr;
                int pos = atomicAdd(d_e_cnt, 1);
                if (pos < max_out) d_e_out[pos] = make_float2(e1, e2);
            }
        }
    }
}

// ============================================================================
// 5. GPU Native-Resolution Trail Profile Sampler (grid=(241, n_cands), block=128)
//    100% exact median via 128-element SMEM Bitonic Sort, ZERO CPU pixel reads!
// ============================================================================
__global__ void gpu_trail_profile_kernel(
    int W, int H, const float* __restrict__ sci, const int16_t* __restrict__ dq,
    uint16_t bad_mask, float bg_median,
    const GpuTrailReq* __restrict__ reqs, int n_cands,
    float* __restrict__ out_profs)
{
    int di = blockIdx.x; // 0..240
    int ti = blockIdx.y; // 0..n_cands-1
    if (di >= kProfN || ti >= n_cands) return;

    int tid = threadIdx.x; // 0..127
    GpuTrailReq rq = reqs[ti];
    float dx = rq.x1_full - rq.x0_full;
    float dy = rq.y1_full - rq.y0_full;
    float len = sqrtf(fmaf(dx, dx, dy * dy));
    if (len < 32.0f) {
        if (tid == 0) out_profs[ti * kProfN + di] = __int_as_float(0x7FC00000);
        return;
    }
    float nx = -dy / len, ny = dx / len;
    float d  = __int2float_rn(di - kHalfD);
    // Keep dominant-axis step strictly > 1 px to avoid FP32 ties-to-even pixel duplication.
    const float span = fmaxf(fabsf(dx), fabsf(dy));
    int n_samp = min(128, max(1, static_cast<int>(floorf(span)) - 1));
    float inv_n = 1.0f / __int2float_rn(n_samp);

    __shared__ float s_v[128];
    __shared__ int   s_cnt[128];

    float val = 3.4e38f;
    int   ok  = 0;
    if (tid < n_samp) {
        float frac = (__int2float_rn(tid) + 0.5f) * inv_n;
        int ix = __float2int_rn(fmaf(frac, dx, rq.x0_full) + d * nx);
        int iy = __float2int_rn(fmaf(frac, dy, rq.y0_full) + d * ny);
        if (ix >= 0 && ix < W && iy >= 0 && iy < H) {
            size_t idx = static_cast<size_t>(iy) * W + ix;
            if ((static_cast<uint16_t>(dq[idx]) & bad_mask) == 0u) {
                float fv = sci[idx];
                if (isfinite(fv)) { val = fv - bg_median; ok = 1; }
            }
        }
    }
    s_v[tid]   = val;
    s_cnt[tid] = ok;
    __syncthreads();

    for (int off = 64; off > 0; off >>= 1) {
        if (tid < off) s_cnt[tid] += s_cnt[tid + off];
        __syncthreads();
    }
    int cnt = s_cnt[0];
    if (cnt == 0) {
        if (tid == 0) out_profs[ti * kProfN + di] = __int_as_float(0x7FC00000);
        return;
    }
    smem_bitonic_sort_f32(s_v, 128, tid, 128);
    if (tid == 0) {
        out_profs[ti * kProfN + di] = s_v[cnt >> 1];
    }
}

// Adaptive High-Density Native Profile Sampler (grid=(241, n_refine), block=256)
// Cap the sample count by the dominant-axis span for each fixed profile offset.
// The full sort still uses 1024 slots, padding unused entries with the sentinel.
__global__ void gpu_trail_profile_dense_kernel(
    int W, int H, const float* __restrict__ sci, const int16_t* __restrict__ dq,
    uint16_t bad_mask, float bg_median,
    const GpuTrailReq* __restrict__ reqs, int n_cands,
    float* __restrict__ out_profs)
{
    int di = blockIdx.x; // 0..240
    int ti = blockIdx.y; // 0..n_cands-1
    if (di >= kProfN || ti >= n_cands) return;

    int tid = threadIdx.x; // 0..255
    GpuTrailReq rq = reqs[ti];
    float dx = rq.x1_full - rq.x0_full;
    float dy = rq.y1_full - rq.y0_full;
    float len = sqrtf(fmaf(dx, dx, dy * dy));
    if (len < 32.0f) {
        if (tid == 0) out_profs[ti * kProfN + di] = __int_as_float(0x7FC00000);
        return;
    }
    // Arc-length spacing alone can round two diagonal samples to one pixel.
    // Keep the dominant-axis step strictly above 1 to avoid ties-to-even.
    const float span = fmaxf(fabsf(dx), fabsf(dy));
    int n_samp = min(1024, max(1, static_cast<int>(floorf(span)) - 1));
    float inv_n = 1.0f / __int2float_rn(n_samp);
    float nx = -dy / len, ny = dx / len;
    float d  = __int2float_rn(di - kHalfD);

    __shared__ float s_v[1024];
    __shared__ int   s_cnt[256];

    int local_ok = 0;
    #pragma unroll
    for (int i = tid; i < 1024; i += 256) {
        float val = 3.4e38f;
        if (i < n_samp) {
            float frac = (__int2float_rn(i) + 0.5f) * inv_n;
            int ix = __float2int_rn(fmaf(frac, dx, rq.x0_full) + d * nx);
            int iy = __float2int_rn(fmaf(frac, dy, rq.y0_full) + d * ny);
            if (ix >= 0 && ix < W && iy >= 0 && iy < H) {
                size_t idx = static_cast<size_t>(iy) * W + ix;
                if ((static_cast<uint16_t>(dq[idx]) & bad_mask) == 0u) {
                    float fv = sci[idx];
                    if (isfinite(fv)) { val = fv - bg_median; ++local_ok; }
                }
            }
        }
        s_v[i] = val;
    }
    s_cnt[tid] = local_ok;
    __syncthreads();

    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) s_cnt[tid] += s_cnt[tid + off];
        __syncthreads();
    }
    int cnt = s_cnt[0];
    if (cnt == 0) {
        if (tid == 0) out_profs[ti * kProfN + di] = __int_as_float(0x7FC00000);
        return;
    }
    smem_bitonic_sort_f32(s_v, 1024, tid, 256);
    if (tid == 0) {
        out_profs[ti * kProfN + di] = s_v[cnt >> 1];
    }
}

// Computes exact core bad_dq_frac (d in [-2,+2] x 128 samples) + Frangi line score (64 samples) on GPU
__global__ void gpu_trail_meta_kernel(
    int src_w, int src_h, const int16_t* __restrict__ dq, uint16_t bad_mask,
    int bin_w, int bin_h, int bs, int f_rad, const float* __restrict__ d_fr,
    const GpuTrailReq* __restrict__ reqs, int n_cands,
    GpuTrailMeta* __restrict__ out_meta)
{
    int ti = blockIdx.x;
    if (ti >= n_cands) return;
    int tid = threadIdx.x; // 0..127

    GpuTrailReq rq = reqs[ti];
    float dx = rq.x1_full - rq.x0_full;
    float dy = rq.y1_full - rq.y0_full;
    float len = sqrtf(fmaf(dx, dx, dy * dy));

    int c_tot = 0, c_bad = 0;
    if (len >= 32.0f) {
        float nx = -dy / len, ny = dx / len;
        float frac = (__int2float_rn(tid) + 0.5f) * (1.0f / 128.0f);
        float bx = fmaf(frac, dx, rq.x0_full);
        float by = fmaf(frac, dy, rq.y0_full);
        for (int d = -2; d <= 2; ++d) {
            int ix = __float2int_rn(bx + d * nx);
            int iy = __float2int_rn(by + d * ny);
            if (ix >= 0 && ix < src_w && iy >= 0 && iy < src_h) {
                ++c_tot;
                if ((static_cast<uint16_t>(dq[static_cast<size_t>(iy) * src_w + ix]) & bad_mask) != 0u) ++c_bad;
            }
        }
    }

    float f_val = 0.0f;
    int   f_ok  = 0;
    if (tid < 64) {
        float fr = (__int2float_rn(tid) + 0.5f) * (1.0f / 64.0f);
        int bx = __float2int_rn(rq.x0_bin + fr * (rq.x1_bin - rq.x0_bin));
        int by = __float2int_rn(rq.y0_bin + fr * (rq.y1_bin - rq.y0_bin));
        if (bx >= f_rad && bx < bin_w - f_rad && by >= f_rad && by < bin_h - f_rad) {
            int nx0 = min(src_w - 1, max(0, bx * bs));
            int ny0 = min(src_h - 1, max(0, by * bs));
            uint16_t dq0 = static_cast<uint16_t>(dq[static_cast<size_t>(ny0) * src_w + nx0]);
            if ((dq0 & (256u | 2048u)) == 0u) {
                float best = 0.0f;
                for (int dyi = -f_rad; dyi <= f_rad; ++dyi)
                    for (int dxi = -f_rad; dxi <= f_rad; ++dxi)
                        best = fmaxf(best, d_fr[(by + dyi) * bin_w + (bx + dxi)]);
                f_val = best;
                f_ok  = 1;
            }
        }
    }

    __shared__ int   s_tot[128], s_bad[128], s_fok[128];
    __shared__ float s_fsum[128];
    s_tot[tid] = c_tot; s_bad[tid] = c_bad; s_fok[tid] = f_ok; s_fsum[tid] = f_val;
    __syncthreads();
    for (int off = 64; off > 0; off >>= 1) {
        if (tid < off) {
            s_tot[tid]  += s_tot[tid + off];
            s_bad[tid]  += s_bad[tid + off];
            s_fok[tid]  += s_fok[tid + off];
            s_fsum[tid] += s_fsum[tid + off];
        }
        __syncthreads();
    }
    if (tid == 0) {
        out_meta[ti].bad_dq_frac  = (s_tot[0] > 0) ? (__int2float_rn(s_bad[0]) / __int2float_rn(s_tot[0])) : 1.0f;
        out_meta[ti].frangi_score = (s_fok[0] > 0) ? (s_fsum[0] / __int2float_rn(s_fok[0])) : 0.0f;
    }
}

// ============================================================================
// 6. GPU 10-Segment Continuity, Centroid & Uniformity Sampler (FP64_OPS = 0)
//    grid = (10, n_cands), block = 256
//    Samples up to min(64, floor(len*0.1)) distinct native pixels/segment (<=1024 samples
//    in 4 KB SMEM) -> 2x tighter segment SNR & uniformity (seg_cv) with zero pixel duplication!
// ============================================================================
__global__ void gpu_trail_segments_kernel(
    int W, int H, const float* __restrict__ sci, const int16_t* __restrict__ dq,
    uint16_t bad_mask, float bg_median,
    const GpuSegReq* __restrict__ reqs, int n_cands,
    GpuSegOut* __restrict__ outs)
{
    int sg = blockIdx.x; // 0..9
    int ti = blockIdx.y; // 0..n_cands-1
    if (sg >= 10 || ti >= n_cands) return;

    int tid = threadIdx.x; // 0..255
    GpuSegReq rq = reqs[ti];
    int out_idx = ti * 10 + sg;
    if (!rq.run_segs) {
        if (tid == 0) outs[out_idx] = {0, 0, 0, 0.0f, 0.0f, 1.0f};
        return;
    }

    float dx = rq.x1_full - rq.x0_full;
    float dy = rq.y1_full - rq.y0_full;
    float len = sqrtf(fmaf(dx, dx, dy * dy));
    if (len < 32.0f) {
        if (tid == 0) outs[out_idx] = {0, 0, 0, 0.0f, 0.0f, 1.0f};
        return;
    }
    float nx = -dy / len, ny = dx / len;
    // Use the same dominant-axis spacing rule within each of the ten segments.
    const float seg_span = 0.1f * fmaxf(fabsf(dx), fabsf(dy));
    int n_seg_pts = min(64, max(1, static_cast<int>(floorf(seg_span)) - 1));
    float inv_seg_pts = 1.0f / __int2float_rn(n_seg_pts);

    constexpr int kScanPts = 24;
    __shared__ float s_prof[64];
    __shared__ float s_buf[1024];
    __shared__ int   s_cnt;
    __shared__ int   s_best_d;

    // Step 1: Local 1D segment perpendicular profile s_prof[-scan_hw..+scan_hw] (<=49 offsets)
    int prof_n = 2 * rq.scan_hw + 1;
    if (tid < prof_n) {
        int d = tid - rq.scan_hw;
        float vals[kScanPts];
        int nv = 0;
        for (int k = 0; k < kScanPts; ++k) {
            float frac = (__int2float_rn(sg) + (__int2float_rn(k) + 0.5f) * (1.0f / kScanPts)) * 0.1f;
            int ix = __float2int_rn(fmaf(frac, dx, rq.x0_full) + d * nx);
            int iy = __float2int_rn(fmaf(frac, dy, rq.y0_full) + d * ny);
            if (ix >= 0 && ix < W && iy >= 0 && iy < H) {
                size_t p = static_cast<size_t>(iy) * W + ix;
                if ((static_cast<uint16_t>(dq[p]) & bad_mask) == 0u) {
                    float fv = sci[p];
                    if (isfinite(fv)) vals[nv++] = fv - bg_median;
                }
            }
        }
        if (nv >= 4) {
            for (int a = 1; a < nv; ++a) {
                float key = vals[a];
                int b = a - 1;
                while (b >= 0 && vals[b] > key) { vals[b + 1] = vals[b]; --b; }
                vals[b + 1] = key;
            }
            s_prof[tid] = vals[nv >> 1];
        } else {
            s_prof[tid] = -1e30f;
        }
    }
    __syncthreads();
    if (tid == 0) {
        int bd = 0; float bpv = -1e30f;
        for (int i = 0; i < prof_n; ++i) {
            if (s_prof[i] > bpv) { bpv = s_prof[i]; bd = i - rq.scan_hw; }
        }
        s_best_d = bd;
        s_cnt    = 0;
    }
    for (int i = tid; i < 1024; i += 256) s_buf[i] = 3.4e38f;
    __syncthreads();

    // Step 2: Inner core flux median (|d| <= inner_hw, stepped so <= 1024 samples fit in s_buf)
    int d_span = 2 * rq.inner_hw + 1;
    int d_step = max(1, (d_span + 15) / 16);
    int n_doff = (d_span + d_step - 1) / d_step;
    int n_in_tot = n_doff * n_seg_pts;
    for (int i = tid; i < n_in_tot; i += 256) {
        int oi = i / n_seg_pts;
        int k  = i - oi * n_seg_pts;
        int d  = -rq.inner_hw + oi * d_step;
        float frac = (__int2float_rn(sg) + (__int2float_rn(k) + 0.5f) * inv_seg_pts) * 0.1f;
        int ix = __float2int_rn(fmaf(frac, dx, rq.x0_full) + d * nx);
        int iy = __float2int_rn(fmaf(frac, dy, rq.y0_full) + d * ny);
        if (ix >= 0 && ix < W && iy >= 0 && iy < H) {
            size_t p = static_cast<size_t>(iy) * W + ix;
            if ((static_cast<uint16_t>(dq[p]) & bad_mask) == 0u) {
                float fv = sci[p];
                if (isfinite(fv)) {
                    int pos = atomicAdd(&s_cnt, 1);
                    if (pos < 1024) s_buf[pos] = fv - bg_median;
                }
            }
        }
    }
    __syncthreads();
    int in_cnt = min(1024, s_cnt);
    if (in_cnt < 6) {
        if (tid == 0) outs[out_idx] = {0, s_best_d, in_cnt, 0.0f, 0.0f, 1.0f};
        return;
    }
    smem_bitonic_sort_f32(s_buf, 1024, tid, 256);
    float in_med = s_buf[in_cnt >> 1];
    __syncthreads();

    // Step 3: Outer baseline median & MAD sigma (sgn in {-1, +1}, d in [outer_lo..outer_hi] step 3)
    if (tid == 0) s_cnt = 0;
    for (int i = tid; i < 1024; i += 256) s_buf[i] = 3.4e38f;
    __syncthreads();

    int n_out_d = max(1, (rq.outer_hi - rq.outer_lo) / 3 + 1);
    int n_out_tot = 2 * n_out_d * n_seg_pts;
    for (int i = tid; i < n_out_tot; i += 256) {
        int sgn = (i < n_out_d * n_seg_pts) ? -1 : 1;
        int rem = (sgn < 0) ? i : (i - n_out_d * n_seg_pts);
        int oi  = rem / n_seg_pts;
        int k   = rem - oi * n_seg_pts;
        int d   = rq.outer_lo + oi * 3;
        float frac = (__int2float_rn(sg) + (__int2float_rn(k) + 0.5f) * inv_seg_pts) * 0.1f;
        int ix = __float2int_rn(fmaf(frac, dx, rq.x0_full) + (sgn * d) * nx);
        int iy = __float2int_rn(fmaf(frac, dy, rq.y0_full) + (sgn * d) * ny);
        if (ix >= 0 && ix < W && iy >= 0 && iy < H) {
            size_t p = static_cast<size_t>(iy) * W + ix;
            if ((static_cast<uint16_t>(dq[p]) & bad_mask) == 0u) {
                float fv = sci[p];
                if (isfinite(fv)) {
                    int pos = atomicAdd(&s_cnt, 1);
                    if (pos < 1024) s_buf[pos] = fv - bg_median;
                }
            }
        }
    }
    __syncthreads();
    int out_cnt = min(1024, s_cnt);
    if (out_cnt < 8) {
        if (tid == 0) outs[out_idx] = {0, s_best_d, in_cnt, in_med, 0.0f, 1.0f};
        return;
    }
    smem_bitonic_sort_f32(s_buf, 1024, tid, 256);
    float out_med = s_buf[out_cnt >> 1];
    __syncthreads();
    for (int i = tid; i < 1024; i += 256) {
        s_buf[i] = (i < out_cnt) ? fabsf(s_buf[i] - out_med) : 3.4e38f;
    }
    __syncthreads();
    smem_bitonic_sort_f32(s_buf, 1024, tid, 256);
    float o_sig = fmaxf(1e-3f, s_buf[out_cnt >> 1] / 0.67449f);
    if (tid == 0) {
        outs[out_idx] = {1, s_best_d, in_cnt, in_med, out_med, o_sig};
    }
}

// ============================================================================
// 7. GPU 2D Frangi Seed Collector & Parallel Directional Curved-Arc Marcher
//    ZERO bytes of d_fr / d_fa copied back to host! (FP64_OPS = 0)
// ============================================================================
__global__ void gpu_frangi_collect_seeds_kernel(
    int W, int H, int border, int s_stride, const float* __restrict__ d_fr,
    GpuFrangiSeed* __restrict__ d_seeds, int* __restrict__ d_seed_cnt, int max_seeds)
{
    int gx = border + (blockIdx.x * blockDim.x + threadIdx.x) * s_stride;
    int gy = border + (blockIdx.y * blockDim.y + threadIdx.y) * s_stride;
    if (gx >= W - border || gy >= H - border) return;
    float v = d_fr[gy * W + gx];
    if (v >= 0.55f) {
        int pos = atomicAdd(d_seed_cnt, 1);
        if (pos < max_seeds) d_seeds[pos] = {gx, gy, v};
    }
}

__global__ void gpu_frangi_march_arcs_kernel(
    int src_w, int src_h, const int16_t* __restrict__ dq, uint16_t bad_mask,
    int W, int H, int bs, int border, float step_sz, int snap_rad,
    const float* __restrict__ d_fr, const float* __restrict__ d_fa,
    const GpuFrangiSeed* __restrict__ d_sel_seeds, int n_sel,
    const GpuMrtLine* __restrict__ d_mrt_lines, int n_mrt_lines,
    float2* __restrict__ d_march_pts, // [n_sel * kMaxMarchPts]
    GpuArcOut* __restrict__ d_arcs, int* __restrict__ d_arc_cnt, int max_arcs)
{
    int si = blockIdx.x * blockDim.x + threadIdx.x;
    if (si >= n_sel) return;

    GpuFrangiSeed sd = d_sel_seeds[si];
    float a0  = d_fa[sd.y * W + sd.x];
    float dx0 = __cosf(a0), dy0 = __sinf(a0);

    float2* pts = d_march_pts + static_cast<size_t>(si) * kMaxMarchPts;
    // March backward into pts[0..599] (reversed into final chain), seed at 600, forward into pts[601..1200]
    auto run_dir = [&](float dir_s, int write_start, int write_step, float& sr_acc) -> int {
        float x = __int2float_rn(sd.x), y = __int2float_rn(sd.y);
        float dx = dx0 * dir_s, dy = dy0 * dir_s;
        int n = 0;
        for (int step = 0; step < 599; ++step) {
            x = fmaf(step_sz, dx, x);
            y = fmaf(step_sz, dy, y);
            int ix = __float2int_rn(x), iy = __float2int_rn(y);
            if (ix < border || ix >= W - border || iy < border || iy >= H - border) break;
            float nx = -dy, ny = dx;
            float best_v = -1.0f, best_d = 0.0f;
            for (int d = -snap_rad; d <= snap_rad; ++d) {
                int sx = __float2int_rn(x + d * nx);
                int sy = __float2int_rn(y + d * ny);
                if (sx >= border && sx < W - border && sy >= border && sy < H - border) {
                    float rv = d_fr[sy * W + sx];
                    if (rv > best_v) { best_v = rv; best_d = __int2float_rn(d); }
                }
            }
            if (best_v < 0.35f) break;
            x = fmaf(best_d, nx, x);
            y = fmaf(best_d, ny, y);
            ix = __float2int_rn(x); iy = __float2int_rn(y);
            if (ix < border || ix >= W - border || iy < border || iy >= H - border) break;
            float a_loc = d_fa[iy * W + ix];
            float ntx = __cosf(a_loc), nty = __sinf(a_loc);
            float dot = ntx * dx + nty * dy;
            if (dot < 0.0f) { ntx = -ntx; nty = -nty; dot = -dot; }
            if (dot > 0.94f) {
                dx = 0.7f * dx + 0.3f * ntx;
                dy = 0.7f * dy + 0.3f * nty;
                float nm = sqrtf(fmaf(dx, dx, dy * dy));
                if (nm > 1e-6f) { dx /= nm; dy /= nm; }
            }
            pts[write_start + n * write_step] = make_float2(x, y);
            sr_acc += best_v;
            ++n;
        }
        return n;
    };

    float sr = sd.v;
    int nb = run_dir(-1.0f, 599, -1, sr);
    pts[600] = make_float2(__int2float_rn(sd.x), __int2float_rn(sd.y));
    int nf = run_dir(+1.0f, 601, +1, sr);

    int c_start = 600 - nb;
    int c_len   = nb + 1 + nf;
    if (c_len < 80) return;

    float2 p_beg = pts[c_start];
    float2 p_end = pts[c_start + c_len - 1];
    float cdx = p_end.x - p_beg.x;
    float cdy = p_end.y - p_beg.y;
    float span_bin = sqrtf(fmaf(cdx, cdx, cdy * cdy));
    float span_nat = span_bin * __int2float_rn(bs);
    if (span_nat < 1000.0f) return;

    // Guard 1: Reject near-vertical CCD saturation bleed columns
    float vert_ratio = fabsf(cdx) / fmaxf(1.0f, fabsf(cdy));
    if (vert_ratio < 0.06f) {
        if (vert_ratio < 0.04f) return;
        int b_cnt = 0, t_cnt = 0;
        for (int i = 0; i < c_len; i += 2) {
            float2 pp = pts[c_start + i];
            int nx0 = min(src_w - 1, max(0, __float2int_rn(pp.x * bs)));
            int ny0 = min(src_h - 1, max(0, __float2int_rn(pp.y * bs)));
            ++t_cnt;
            if ((static_cast<uint16_t>(dq[static_cast<size_t>(ny0) * src_w + nx0]) & bad_mask) != 0u) ++b_cnt;
        }
        if (t_cnt > 0 && __int2float_rn(b_cnt) > 0.08f * __int2float_rn(t_cnt)) return;
    }

    float ux = cdx / span_bin, uy = cdy / span_bin;
    float vx = -uy,            vy = ux;
    float half_u = 0.5f * span_bin;
    float inv_hu = 1.0f / half_u;

    // Fit smooth quadratic v(t) = c0 + c1*t + c2*t^2 in pure FP32 (t in [-1, +1], well-conditioned!)
    float A[3][4] = {};
    for (int i = 0; i < c_len; ++i) {
        float2 pp = pts[c_start + i];
        float rx = pp.x - p_beg.x, ry = pp.y - p_beg.y;
        float u = rx * ux + ry * uy;
        float v = rx * vx + ry * vy;
        float t = (u - half_u) * inv_hu;
        float b[3] = {1.0f, t, t * t};
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) A[r][c] = fmaf(b[r], b[c], A[r][c]);
            A[r][3] = fmaf(b[r], v, A[r][3]);
        }
    }
    for (int c = 0; c < 3; ++c) {
        int piv = c;
        for (int r = c + 1; r < 3; ++r) if (fabsf(A[r][c]) > fabsf(A[piv][c])) piv = r;
        if (fabsf(A[piv][c]) < 1e-10f) return;
        if (piv != c) for (int k = c; k <= 3; ++k) { float tmp = A[c][k]; A[c][k] = A[piv][k]; A[piv][k] = tmp; }
        float inv_p = 1.0f / A[c][c];
        for (int k = c; k <= 3; ++k) A[c][k] *= inv_p;
        for (int r = 0; r < 3; ++r) {
            if (r == c) continue;
            float f = A[r][c];
            for (int k = c; k <= 3; ++k) A[r][k] -= f * A[c][k];
        }
    }
    float c0 = A[0][3], c1 = A[1][3], c2 = A[2][3];
    float sag_bin  = fabsf(c2);
    float s_lo     = (c1 - 2.0f * c2) * inv_hu;
    float s_hi     = (c1 + 2.0f * c2) * inv_hu;
    float bend_deg = fabsf(atanf(s_hi) - atanf(s_lo)) * 57.2957795f;
    float sag_nat  = sag_bin * __int2float_rn(bs);
    if (bend_deg < 12.0f || bend_deg > 120.0f || sag_nat < 25.0f) return;

    float ss = 0.0f;
    int n_agree = 0;
    for (int i = 0; i < c_len; ++i) {
        float2 pp = pts[c_start + i];
        float rx = pp.x - p_beg.x, ry = pp.y - p_beg.y;
        float u = rx * ux + ry * uy;
        float v = rx * vx + ry * vy;
        float t = (u - half_u) * inv_hu;
        float v_fit = c0 + t * (c1 + t * c2);
        float err = v - v_fit;
        ss = fmaf(err, err, ss);
        float dvdu = (c1 + 2.0f * c2 * t) * inv_hu;
        float pred_ang = atan2f(uy + dvdu * vy, ux + dvdu * vx);
        if (pred_ang < 0.0f) pred_ang += 3.14159265f;
        int ix = min(W - 1, max(0, __float2int_rn(pp.x)));
        int iy = min(H - 1, max(0, __float2int_rn(pp.y)));
        float da = fabsf(pred_ang - d_fa[iy * W + ix]);
        if (da > 1.5707963f) da = 3.14159265f - da;
        if (da <= 0.262f) ++n_agree;
    }
    float rms_nat = sqrtf(ss / __int2float_rn(c_len)) * __int2float_rn(bs);
    float agree   = __int2float_rn(n_agree) / __int2float_rn(c_len);
    float mean_r  = sr / __int2float_rn(c_len);
    if (rms_nat > 16.0f || sag_nat / fmaxf(2.0f, rms_nat) < 8.0f || agree < 0.75f || mean_r < 0.50f) return;

    // Guard 2: Skip if arc overlaps an already-confirmed straight MRT trail
    for (int ml = 0; ml < n_mrt_lines; ++ml) {
        GpuMrtLine ln = d_mrt_lines[ml];
        float tdx = ln.x1 - ln.x0, tdy = ln.y1 - ln.y0;
        float tl = sqrtf(fmaf(tdx, tdx, tdy * tdy));
        if (tl < 10.0f) continue;
        float tnx = -tdy / tl, tny = tdx / tl;
        int n_near = 0;
        for (int i = 0; i < c_len; i += 4) {
            float px = pts[c_start + i].x * bs, py = pts[c_start + i].y * bs;
            if (fabsf((px - ln.x0) * tnx + (py - ln.y0) * tny) < 60.0f) ++n_near;
        }
        if (n_near * 4 >= static_cast<int>(0.65f * __int2float_rn(c_len))) return;
    }

    int pos = atomicAdd(d_arc_cnt, 1);
    if (pos < max_arcs) {
        GpuArcOut ao;
        ao.npix     = c_len;
        ao.span_nat = span_nat;
        ao.sag_nat  = sag_nat;
        ao.bend_deg = bend_deg;
        ao.rms_nat  = rms_nat;
        ao.agree    = agree;
        ao.mean_r   = mean_r;
        ao.x0_full  = p_beg.x * bs;
        ao.y0_full  = p_beg.y * bs;
        ao.x1_full  = p_end.x * bs;
        ao.y1_full  = p_end.y * bs;
        d_arcs[pos] = ao;
    }
}

// ============================================================================
// Persistent GPU Workspace Pool (Zero per-chip cudaMalloc/cudaFree overhead!)
// ============================================================================
struct GpuWorkspace {
    int   src_w = 0, src_h = 0, W = 0, H = 0, P = 0, n_theta = 0;
    float dtheta_cached = -1.0f;

    uint32_t *d_raw_sci = nullptr;
    uint16_t *d_raw_dq  = nullptr;
    float    *d_sci = nullptr, *d_masked = nullptr, *d_bin = nullptr;
    int16_t  *d_dq = nullptr;
    float    *d_as = nullptr, *d_ftmp = nullptr, *d_fsm = nullptr, *d_fr = nullptr, *d_fa = nullptr, *d_fk = nullptr;
    float    *d_cos_hi = nullptr, *d_cos_lo = nullptr, *d_sin_hi = nullptr, *d_sin_lo = nullptr;
    float    *d_mrt = nullptr, *d_snr = nullptr, *d_mf_snr = nullptr, *d_mf_sig = nullptr;
    int32_t  *d_len = nullptr;
    uint32_t *d_hist = nullptr, *d_cnt = nullptr;

    GpuPeak       *d_peaks = nullptr;
    int           *d_peak_cnt = nullptr;
    float2        *d_psf_e = nullptr;
    int           *d_psf_cnt = nullptr;
    GpuTrailReq   *d_treqs = nullptr;
    float         *d_tprofs = nullptr;
    GpuTrailMeta  *d_tmeta = nullptr;
    GpuSegReq     *d_sreqs = nullptr;
    GpuSegOut     *d_souts = nullptr;
    GpuFrangiSeed *d_seeds = nullptr;
    int           *d_seed_cnt = nullptr;
    GpuFrangiSeed *d_sel_seeds = nullptr;
    GpuMrtLine    *d_mrt_lines = nullptr;
    float2        *d_march_pts = nullptr;
    GpuArcOut     *d_arcs = nullptr;
    int           *d_arc_cnt = nullptr;

    cudaArray_t         d_arr   = nullptr;
    cudaTextureObject_t tex_img = 0;
    cudaEvent_t         ev0 = nullptr, ev1 = nullptr;

    void release() {
        if (tex_img) { cudaDestroyTextureObject(tex_img); tex_img = 0; }
        if (d_arr)   { cudaFreeArray(d_arr); d_arr = nullptr; }
        if (ev0)     { cudaEventDestroy(ev0); ev0 = nullptr; }
        if (ev1)     { cudaEventDestroy(ev1); ev1 = nullptr; }
        auto freep = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        freep(d_raw_sci); freep(d_raw_dq); freep(d_sci); freep(d_dq); freep(d_masked);
        freep(d_bin); freep(d_as); freep(d_ftmp); freep(d_fsm); freep(d_fr); freep(d_fa); freep(d_fk);
        freep(d_cos_hi); freep(d_cos_lo); freep(d_sin_hi); freep(d_sin_lo);
        freep(d_mrt); freep(d_len); freep(d_snr); freep(d_mf_snr); freep(d_mf_sig);
        freep(d_hist); freep(d_cnt);
        freep(d_peaks); freep(d_peak_cnt); freep(d_psf_e); freep(d_psf_cnt);
        freep(d_treqs); freep(d_tprofs); freep(d_tmeta); freep(d_sreqs); freep(d_souts);
        freep(d_seeds); freep(d_seed_cnt); freep(d_sel_seeds); freep(d_mrt_lines);
        freep(d_march_pts); freep(d_arcs); freep(d_arc_cnt);
        src_w = src_h = W = H = P = n_theta = 0;
        dtheta_cached = -1.0f;
    }

    ~GpuWorkspace() { release(); }

    bool ensure(int sw, int sh, int bw, int bh, int p_pad, int nt, float dtheta_deg) {
        if (sw == src_w && sh == src_h && bw == W && bh == H && p_pad == P && nt == n_theta &&
            std::fabs(dtheta_deg - dtheta_cached) < 1e-6f) {
            return true;
        }
        release();
        const size_t src_n  = static_cast<size_t>(sw) * sh;
        const size_t bin_n  = static_cast<size_t>(bw) * bh;
        const size_t sino_n = static_cast<size_t>(p_pad) * nt;
        auto ck = [](cudaError_t e) {
            if (e != cudaSuccess) std::fprintf(stderr, "[CUDA-WS] %s\n", cudaGetErrorString(e));
            return e == cudaSuccess;
        };
        if (!ck(cudaMalloc(&d_raw_sci,   src_n * sizeof(uint32_t))) ||
            !ck(cudaMalloc(&d_raw_dq,    src_n * sizeof(uint16_t))) ||
            !ck(cudaMalloc(&d_sci,       src_n * sizeof(float))) ||
            !ck(cudaMalloc(&d_dq,        src_n * sizeof(int16_t))) ||
            !ck(cudaMalloc(&d_masked,    src_n * sizeof(float))) ||
            !ck(cudaMalloc(&d_bin,       bin_n * sizeof(float))) ||
            !ck(cudaMalloc(&d_as,        bin_n * sizeof(float))) ||
            !ck(cudaMalloc(&d_ftmp,      bin_n * sizeof(float))) ||
            !ck(cudaMalloc(&d_fsm,       bin_n * sizeof(float))) ||
            !ck(cudaMalloc(&d_fr,        bin_n * sizeof(float))) ||
            !ck(cudaMalloc(&d_fa,        bin_n * sizeof(float))) ||
            !ck(cudaMalloc(&d_fk,        64 * sizeof(float))) ||
            !ck(cudaMalloc(&d_cos_hi,    nt * sizeof(float))) ||
            !ck(cudaMalloc(&d_cos_lo,    nt * sizeof(float))) ||
            !ck(cudaMalloc(&d_sin_hi,    nt * sizeof(float))) ||
            !ck(cudaMalloc(&d_sin_lo,    nt * sizeof(float))) ||
            !ck(cudaMalloc(&d_mrt,       sino_n * sizeof(float))) ||
            !ck(cudaMalloc(&d_len,       sino_n * sizeof(int32_t))) ||
            !ck(cudaMalloc(&d_snr,       sino_n * sizeof(float))) ||
            !ck(cudaMalloc(&d_mf_snr,    sino_n * sizeof(float))) ||
            !ck(cudaMalloc(&d_mf_sig,    sino_n * sizeof(float))) ||
            !ck(cudaMalloc(&d_hist,      256 * sizeof(uint32_t))) ||
            !ck(cudaMalloc(&d_cnt,       sizeof(uint32_t))) ||
            !ck(cudaMalloc(&d_peaks,     kMaxGpuPeaks * sizeof(GpuPeak))) ||
            !ck(cudaMalloc(&d_peak_cnt,  sizeof(int))) ||
            !ck(cudaMalloc(&d_psf_e,     kMaxPsfTiles * sizeof(float2))) ||
            !ck(cudaMalloc(&d_psf_cnt,   sizeof(int))) ||
            !ck(cudaMalloc(&d_treqs,     kMaxTrailCands * sizeof(GpuTrailReq))) ||
            !ck(cudaMalloc(&d_tprofs,    kMaxTrailCands * kProfN * sizeof(float))) ||
            !ck(cudaMalloc(&d_tmeta,     kMaxTrailCands * sizeof(GpuTrailMeta))) ||
            !ck(cudaMalloc(&d_sreqs,     kMaxTrailCands * sizeof(GpuSegReq))) ||
            !ck(cudaMalloc(&d_souts,     kMaxTrailCands * 10 * sizeof(GpuSegOut))) ||
            !ck(cudaMalloc(&d_seeds,     kMaxFrangiSeeds * sizeof(GpuFrangiSeed))) ||
            !ck(cudaMalloc(&d_seed_cnt,  sizeof(int))) ||
            !ck(cudaMalloc(&d_sel_seeds, kMaxMarchSeeds * sizeof(GpuFrangiSeed))) ||
            !ck(cudaMalloc(&d_mrt_lines, kMaxTrailCands * sizeof(GpuMrtLine))) ||
            !ck(cudaMalloc(&d_march_pts, static_cast<size_t>(kMaxMarchSeeds) * kMaxMarchPts * sizeof(float2))) ||
            !ck(cudaMalloc(&d_arcs,      kMaxGpuArcs * sizeof(GpuArcOut))) ||
            !ck(cudaMalloc(&d_arc_cnt,   sizeof(int)))) {
            release();
            return false;
        }
        cudaChannelFormatDesc chDesc = cudaCreateChannelDesc<float>();
        if (!ck(cudaMallocArray(&d_arr, &chDesc, bw, bh))) { release(); return false; }
        cudaResourceDesc resDesc{};
        resDesc.resType = cudaResourceTypeArray;
        resDesc.res.array.array = d_arr;
        cudaTextureDesc texDesc{};
        texDesc.addressMode[0]   = cudaAddressModeClamp;
        texDesc.addressMode[1]   = cudaAddressModeClamp;
        texDesc.filterMode       = cudaFilterModePoint;
        texDesc.readMode         = cudaReadModeElementType;
        texDesc.normalizedCoords = 0;
        if (!ck(cudaCreateTextureObject(&tex_img, &resDesc, &texDesc, nullptr)) ||
            !ck(cudaEventCreate(&ev0)) || !ck(cudaEventCreate(&ev1))) {
            release();
            return false;
        }

        // Precompute & upload hi-lo trig tables ONCE per shape/dtheta!
        constexpr double kDeg2Rad = 3.14159265358979323846 / 180.0;
        std::vector<float> h_ch(nt), h_cl(nt), h_sh(nt), h_sl(nt);
        for (int t = 0; t < nt; ++t) {
            double a = static_cast<double>(t) * static_cast<double>(dtheta_deg) * kDeg2Rad;
            df64 dc = df64_from_double_host(std::cos(a));
            df64 ds = df64_from_double_host(std::sin(a));
            h_ch[t] = dc.hi; h_cl[t] = dc.lo;
            h_sh[t] = ds.hi; h_sl[t] = ds.lo;
        }
        if (!ck(cudaMemcpy(d_cos_hi, h_ch.data(), nt * sizeof(float), cudaMemcpyHostToDevice)) ||
            !ck(cudaMemcpy(d_cos_lo, h_cl.data(), nt * sizeof(float), cudaMemcpyHostToDevice)) ||
            !ck(cudaMemcpy(d_sin_hi, h_sh.data(), nt * sizeof(float), cudaMemcpyHostToDevice)) ||
            !ck(cudaMemcpy(d_sin_lo, h_sl.data(), nt * sizeof(float), cudaMemcpyHostToDevice))) {
            release();
            return false;
        }
        src_w = sw; src_h = sh; W = bw; H = bh; P = p_pad; n_theta = nt;
        dtheta_cached = dtheta_deg;
        return true;
    }
};

} // namespace gpupost
} // namespace hubblemrt
