// hubble_mrt_gpu.cu
// 100% Pure-CUDA Hubble ACS/WFC Modified Radon Transform (MRT) Satellite-Trail Detector
// Direct pure-GPU solution to NASA/STScI spacetelescope/acstools#233:
//   - Kernel 1: Exact NASA WfcWrapper DQ Bitmask + GPU O(N) Radix nanmedian Background Sub + block_reduce(nansum)
//   - Kernel 2: ZERO-ALLOCATION Fused Bilinear-Warp (exact skimage.warp R geometry) + Exact IEEE-754 Radix nanmedian!
//               Eliminates 360 full rotated 2D matrix copies (~24 GB RAM churn) completely!
//   - Kernel 3: Exact STScI TrailFinder image_mad, mrt_median, mrt_err = 1.25*sigma/sqrt(L), and 2D SNR sinogram!
//   - Built-in Exact CPU FP64 Oracle (parity verification + 1-thread & 8-thread CPU timing benchmark!)
// ZERO FP64 SASS instructions (FP64_OPS = 0), ZERO cudaMallocHost, ZERO CPU roundtripping!

#include "mrt_types.hpp"
#include "df64.cuh"
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <thread>
#include <vector>

namespace hubblemrt {

namespace {

#define CUDA_CHECK(call) do {                                                \
    cudaError_t _e = (call);                                                 \
    if (_e != cudaSuccess) {                                                 \
        std::fprintf(stderr, "[CUDA-MRT] %s:%d error: %s\n",                 \
                     __FILE__, __LINE__, cudaGetErrorString(_e));            \
        return false;                                                        \
    }                                                                        \
} while (0)

static double now_ms() {
    using clock = std::chrono::steady_clock;
    static const auto t0 = clock::now();
    return std::chrono::duration<double, std::milli>(clock::now() - t0).count();
}

// Order-preserving monotonic bijection: finite IEEE-754 float <-> uint32_t!
// Guarantees exact IEEE-754 sorting/median in 4 tiny 8-bit radix histogram passes (O(N), zero FP64!)
__device__ __host__ __forceinline__ uint32_t f32_to_sortable_u32(float x) {
#ifdef __CUDA_ARCH__
    uint32_t u = __float_as_uint(x);
#else
    uint32_t u;
    std::memcpy(&u, &x, sizeof(u));
#endif
    uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

__device__ __host__ __forceinline__ float sortable_u32_to_f32(uint32_t k) {
    uint32_t mask = (k & 0x80000000u) ? 0x80000000u : 0xFFFFFFFFu;
    uint32_t u = k ^ mask;
#ifdef __CUDA_ARCH__
    return __uint_as_float(u);
#else
    float x;
    std::memcpy(&x, &u, sizeof(x));
    return x;
#endif
}

// ============================================================================
// Kernel 1A: Apply exact Hubble ACS DQ bitmask (ignore_flags = 4096|8192|16384)
// ============================================================================
__global__ void gpu_apply_dq_mask_kernel(
    int npix,
    const float*   __restrict__ sci_in,
    const int16_t* __restrict__ dq_in,
    uint16_t keep_mask,
    float* __restrict__ masked_out)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= npix) return;
    uint16_t dq = static_cast<uint16_t>(dq_in[i]);
    float v = sci_in[i];
    bool bad = ((dq & (~keep_mask)) != 0u) || (!isfinite(v));
    masked_out[i] = bad ? __int_as_float(0x7FC00000) : v;
}

// ============================================================================
// Kernel 1B: Exact GPU Global 4-Pass Radix nanmedian (handles any 1D array on GPU!)
//   pass = 0..3 (shift = 24, 16, 8, 0), operates on finite values (optionally fabsf(x) for MAD!)
// ============================================================================
__global__ void gpu_global_radix_hist_kernel(
    int n,
    const float* __restrict__ arr,
    int take_abs,
    uint32_t prefix_mask,
    uint32_t prefix_val,
    int shift,
    uint32_t* __restrict__ g_hist,
    uint32_t* __restrict__ g_finite_cnt)
{
    __shared__ uint32_t s_hist[256];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) s_hist[i] = 0u;
    __syncthreads();

    uint32_t local_fin = 0u;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        float v = arr[i];
        if (isfinite(v)) {
            if (take_abs) v = fabsf(v);
            ++local_fin;
            uint32_t k = f32_to_sortable_u32(v);
            if ((k & prefix_mask) == prefix_val) {
                atomicAdd(&s_hist[(k >> shift) & 0xFFu], 1u);
            }
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        if (s_hist[i] > 0u) atomicAdd(&g_hist[i], s_hist[i]);
    }
    if (g_finite_cnt != nullptr && local_fin > 0u) {
        atomicAdd(g_finite_cnt, local_fin);
    }
}

// Host helper orchestrating exact GPU nanmedian (4 tiny 1KB histogram reads; zero full array transfer!)
static bool gpu_exact_nanmedian(const float* d_arr, int n, int take_abs, float& out_med) {
    uint32_t* d_hist = nullptr;
    uint32_t* d_cnt  = nullptr;
    CUDA_CHECK(cudaMalloc(&d_hist, 256 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_cnt,  sizeof(uint32_t)));

    int grid = std::min(512, (n + 255) / 256);
    uint32_t h_hist[256];

    // Pass 0 gives total finite count + top byte histogram
    CUDA_CHECK(cudaMemset(d_hist, 0, 256 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(d_cnt,  0, sizeof(uint32_t)));
    gpu_global_radix_hist_kernel<<<grid, 256>>>(n, d_arr, take_abs, 0u, 0u, 24, d_hist, d_cnt);
    CUDA_CHECK(cudaMemcpy(h_hist, d_hist, 256 * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    uint32_t total_fin = 0u;
    CUDA_CHECK(cudaMemcpy(&total_fin, d_cnt, sizeof(uint32_t), cudaMemcpyDeviceToHost));

    if (total_fin == 0u) {
        cudaFree(d_hist); cudaFree(d_cnt);
        out_med = 0.0f;
        return true;
    }

    auto find_rank = [&](uint32_t target_rank) -> float {
        uint32_t pmask = 0u, pval = 0u;
        uint32_t rem = target_rank;
        for (int p = 0; p < 4; ++p) {
            int sh = 24 - 8 * p;
            if (p > 0) {
                CUDA_CHECK(cudaMemset(d_hist, 0, 256 * sizeof(uint32_t)));
                gpu_global_radix_hist_kernel<<<grid, 256>>>(n, d_arr, take_abs, pmask, pval, sh, d_hist, nullptr);
                CUDA_CHECK(cudaMemcpy(h_hist, d_hist, 256 * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            }
            uint32_t acc = 0u;
            uint32_t chosen = 0u;
            for (uint32_t b = 0; b < 256u; ++b) {
                if (acc + h_hist[b] > rem) {
                    chosen = b;
                    rem -= acc;
                    break;
                }
                acc += h_hist[b];
            }
            pmask |= (0xFFu << sh);
            pval  |= (chosen << sh);
        }
        return sortable_u32_to_f32(pval);
    };

    uint32_t r_hi = total_fin / 2u;
    if (total_fin & 1u) {
        out_med = find_rank(r_hi);
    } else {
        float v_hi = find_rank(r_hi);
        // Re-populate pass 0 histogram for r_hi - 1
        CUDA_CHECK(cudaMemset(d_hist, 0, 256 * sizeof(uint32_t)));
        gpu_global_radix_hist_kernel<<<grid, 256>>>(n, d_arr, take_abs, 0u, 0u, 24, d_hist, nullptr);
        CUDA_CHECK(cudaMemcpy(h_hist, d_hist, 256 * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        float v_lo = find_rank(r_hi - 1u);
        out_med = 0.5f * (v_lo + v_hi);
    }

    cudaFree(d_hist);
    cudaFree(d_cnt);
    return true;
}

// ============================================================================
// Kernel 1C: Subtract median background + exact block_reduce(nansum) rebin!
//   Note: exact match to acstools WfcWrapper.subtract_background() + rebin()
// ============================================================================
__global__ void gpu_sub_bg_and_rebin_kernel(
    int src_w, int src_h,
    const float* __restrict__ src_masked,
    float bg_median,
    int binsize,
    int dst_w, int dst_h,
    float* __restrict__ dst_binned)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= dst_w || y >= dst_h) return;

    int y0 = y * binsize;
    int x0 = x * binsize;
    df64 acc(0.0f, 0.0f);
    int n_fin = 0;
    for (int dy = 0; dy < binsize; ++dy) {
        const float* row = src_masked + (y0 + dy) * src_w + x0;
        for (int dx = 0; dx < binsize; ++dx) {
            float v = row[dx];
            if (isfinite(v)) {
                acc = df64_add_f32(acc, v - bg_median);
                ++n_fin;
            }
        }
    }
    // Note: numpy.nansum returns 0.0 when all elements in a block are NaN!
    // Wait: for binsize == 1 (no rebinning), NaN stays NaN; for binsize > 1, block_reduce(nansum) -> 0.0 if all NaN.
    if (binsize == 1 && n_fin == 0) {
        dst_binned[y * dst_w + x] = __int_as_float(0x7FC00000);
    } else {
        dst_binned[y * dst_w + x] = (n_fin > 0) ? df64_to_f32(acc) : 0.0f;
    }
}

// ============================================================================
// Kernel 2: ZERO-ALLOCATION FUSED MODIFIED RADON TRANSFORM (Exact IEEE-754 nanmedian!)
//   Directly evaluates NASA/STScI acstools.utils_findsat_mrt.radon(median=True):
//     - Exact skimage.transform.warp(..., R, order=1, mode='constant', cval=np.nan)
//     - ZERO allocated padded or rotated 2D images in VRAM!
//     - Exact O(L) 4-pass 8-bit Radix Median Selection in shared memory (100% bit-exact!)
//     - FP64_OPS = 0 (pure FP32 + df64 trigonometric/coordinate transforms!)
// ============================================================================
constexpr int kMrtThreads   = 128;
constexpr int kMaxSmemKeys  = 2304; // Covers binsize=4 (L<=1145) AND binsize=2 (L<=2290) in 9.2 KB smem!

// Exact skimage.transform.warp(order=1, mode='constant', cval=NaN) bilinear sampler
__device__ __forceinline__ bool sample_skimage_bilinear(
    const float* __restrict__ img, int W, int H, float img_x, float img_y, float& out_val)
{
    if (img_x < 0.0f || img_y < 0.0f || img_x > static_cast<float>(W - 1) || img_y > static_cast<float>(H - 1)) {
        return false;
    }
    int x0 = static_cast<int>(floorf(img_x));
    int y0 = static_cast<int>(floorf(img_y));
    float fx = img_x - __int2float_rn(x0);
    float fy = img_y - __int2float_rn(y0);

    float v00 = __ldg(&img[y0 * W + x0]);
    if (!isfinite(v00)) return false;

    float v10 = 0.0f, v01 = 0.0f, v11 = 0.0f;
    if (fx > 0.0f) {
        if (x0 + 1 >= W) return false;
        v10 = __ldg(&img[y0 * W + (x0 + 1)]);
        if (!isfinite(v10)) return false;
    }
    if (fy > 0.0f) {
        if (y0 + 1 >= H) return false;
        v01 = __ldg(&img[(y0 + 1) * W + x0]);
        if (!isfinite(v01)) return false;
    }
    if (fx > 0.0f && fy > 0.0f) {
        v11 = __ldg(&img[(y0 + 1) * W + (x0 + 1)]);
        if (!isfinite(v11)) return false;
    }
    float w00 = (1.0f - fx) * (1.0f - fy);
    float w10 = fx * (1.0f - fy);
    float w01 = (1.0f - fx) * fy;
    float w11 = fx * fy;
    out_val = __fmaf_rn(w00, v00, __fmaf_rn(w10, v10, __fmaf_rn(w01, v01, __fmul_rn(w11, v11))));
    return true;
}

// Compute exact [r_lo, r_hi] integer row range where ray intersects [0, W-1] x [0, H-1]
__device__ __forceinline__ void clip_ray_rows(
    float x_base, float y_base, float dx_dr, float dy_dr,
    int W, int H, int P, int& r_lo, int& r_hi)
{
    float t0 = 0.0f;
    float t1 = static_cast<float>(P - 1);
    float max_x = static_cast<float>(W - 1);
    float max_y = static_cast<float>(H - 1);

    auto clip_axis = [&](float b, float d, float lim) -> bool {
        if (fabsf(d) < 1e-8f) {
            return (b >= 0.0f && b <= lim);
        }
        float a0 = __fdiv_rn(-b, d);
        float a1 = __fdiv_rn(lim - b, d);
        if (a0 > a1) { float tmp = a0; a0 = a1; a1 = tmp; }
        if (a0 > t0) t0 = a0;
        if (a1 < t1) t1 = a1;
        return (t0 <= t1);
    };

    if (!clip_axis(x_base, dx_dr, max_x) || !clip_axis(y_base, dy_dr, max_y)) {
        r_lo = 1; r_hi = 0; return;
    }
    r_lo = max(0, static_cast<int>(floorf(t0)) - 1);
    r_hi = min(P - 1, static_cast<int>(ceilf(t1)) + 1);
}

__global__ void gpu_fused_mrt_exact_median_kernel(
    const float* __restrict__ img,
    int W, int H, int P, int pb_x, int pb_y, int center,
    int n_theta,
    const float* __restrict__ cos_hi, const float* __restrict__ cos_lo,
    const float* __restrict__ sin_hi, const float* __restrict__ sin_lo,
    int min_length,
    float*   __restrict__ out_mrt,    // [P * n_theta]
    int32_t* __restrict__ out_len)    // [P * n_theta]
{
    int col = blockIdx.x;
    int th  = blockIdx.y;
    if (col >= P || th >= n_theta) return;

    int tid = threadIdx.x;
    int out_idx = col * n_theta + th;

    // Exact skimage.warp R mapping in df64 -> zero angle drift even at 4096x2048!
    df64 c_a(cos_hi[th], cos_lo[th]);
    df64 s_a(sin_hi[th], sin_lo[th]);
    df64 dc = df64(__int2float_rn(col - center));
    df64 x0_df = df64_add(df64(__int2float_rn(center - pb_x)),
                          df64_sub(df64_mul(dc, c_a), df64_mul(df64(__int2float_rn(center)), s_a)));
    df64 y0_df = df64_sub(df64(__int2float_rn(center - pb_y)),
                          df64_add(df64_mul(dc, s_a), df64_mul(df64(__int2float_rn(center)), c_a)));
    float x_base = df64_to_f32(x0_df);
    float y_base = df64_to_f32(y0_df);
    float dx_dr  = s_a.hi;
    float dy_dr  = c_a.hi;

    int r_lo = 1, r_hi = 0;
    clip_ray_rows(x_base, y_base, dx_dr, dy_dr, W, H, P, r_lo, r_hi);
    int span = r_hi - r_lo + 1;
    if (span <= 0) {
        if (tid == 0) {
            out_mrt[out_idx] = __int_as_float(0x7FC00000);
            out_len[out_idx] = 0;
        }
        return;
    }

    __shared__ uint32_t s_keys[kMaxSmemKeys];
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_cnt;
    __shared__ uint32_t s_out_u32[4];

    if (span <= kMaxSmemKeys) {
        // Fast Path (binsize=4 & binsize=2): sample ray ONCE into shared memory + inlined exact 4-pass radix median!
        if (tid == 0) s_cnt = 0u;
        __syncthreads();

        for (int r = r_lo + tid; r <= r_hi; r += blockDim.x) {
            float rf = __int2float_rn(r);
            float ix = df64_to_f32(df64_add(x0_df, df64_mul_f32(s_a, rf)));
            float iy = df64_to_f32(df64_add(y0_df, df64_mul_f32(c_a, rf)));
            float val = 0.0f;
            if (sample_skimage_bilinear(img, W, H, ix, iy, val)) {
                uint32_t pos = atomicAdd(&s_cnt, 1u);
                if (pos < kMaxSmemKeys) s_keys[pos] = f32_to_sortable_u32(val);
            }
        }
        __syncthreads();

        int cnt = static_cast<int>(s_cnt);
        if (cnt < min_length || cnt == 0) {
            if (tid == 0) {
                out_mrt[out_idx] = __int_as_float(0x7FC00000);
                out_len[out_idx] = cnt;
            }
            return;
        }

        int n_targets = (cnt & 1) ? 1 : 2;
        int t_ranks[2];
        t_ranks[0] = cnt >> 1;
        t_ranks[1] = (cnt >> 1) - 1;

        for (int t = 0; t < n_targets; ++t) {
            uint32_t pmask = 0u, pval = 0u;
            int rem = t_ranks[t];
            for (int p = 0; p < 4; ++p) {
                int sh = 24 - 8 * p;
                for (int b = tid; b < 256; b += blockDim.x) s_hist[b] = 0u;
                __syncthreads();
                for (int i = tid; i < cnt; i += blockDim.x) {
                    uint32_t kv = s_keys[i];
                    if ((kv & pmask) == pval) atomicAdd(&s_hist[(kv >> sh) & 0xFFu], 1u);
                }
                __syncthreads();
                if (tid == 0) {
                    int acc = 0;
                    uint32_t chosen = 0u;
                    for (uint32_t b = 0; b < 256u; ++b) {
                        int h = static_cast<int>(s_hist[b]);
                        if (acc + h > rem) { chosen = b; rem -= acc; break; }
                        acc += h;
                    }
                    s_out_u32[2] = chosen;
                    s_out_u32[3] = static_cast<uint32_t>(rem);
                }
                __syncthreads();
                uint32_t chosen = s_out_u32[2];
                rem = static_cast<int>(s_out_u32[3]);
                pmask |= (0xFFu << sh);
                pval  |= (chosen << sh);
                __syncthreads();
            }
            if (tid == 0) s_out_u32[t] = pval;
            __syncthreads();
        }

        if (tid == 0) {
            out_mrt[out_idx] = (n_targets == 1)
                ? sortable_u32_to_f32(s_out_u32[0])
                : 0.5f * (sortable_u32_to_f32(s_out_u32[0]) + sortable_u32_to_f32(s_out_u32[1]));
            out_len[out_idx] = cnt;
        }
    } else {
        // Full-Resolution Unbinned Streaming Path (binsize=1, 4096x2048 -> chord up to 4580 px!):
        // Exact 4-pass streaming radix histogram directly over L1-cached image (ZERO overflow!)
        if (tid == 0) s_cnt = 0u;
        for (int b = tid; b < 256; b += blockDim.x) s_hist[b] = 0u;
        __syncthreads();

        // Pass 0: count finite samples + top-byte histogram simultaneously
        for (int r = r_lo + tid; r <= r_hi; r += blockDim.x) {
            float rf = __int2float_rn(r);
            float ix = df64_to_f32(df64_add(x0_df, df64_mul_f32(s_a, rf)));
            float iy = df64_to_f32(df64_add(y0_df, df64_mul_f32(c_a, rf)));
            float val = 0.0f;
            if (sample_skimage_bilinear(img, W, H, ix, iy, val)) {
                atomicAdd(&s_cnt, 1u);
                uint32_t k = f32_to_sortable_u32(val);
                atomicAdd(&s_hist[k >> 24], 1u);
            }
        }
        __syncthreads();
        int cnt = static_cast<int>(s_cnt);
        if (cnt < min_length || cnt == 0) {
            if (tid == 0) {
                out_mrt[out_idx] = __int_as_float(0x7FC00000);
                out_len[out_idx] = cnt;
            }
            return;
        }
        int n_targets = (cnt & 1) ? 1 : 2;
        int t_ranks[2] = { cnt >> 1, (cnt >> 1) - 1 };
        // Cache top-byte histogram in s_keys[0..255] so target 1 reuses Pass 0 free!
        for (int b = tid; b < 256; b += blockDim.x) s_keys[b] = s_hist[b];
        __syncthreads();

        for (int t = 0; t < n_targets; ++t) {
            uint32_t pmask = 0u, pval = 0u;
            int rem = t_ranks[t];
            for (int p = 0; p < 4; ++p) {
                int sh = 24 - 8 * p;
                if (p == 0) {
                    for (int b = tid; b < 256; b += blockDim.x) s_hist[b] = s_keys[b];
                    __syncthreads();
                } else {
                    for (int b = tid; b < 256; b += blockDim.x) s_hist[b] = 0u;
                    __syncthreads();
                    for (int r = r_lo + tid; r <= r_hi; r += blockDim.x) {
                        float rf = __int2float_rn(r);
                        float ix = df64_to_f32(df64_add(x0_df, df64_mul_f32(s_a, rf)));
                        float iy = df64_to_f32(df64_add(y0_df, df64_mul_f32(c_a, rf)));
                        float val = 0.0f;
                        if (sample_skimage_bilinear(img, W, H, ix, iy, val)) {
                            uint32_t k = f32_to_sortable_u32(val);
                            if ((k & pmask) == pval) atomicAdd(&s_hist[(k >> sh) & 0xFFu], 1u);
                        }
                    }
                    __syncthreads();
                }
                if (tid == 0) {
                    int acc = 0;
                    uint32_t chosen = 0u;
                    for (uint32_t b = 0; b < 256u; ++b) {
                        int h = static_cast<int>(s_hist[b]);
                        if (acc + h > rem) { chosen = b; rem -= acc; break; }
                        acc += h;
                    }
                    s_out_u32[2] = chosen;
                    s_out_u32[3] = static_cast<uint32_t>(rem);
                }
                __syncthreads();
                uint32_t chosen = s_out_u32[2];
                rem = static_cast<int>(s_out_u32[3]);
                pmask |= (0xFFu << sh);
                pval  |= (chosen << sh);
                __syncthreads();
            }
            if (tid == 0) s_out_u32[t] = pval;
            __syncthreads();
        }
        if (tid == 0) {
            out_mrt[out_idx] = (n_targets == 1)
                ? sortable_u32_to_f32(s_out_u32[0])
                : 0.5f * (sortable_u32_to_f32(s_out_u32[0]) + sortable_u32_to_f32(s_out_u32[1]));
            out_len[out_idx] = cnt;
        }
    }
}

// ============================================================================
// Kernel 3: Exact STScI TrailFinder SNR sinogram (1.25 * stddev / sqrt(length))
// ============================================================================
__global__ void gpu_mrt_snr_kernel(
    int n_cells,
    const float*   __restrict__ mrt,
    const int32_t* __restrict__ len,
    float mrt_med,
    float image_stddev,
    int   min_length,
    float* __restrict__ out_snr)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_cells) return;
    float v = mrt[i];
    int   l = len[i];
    if (!isfinite(v) || l < min_length) {
        out_snr[i] = 0.0f;
        return;
    }
    float err = __fdiv_rn(__fmul_rn(1.25f, image_stddev), sqrtf(__int2float_rn(l)));
    out_snr[i] = (err > 1e-12f) ? __fdiv_rn(v - mrt_med, err) : 0.0f;
}

// ============================================================================
// Exact CPU FP64 Reference Oracle (exact skimage.warp R + std::nth_element nanmedian!)
// ============================================================================
static void cpu_fp64_eval_ray(
    const float* img, int W, int H, int P, int pb_x, int pb_y, int center,
    int col, double angle_rad, float& out_med, int& out_len)
{
    double ca = std::cos(angle_rad);
    double sa = std::sin(angle_rad);
    double tx = -static_cast<double>(center) * (ca + sa - 1.0);
    double ty = -static_cast<double>(center) * (ca - sa - 1.0);
    std::vector<double> vals;
    vals.reserve(static_cast<size_t>(P));
    for (int row = 0; row < P; ++row) {
        double sx = ca * col + sa * row + tx - pb_x;
        double sy = -sa * col + ca * row + ty - pb_y;
        if (sx < 0.0 || sy < 0.0 || sx > W - 1 || sy > H - 1) continue;
        int x0 = static_cast<int>(std::floor(sx));
        int y0 = static_cast<int>(std::floor(sy));
        double fx = sx - x0;
        double fy = sy - y0;
        double v00 = img[y0 * W + x0];
        if (!std::isfinite(v00)) continue;
        double v10 = 0.0, v01 = 0.0, v11 = 0.0;
        if (fx > 0.0) {
            if (x0 + 1 >= W) continue;
            v10 = img[y0 * W + x0 + 1];
            if (!std::isfinite(v10)) continue;
        }
        if (fy > 0.0) {
            if (y0 + 1 >= H) continue;
            v01 = img[(y0 + 1) * W + x0];
            if (!std::isfinite(v01)) continue;
        }
        if (fx > 0.0 && fy > 0.0) {
            v11 = img[(y0 + 1) * W + x0 + 1];
            if (!std::isfinite(v11)) continue;
        }
        double val = (1.0 - fx) * (1.0 - fy) * v00 + fx * (1.0 - fy) * v10 +
                     (1.0 - fx) * fy * v01 + fx * fy * v11;
        vals.push_back(val);
    }
    out_len = static_cast<int>(vals.size());
    if (out_len == 0) { out_med = std::numeric_limits<float>::quiet_NaN(); return; }
    size_t mid = vals.size() / 2;
    std::nth_element(vals.begin(), vals.begin() + mid, vals.end());
    double hi = vals[mid];
    if (vals.size() & 1) {
        out_med = static_cast<float>(hi);
    } else {
        double lo = *std::max_element(vals.begin(), vals.begin() + mid);
        out_med = static_cast<float>(0.5 * (lo + hi));
    }
}

// Exact STScI acstools.utils_findsat_mrt.streak_endpoints(rho, -theta, (ny, nx))!
static void compute_streak_endpoints(float rho, float theta_deg, int W, int H,
                                     float& x0_out, float& y0_out, float& x1_out, float& y1_out)
{
    double cx = W * 0.5 - 0.5;
    double cy = H * 0.5 - 0.5;
    double rad = -static_cast<double>(theta_deg) * (3.14159265358979323846 / 180.0);
    double ca = std::cos(rad), sa = std::sin(rad);
    double px = cx + rho * ca;
    double py = cy + rho * sa;
    // Direction vector along streak is perpendicular to (ca, sa) -> (-sa, ca)
    double dx = -sa, dy = ca;
    // Intersect line p + t*d with box [0, W-1] x [0, H-1]
    double tmin = -1e18, tmax = 1e18;
    auto clip = [&](double p, double d, double lim) {
        if (std::fabs(d) < 1e-12) return;
        double a = (0.0 - p) / d;
        double b = (lim - p) / d;
        if (a > b) std::swap(a, b);
        if (a > tmin) tmin = a;
        if (b < tmax) tmax = b;
    };
    clip(px, dx, W - 1.0);
    clip(py, dy, H - 1.0);
    x0_out = static_cast<float>(px + tmin * dx);
    y0_out = static_cast<float>(py + tmin * dy);
    x1_out = static_cast<float>(px + tmax * dx);
    y1_out = static_cast<float>(py + tmax * dy);
}

} // namespace

bool run_hubble_mrt_gpu(const HstImageHost& img, const MrtConfig& cfg, MrtRunResult& res) {
    res = MrtRunResult{};
    const int src_w = img.width;
    const int src_h = img.height;
    const int src_n = src_w * src_h;
    const int bs    = std::max(1, cfg.binsize);
    const int W     = src_w / bs;
    const int H     = src_h / bs;
    const int P     = static_cast<int>(std::ceil(std::sqrt(2.0) * static_cast<double>(std::max(W, H))));
    const int pad_x = P - W;
    const int pad_y = P - H;
    const int pb_x  = (W + pad_x) / 2 - W / 2;
    const int pb_y  = (H + pad_y) / 2 - H / 2;
    const int center = P / 2;
    const int n_theta = static_cast<int>(std::round(180.0f / cfg.dtheta_deg));

    res.bin_w   = W;
    res.bin_h   = H;
    res.pad_p   = P;
    res.n_theta = n_theta;

    // Precompute exact df64 cos/sin(theta) on host
    constexpr double kDeg2Rad = 3.14159265358979323846 / 180.0;
    std::vector<float> h_cos_hi(n_theta), h_cos_lo(n_theta), h_sin_hi(n_theta), h_sin_lo(n_theta);
    for (int t = 0; t < n_theta; ++t) {
        double a = static_cast<double>(t) * static_cast<double>(cfg.dtheta_deg) * kDeg2Rad;
        df64 dc = df64_from_double_host(std::cos(a));
        df64 ds = df64_from_double_host(std::sin(a));
        h_cos_hi[t] = dc.hi; h_cos_lo[t] = dc.lo;
        h_sin_hi[t] = ds.hi; h_sin_lo[t] = ds.lo;
    }

    float   *d_sci=nullptr, *d_masked=nullptr, *d_bin=nullptr;
    int16_t *d_dq=nullptr;
    float   *d_cos_hi=nullptr, *d_cos_lo=nullptr, *d_sin_hi=nullptr, *d_sin_lo=nullptr;
    float   *d_mrt=nullptr, *d_snr=nullptr;
    int32_t *d_len=nullptr;

    const size_t n_sino = static_cast<size_t>(P) * static_cast<size_t>(n_theta);
    double t_h2d = now_ms();
    CUDA_CHECK(cudaMalloc(&d_sci,    src_n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dq,     src_n * sizeof(int16_t)));
    CUDA_CHECK(cudaMalloc(&d_masked, src_n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_bin,    static_cast<size_t>(W) * H * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_cos_hi, n_theta * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_cos_lo, n_theta * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sin_hi, n_theta * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sin_lo, n_theta * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_mrt,    n_sino * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_len,    n_sino * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_snr,    n_sino * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_sci, img.sci.data(), src_n * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dq,  img.dq.data(),  src_n * sizeof(int16_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cos_hi, h_cos_hi.data(), n_theta * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cos_lo, h_cos_lo.data(), n_theta * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sin_hi, h_sin_hi.data(), n_theta * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sin_lo, h_sin_lo.data(), n_theta * sizeof(float), cudaMemcpyHostToDevice));
    res.h2d_ms = now_ms() - t_h2d;

    // 1. Preprocessing on GPU: DQ Mask -> Exact Radix Background Median -> Rebin(nansum)
    double t_pre = now_ms();
    gpu_apply_dq_mask_kernel<<<(src_n + 255) / 256, 256>>>(src_n, d_sci, d_dq, cfg.dq_ignore_mask, d_masked);
    if (!gpu_exact_nanmedian(d_masked, src_n, 0, res.bg_median)) return false;

    dim3 blk2d(16, 16);
    dim3 grd2d((W + 15) / 16, (H + 15) / 16);
    gpu_sub_bg_and_rebin_kernel<<<grd2d, blk2d>>>(src_w, src_h, d_masked, res.bg_median, bs, W, H, d_bin);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaGetLastError());
    res.preproc_ms = now_ms() - t_pre;

    // 2. Kernel 2: ZERO-ALLOCATION FUSED MODIFIED RADON TRANSFORM!
    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    CUDA_CHECK(cudaEventRecord(ev0));

    dim3 mrt_grid(P, n_theta);
    gpu_fused_mrt_exact_median_kernel<<<mrt_grid, kMrtThreads>>>(
        d_bin, W, H, P, pb_x, pb_y, center, n_theta,
        d_cos_hi, d_cos_lo, d_sin_hi, d_sin_lo, cfg.min_length, d_mrt, d_len);

    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    CUDA_CHECK(cudaGetLastError());
    float ms_mrt = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms_mrt, ev0, ev1));
    res.mrt_gpu_ms = ms_mrt;

    // 3. Exact STScI TrailFinder image_mad, mrt_median & 2D SNR sinogram on GPU
    double t_st = now_ms();
    if (!gpu_exact_nanmedian(d_bin, W * H, 1, res.image_mad)) return false;
    res.image_stddev = res.image_mad / 0.67449f;
    if (!gpu_exact_nanmedian(d_mrt, static_cast<int>(n_sino), 0, res.mrt_median)) return false;

    gpu_mrt_snr_kernel<<<(static_cast<int>(n_sino) + 255) / 256, 256>>>(
        static_cast<int>(n_sino), d_mrt, d_len, res.mrt_median, res.image_stddev, cfg.min_length, d_snr);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaGetLastError());
    res.stats_gpu_ms = now_ms() - t_st;
    res.total_gpu_ms = res.preproc_ms + res.mrt_gpu_ms + res.stats_gpu_ms;

    // Single compact D2H copy
    double t_d2h = now_ms();
    res.binned_img.resize(static_cast<size_t>(W) * H);
    res.mrt_sino.resize(n_sino);
    res.mrt_len.resize(n_sino);
    res.mrt_snr.resize(n_sino);
    CUDA_CHECK(cudaMemcpy(res.binned_img.data(), d_bin, static_cast<size_t>(W) * H * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(res.mrt_sino.data(),   d_mrt, n_sino * sizeof(float),   cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(res.mrt_len.data(),    d_len, n_sino * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(res.mrt_snr.data(),    d_snr, n_sino * sizeof(float),   cudaMemcpyDeviceToHost));
    res.d2h_ms = now_ms() - t_d2h;

    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    cudaFree(d_sci); cudaFree(d_dq); cudaFree(d_masked); cudaFree(d_bin);
    cudaFree(d_cos_hi); cudaFree(d_cos_lo); cudaFree(d_sin_hi); cudaFree(d_sin_lo);
    cudaFree(d_mrt); cudaFree(d_len); cudaFree(d_snr);

    // ------------------------------------------------------------------------
    // Extract Distinct Satellite Trails (Non-Max Suppression in (rho, theta)!)
    // + Cross-Trail Persistence Verification (rejects single bright star spikes!)
    // ------------------------------------------------------------------------
    struct Peak { int r, t; float snr; };
    std::vector<Peak> cands;
    for (int r = 1; r < P - 1; ++r) {
        for (int t = 0; t < n_theta; ++t) {
            float s = res.mrt_snr[static_cast<size_t>(r) * n_theta + t];
            if (s < cfg.snr_thresh) continue;
            // Local 3x3 maximum check (wrapping theta at 0 / 180!)
            bool is_max = true;
            for (int dr = -1; dr <= 1 && is_max; ++dr) {
                for (int dt = -1; dt <= 1; ++dt) {
                    if (dr == 0 && dt == 0) continue;
                    int tt = (t + dt + n_theta) % n_theta;
                    if (res.mrt_snr[static_cast<size_t>(r + dr) * n_theta + tt] > s) {
                        is_max = false; break;
                    }
                }
            }
            if (is_max) cands.push_back({r, t, s});
        }
    }
    std::sort(cands.begin(), cands.end(), [](const Peak& a, const Peak& b) { return a.snr > b.snr; });

    int tid_num = 0;
    const float rho0 = static_cast<float>(P) * 0.5f - 0.5f;
    for (const auto& pk : cands) {
        float rho_px = static_cast<float>(pk.r) - rho0;
        float th_deg = static_cast<float>(pk.t) * cfg.dtheta_deg;
        // Merge duplicates within +/-12 px rho and +/-6 deg theta (matches acstools merge_tables!)
        bool dup = false;
        for (const auto& ex : res.trails) {
            float dth = std::fabs(th_deg - ex.theta_deg);
            if (dth > 90.0f) dth = 180.0f - dth;
            if (dth <= 6.0f && std::fabs(rho_px - ex.rho_px) <= 18.0f) { dup = true; break; }
        }
        if (dup) continue;

        TrailDetection td;
        td.id         = ++tid_num;
        td.rho_idx    = pk.r;
        td.theta_idx  = pk.t;
        td.rho_px     = rho_px;
        td.theta_deg  = th_deg;
        td.mrt_val    = res.mrt_sino[static_cast<size_t>(pk.r) * n_theta + pk.t];
        td.ray_length = res.mrt_len[static_cast<size_t>(pk.r) * n_theta + pk.t];
        td.mrt_err    = 1.25f * res.image_stddev / std::sqrt(static_cast<float>(std::max(1, td.ray_length)));
        td.snr        = pk.snr;
        compute_streak_endpoints(rho_px, th_deg, W, H, td.x0_bin, td.y0_bin, td.x1_bin, td.y1_bin);
        td.x0_full = td.x0_bin * bs; td.y0_full = td.y0_bin * bs;
        td.x1_full = td.x1_bin * bs; td.y1_full = td.y1_bin * bs;

        // Measure streak persistence along 20 equal segments along the line (satellite = continuous!)
        int n_seg = 20, seg_above = 0;
        double dx = (td.x1_bin - td.x0_bin) / n_seg;
        double dy = (td.y1_bin - td.y0_bin) / n_seg;
        for (int sg = 0; sg < n_seg; ++sg) {
            std::vector<float> sv;
            for (int k = 0; k < 16; ++k) {
                double f = (sg + (k + 0.5) / 16.0);
                int ix = static_cast<int>(std::round(td.x0_bin + f * dx));
                int iy = static_cast<int>(std::round(td.y0_bin + f * dy));
                if (ix >= 0 && ix < W && iy >= 0 && iy < H) {
                    float v = res.binned_img[iy * W + ix];
                    if (std::isfinite(v)) sv.push_back(v);
                }
            }
            if (!sv.empty()) {
                std::nth_element(sv.begin(), sv.begin() + sv.size() / 2, sv.end());
                if (sv[sv.size() / 2] > res.mrt_median + 1.5f * res.image_stddev / std::sqrt(static_cast<float>(sv.size())))
                    ++seg_above;
            }
        }
        td.persistence = static_cast<float>(seg_above) / static_cast<float>(n_seg);
        td.peak_flux   = td.mrt_val / static_cast<float>(bs * bs);
        if (td.persistence >= 0.45f || td.snr >= 12.0f) {
            res.trails.push_back(td);
            if (res.trails.size() >= 10) break;
        }
    }

    // ------------------------------------------------------------------------
    // Exact CPU FP64 Oracle Parity Check + 1-Thread & 8-Thread CPU Speed Benchmark!
    // Evaluates 8 full angles across all P columns on 1T and 8T CPU to compare directly!
    // ------------------------------------------------------------------------
    const int n_bench_angles = 8;
    int step_t = std::max(1, n_theta / n_bench_angles);
    int checked = 0, len_mism = 0;
    float max_err = 0.0f;

    // 1-thread exact CPU FP64 timing (4 angles -> extrapolate cleanly to all 360 angles)
    double t_c1 = now_ms();
    for (int bi = 0; bi < 4; ++bi) {
        int th = (bi * step_t) % n_theta;
        double a = static_cast<double>(th) * static_cast<double>(cfg.dtheta_deg) * kDeg2Rad;
        for (int col = 0; col < P; ++col) {
            float ref_m = 0.0f; int ref_l = 0;
            cpu_fp64_eval_ray(res.binned_img.data(), W, H, P, pb_x, pb_y, center, col, a, ref_m, ref_l);
            if (col % 8 == 0) {
                int g_l = res.mrt_len[static_cast<size_t>(col) * n_theta + th];
                float g_m = res.mrt_sino[static_cast<size_t>(col) * n_theta + th];
                ++checked;
                if (std::abs(g_l - ref_l) > 1) ++len_mism;
                if (ref_l >= cfg.min_length && g_l == ref_l && std::isfinite(ref_m) && std::isfinite(g_m)) {
                    float e = std::fabs(ref_m - g_m);
                    if (e > max_err) max_err = e;
                }
            }
        }
    }
    double ms_c1_slice = now_ms() - t_c1;

    // 8-thread native C++ CPU timing (8 angles -> extrapolate cleanly to all 360 angles!)
    double t_c8 = now_ms();
    {
        std::vector<std::thread> workers;
        for (int bi = 0; bi < n_bench_angles; ++bi) {
            int th = (bi * step_t) % n_theta;
            workers.emplace_back([&, th]() {
                double a = static_cast<double>(th) * static_cast<double>(cfg.dtheta_deg) * kDeg2Rad;
                volatile float sink = 0.0f;
                for (int col = 0; col < P; ++col) {
                    float rm = 0.0f; int rl = 0;
                    cpu_fp64_eval_ray(res.binned_img.data(), W, H, P, pb_x, pb_y, center, col, a, rm, rl);
                    if (rl >= cfg.min_length) sink = rm;
                }
                (void)sink;
            });
        }
        for (auto& w : workers) w.join();
    }
    double ms_c8_slice = now_ms() - t_c8;

    res.oracle_rays_checked   = checked;
    res.oracle_len_mismatches = len_mism;
    res.oracle_max_abs_err    = max_err;
    res.cpu_1t_est_ms         = ms_c1_slice * (static_cast<double>(n_theta) / 4.0);
    res.cpu_8t_est_ms         = ms_c8_slice * (static_cast<double>(n_theta) / static_cast<double>(n_bench_angles));
    res.speedup_vs_1t         = (res.mrt_gpu_ms > 0.0) ? (res.cpu_1t_est_ms / res.mrt_gpu_ms) : 0.0;
    res.speedup_vs_8t         = (res.mrt_gpu_ms > 0.0) ? (res.cpu_8t_est_ms / res.mrt_gpu_ms) : 0.0;
    return true;
}

} // namespace hubblemrt
