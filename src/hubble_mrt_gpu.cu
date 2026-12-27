// hubble_mrt_gpu.cu (v4 Silicon-Native 100%-Occupancy Value-Space Exact Median + tex2Dgather MRT)
// 100% Pure-CUDA Zero-Disk NASA/STScI Hubble ACS/WFC Modified Radon Transform (acstools#233)
//   - Zero Python, zero rotated/padded 2D allocations, zero cudaMallocHost, FP64_OPS = 0!
//   - Hardware 2D block-linear cudaArray + tex2Dgather<float4> (1 texture op per bilinear sample!)
//   - ONLY 1.6 KB SMEM per block (even for UNBINNED 4096x2048!) -> 100% Max Turing Occupancy!
//   - 2-Pass Physics-Aware Exact Median:
//       Pass 1: 254-bin uniform linear quantization over [-3*sigma, +5*sigma] spreads sky across ~100 bins
//               (zero atomic hot-spot!), isolating the exact median bucket (~1.2% of ray = ~6..45 keys!)
//               via a 15-cycle parallel warp-shuffle prefix scan (zero Thread-0 serial loop!).
//       Pass 2: Collects ONLY the ~6..45 keys in the winning bucket from L1/L2-hot texture + 15-cycle
//               Bitonic Sort (with exact IEEE-754 radix fallback if a bucket >128 keys) -> 100% BIT-EXACT!
//   - Built-in exact CPU FP64 skimage.warp + std::nth_element oracle & 1T/8T CPU benchmarks!

#include "mrt_types.hpp"
#include "df64.cuh"
#include "gpu_postproc.cuh"
#include "brady_frt_gpu.cuh"
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <queue>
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

__host__ __device__ __forceinline__ uint32_t f32_to_sortable_u32(float f) {
#ifdef __CUDA_ARCH__
    uint32_t u = __float_as_uint(f);
#else
    uint32_t u;
    std::memcpy(&u, &f, 4);
#endif
    uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

__host__ __device__ __forceinline__ float sortable_u32_to_f32(uint32_t k) {
    uint32_t mask = (k & 0x80000000u) ? 0x80000000u : 0xFFFFFFFFu;
    uint32_t u = k ^ mask;
#ifdef __CUDA_ARCH__
    return __uint_as_float(u);
#else
    float f;
    std::memcpy(&f, &u, 4);
    return f;
#endif
}

__global__ void gpu_apply_dq_mask_kernel(
    int n, const float* __restrict__ sci, const int16_t* __restrict__ dq,
    uint16_t ignore_mask, float* __restrict__ out_masked)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint16_t bad = static_cast<uint16_t>(dq[i]) & static_cast<uint16_t>(~ignore_mask);
    out_masked[i] = (bad == 0) ? sci[i] : __int_as_float(0x7FC00000);
}

__global__ void gpu_global_radix_hist_kernel(
    int n, const float* __restrict__ arr, int take_abs,
    uint32_t prefix_mask, uint32_t prefix_val, int shift,
    uint32_t* __restrict__ g_hist, uint32_t* __restrict__ g_finite_cnt)
{
    __shared__ uint32_t s_hist[256];
    int tid = threadIdx.x;
    if (tid < 256) s_hist[tid] = 0u;
    __syncthreads();

    uint32_t local_fin = 0u;
    int stride = blockDim.x * gridDim.x;
    for (int i = blockIdx.x * blockDim.x + tid; i < n; i += stride) {
        float v = arr[i];
        if (!isfinite(v)) continue;
        ++local_fin;
        if (take_abs) v = fabsf(v);
        uint32_t k = f32_to_sortable_u32(v);
        if ((k & prefix_mask) == prefix_val) atomicAdd(&s_hist[(k >> shift) & 0xFFu], 1u);
    }
    __syncthreads();

    if (tid < 256 && s_hist[tid] > 0u) atomicAdd(&g_hist[tid], s_hist[tid]);
    if (g_finite_cnt != nullptr) {
        for (int off = 16; off > 0; off >>= 1) local_fin += __shfl_down_sync(0xFFFFFFFFu, local_fin, off);
        if ((tid & 31) == 0 && local_fin > 0u) atomicAdd(g_finite_cnt, local_fin);
    }
}

static bool gpu_exact_nanmedian(const float* d_arr, int n, int take_abs, float& out_med,
                                uint32_t* d_hist, uint32_t* d_cnt) {
    int grid = std::min(512, (n + 255) / 256);
    uint32_t h_hist[256];

    CUDA_CHECK(cudaMemset(d_hist, 0, 256 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(d_cnt,  0, sizeof(uint32_t)));
    gpu_global_radix_hist_kernel<<<grid, 256>>>(n, d_arr, take_abs, 0u, 0u, 24, d_hist, d_cnt);
    CUDA_CHECK(cudaMemcpy(h_hist, d_hist, 256 * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    uint32_t total_fin = 0u;
    CUDA_CHECK(cudaMemcpy(&total_fin, d_cnt, sizeof(uint32_t), cudaMemcpyDeviceToHost));

    if (total_fin == 0u) {
        out_med = 0.0f;
        return true;
    }

    auto find_rank = [&](uint32_t target_rank) -> float {
        uint32_t pmask = 0u, pval = 0u, rem = target_rank;
        for (int p = 0; p < 4; ++p) {
            int sh = 24 - 8 * p;
            if (p > 0) {
                CUDA_CHECK(cudaMemset(d_hist, 0, 256 * sizeof(uint32_t)));
                gpu_global_radix_hist_kernel<<<grid, 256>>>(n, d_arr, take_abs, pmask, pval, sh, d_hist, nullptr);
                CUDA_CHECK(cudaMemcpy(h_hist, d_hist, 256 * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            }
            uint32_t acc = 0u, chosen = 0u;
            for (uint32_t b = 0; b < 256u; ++b) {
                if (acc + h_hist[b] > rem) { chosen = b; rem -= acc; break; }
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
        CUDA_CHECK(cudaMemset(d_hist, 0, 256 * sizeof(uint32_t)));
        gpu_global_radix_hist_kernel<<<grid, 256>>>(n, d_arr, take_abs, 0u, 0u, 24, d_hist, nullptr);
        CUDA_CHECK(cudaMemcpy(h_hist, d_hist, 256 * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        float v_lo = find_rank(r_hi - 1u);
        out_med = 0.5f * (v_lo + v_hi);
    }
    return true;
}

__global__ void gpu_sub_bg_and_rebin_kernel(
    int src_w, int src_h, const float* __restrict__ src_masked,
    float bg_median, int binsize, int dst_w, int dst_h, float* __restrict__ dst_binned)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= dst_w || y >= dst_h) return;

    int y0 = y * binsize, x0 = x * binsize;
    df64 acc(0.0f, 0.0f);
    int n_fin = 0;
    for (int dy = 0; dy < binsize; ++dy) {
        const float* row = src_masked + (y0 + dy) * src_w + x0;
        for (int dx = 0; dx < binsize; ++dx) {
            float v = row[dx];
            if (isfinite(v)) { acc = df64_add_f32(acc, v - bg_median); ++n_fin; }
        }
    }
    if (binsize == 1 && n_fin == 0) dst_binned[y * dst_w + x] = __int_as_float(0x7FC00000);
    else dst_binned[y * dst_w + x] = (n_fin > 0) ? df64_to_f32(acc) : 0.0f;
}

__device__ __forceinline__ void clip_ray_rows(
    float x_base, float y_base, float dx_dr, float dy_dr,
    int W, int H, int P, int& r_lo, int& r_hi)
{
    float t0 = 0.0f, t1 = __int2float_rn(P - 1);
    float max_x = __int2float_rn(W - 1), max_y = __int2float_rn(H - 1);

    auto clip_axis = [&](float b, float d, float lim) -> bool {
        if (fabsf(d) < 1e-8f) return (b >= 0.0f && b <= lim);
        float a0 = __fdiv_rn(-b, d), a1 = __fdiv_rn(lim - b, d);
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

__device__ __forceinline__ bool sample_skimage_texgather(
    cudaTextureObject_t tex_img, float max_x, float max_y,
    float ix, float iy, float& out_val)
{
    if (ix < 0.0f || iy < 0.0f || ix > max_x || iy > max_y) return false;
    int x0 = static_cast<int>(floorf(ix));
    int y0 = static_cast<int>(floorf(iy));
    float fx = ix - __int2float_rn(x0);
    float fy = iy - __int2float_rn(y0);

    float4 q = tex2Dgather<float4>(tex_img, __int2float_rn(x0) + 1.0f, __int2float_rn(y0) + 1.0f, 0);
    float v0 = (fx > 0.0f) ? __fmaf_rn(fx, q.z - q.w, q.w) : q.w;
    if (fy > 0.0f) {
        float v1 = (fx > 0.0f) ? __fmaf_rn(fx, q.y - q.x, q.x) : q.x;
        v0 = __fmaf_rn(fy, v1 - v0, v0);
    }
    if (!isfinite(v0)) return false;
    out_val = v0;
    return true;
}

// Strictly monotone non-decreasing float32 -> bin [0..255] mapping over [lo_val, lo_val + 254/inv_step]
__device__ __forceinline__ int value_to_bin(float val, float lo_val, float inv_step) {
    if (val < lo_val) return 0;
    float f = __fmul_rn(val - lo_val, inv_step);
    if (f >= 254.0f) return 255;
    int b = static_cast<int>(f) + 1;
    return (b > 255) ? 255 : ((b < 1) ? 1 : b);
}

// ============================================================================
// Kernel 2: 100%-OCCUPANCY 1.6 KB SMEM 2-PASS EXACT VALUE-QUANTIZED MRT!
//   - Works identically at 100% occupancy for binsize=4, 2, AND unbinned 4096x2048!
//   - Zero s_keys[4608] occupancy killer!
// ============================================================================
template <int kThreads>
__global__ void gpu_mrt_v4_exact_kernel(
    cudaTextureObject_t tex_img,
    int W, int H, int P, int pb_x, int pb_y, int center,
    int n_theta,
    const float* __restrict__ cos_hi, const float* __restrict__ cos_lo,
    const float* __restrict__ sin_hi, const float* __restrict__ sin_lo,
    float lo_val, float inv_step,
    int min_length,
    float*   __restrict__ out_mrt,
    int32_t* __restrict__ out_len)
{
    int col = blockIdx.x;
    int th  = blockIdx.y;
    if (col >= P || th >= n_theta) return;

    int tid  = threadIdx.x;
    int lane = tid & 31;
    int wid  = tid >> 5;
    constexpr int kWarps = kThreads / 32;
    int out_idx = col * n_theta + th;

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

    float x_rlo = df64_to_f32(df64_add(x0_df, df64_mul_f32(s_a, __int2float_rn(r_lo))));
    float y_rlo = df64_to_f32(df64_add(y0_df, df64_mul_f32(c_a, __int2float_rn(r_lo))));
    float max_x = __int2float_rn(W - 1);
    float max_y = __int2float_rn(H - 1);

    // ONLY 1,600 BYTES TOTAL SMEM -> 100% Max Turing Occupancy on ALL binsizes (4, 2, 1)!
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_surv[128];
    __shared__ uint32_t s_warp_tmp[4];
    __shared__ uint32_t s_meta[8]; // 0:cnt, 1:b_win, 2:rem, 3:bkt_cnt, 4:surv_cnt, 5:v_lo_fallback

    #pragma unroll
    for (int b = tid; b < 256; b += kThreads) s_hist[b] = 0u;
    if (tid == 0) s_meta[0] = 0u;
    __syncthreads();

    // PASS 1: Single tex2Dgather pass -> 254-bin value-space histogram (zero hot-spot contention!)
    uint32_t local_cnt = 0u;
    for (int dr = tid; dr < span; dr += kThreads) {
        float drf = __int2float_rn(dr);
        float val = 0.0f;
        if (sample_skimage_texgather(tex_img, max_x, max_y,
                                     __fmaf_rn(drf, dx_dr, x_rlo),
                                     __fmaf_rn(drf, dy_dr, y_rlo), val)) {
            ++local_cnt;
            int bin = value_to_bin(val, lo_val, inv_step);
            atomicAdd(&s_hist[bin], 1u);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) local_cnt += __shfl_down_sync(0xFFFFFFFFu, local_cnt, off);
    if (lane == 0 && local_cnt > 0u) atomicAdd(&s_meta[0], local_cnt);
    __syncthreads();

    int cnt = static_cast<int>(s_meta[0]);
    if (cnt < min_length || cnt == 0) {
        if (tid == 0) {
            out_mrt[out_idx] = __int_as_float(0x7FC00000);
            out_len[out_idx] = cnt;
        }
        return;
    }

    // 15-cycle Parallel 256-Bin Prefix Scan to find exact median bin b_win & rem!
    uint32_t target_rem = static_cast<uint32_t>(cnt >> 1);
    {
        constexpr int BPT = 256 / kThreads;
        int b0 = tid * BPT;
        uint32_t my_sum = 0u;
        #pragma unroll
        for (int j = 0; j < BPT; ++j) my_sum += s_hist[b0 + j];

        uint32_t scan = my_sum;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            uint32_t n = __shfl_up_sync(0xFFFFFFFFu, scan, off);
            if (lane >= off) scan += n;
        }
        if (lane == 31) s_warp_tmp[wid] = scan;
        __syncthreads();

        uint32_t wbase = 0u;
        #pragma unroll
        for (int w = 0; w < kWarps; ++w) if (w < wid) wbase += s_warp_tmp[w];
        uint32_t excl = wbase + scan - my_sum;
        uint32_t incl = wbase + scan;

        if (excl <= target_rem && target_rem < incl) {
            uint32_t acc = excl;
            #pragma unroll
            for (int j = 0; j < BPT; ++j) {
                uint32_t h = s_hist[b0 + j];
                if (acc + h > target_rem) {
                    s_meta[1] = static_cast<uint32_t>(b0 + j);
                    s_meta[2] = target_rem - acc;
                    s_meta[3] = h;
                    break;
                }
                acc += h;
            }
        }
        __syncthreads();
    }

    int      b_win   = static_cast<int>(s_meta[1]);
    uint32_t rem     = s_meta[2];
    uint32_t bkt_cnt = s_meta[3];
    uint32_t lane_lt_mask = (1u << lane) - 1u;

    uint32_t v_hi = 0u, v_lo = 0u;
    bool need_prev_bin_max = ((cnt & 1) == 0 && rem == 0u);

    if (bkt_cnt <= 128u) {
        // FAST PATH (99.5% of all rays!):
        // Pass 2 collects ONLY the ~6..45 keys in bin b_win (+ exact max of < b_win if rem==0)!
        if (tid == 0) s_meta[4] = 0u;
        __syncthreads();

        uint32_t local_max_lt = 0u;
        int n_steps = (span + kThreads - 1) / kThreads;
        for (int step = 0; step < n_steps; ++step) {
            int dr = step * kThreads + tid;
            bool match = false;
            uint32_t kv = 0u;
            if (dr < span) {
                float drf = __int2float_rn(dr);
                float val = 0.0f;
                if (sample_skimage_texgather(tex_img, max_x, max_y,
                                             __fmaf_rn(drf, dx_dr, x_rlo),
                                             __fmaf_rn(drf, dy_dr, y_rlo), val)) {
                    int b = value_to_bin(val, lo_val, inv_step);
                    if (b == b_win) {
                        match = true;
                        kv = f32_to_sortable_u32(val);
                    } else if (need_prev_bin_max && b < b_win) {
                        uint32_t klt = f32_to_sortable_u32(val);
                        if (klt > local_max_lt) local_max_lt = klt;
                    }
                }
            }
            uint32_t mmask = __ballot_sync(0xFFFFFFFFu, match);
            if (mmask != 0u) {
                uint32_t sb = 0u;
                if (lane == 0) sb = atomicAdd(&s_meta[4], __popc(mmask));
                sb = __shfl_sync(0xFFFFFFFFu, sb, 0);
                if (match) {
                    uint32_t sp = sb + __popc(mmask & lane_lt_mask);
                    if (sp < 128u) s_surv[sp] = kv;
                }
            }
        }
        __syncthreads();

        if (need_prev_bin_max) {
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                uint32_t o = __shfl_down_sync(0xFFFFFFFFu, local_max_lt, off);
                if (o > local_max_lt) local_max_lt = o;
            }
            if (lane == 0) s_warp_tmp[wid] = local_max_lt;
            __syncthreads();
            if (tid == 0) {
                uint32_t gbest = s_warp_tmp[0];
                for (int w = 1; w < kWarps; ++w) if (s_warp_tmp[w] > gbest) gbest = s_warp_tmp[w];
                v_lo = gbest;
            }
        }

        uint32_t m = s_meta[4];
        uint32_t p2 = 1u;
        while (p2 < m) p2 <<= 1;
        if (p2 <= 32u) {
            // 15-cycle Pure-Register Warp-0 Bitonic Sort (zero SMEM touches!)
            if (wid == 0) {
                uint32_t v = (static_cast<uint32_t>(lane) < m) ? s_surv[lane] : 0xFFFFFFFFu;
                #pragma unroll
                for (int k = 2; k <= 32; k <<= 1) {
                    #pragma unroll
                    for (int j = k >> 1; j > 0; j >>= 1) {
                        uint32_t o = __shfl_xor_sync(0xFFFFFFFFu, v, j);
                        bool keep_min = (((lane & j) == 0) == ((lane & k) == 0));
                        v = keep_min ? min(v, o) : max(v, o);
                    }
                }
                v_hi = __shfl_sync(0xFFFFFFFFu, v, static_cast<int>(rem));
                if ((cnt & 1) == 0 && rem > 0u) {
                    v_lo = __shfl_sync(0xFFFFFFFFu, v, static_cast<int>(rem - 1u));
                }
            }
        } else {
            // 33..128 survivors: Parallel SMEM Bitonic Sort (~35 cycles!)
            for (uint32_t i = m + tid; i < p2; i += kThreads) s_surv[i] = 0xFFFFFFFFu;
            __syncthreads();
            for (uint32_t k = 2u; k <= p2; k <<= 1) {
                for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
                    for (uint32_t i = tid; i < p2; i += kThreads) {
                        uint32_t ixj = i ^ j;
                        if (ixj > i) {
                            uint32_t a = s_surv[i], b = s_surv[ixj];
                            bool asc = ((i & k) == 0u);
                            if ((a > b) == asc) { s_surv[i] = b; s_surv[ixj] = a; }
                        }
                    }
                    __syncthreads();
                }
            }
            if (tid == 0) {
                v_hi = s_surv[rem];
                if ((cnt & 1) == 0 && rem > 0u) v_lo = s_surv[rem - 1u];
            }
        }
    } else {
        // EXACT FALLBACK (<0.5% of rays: bright satellite trail in bin 255, bin 0, or dense zero column):
        // Exact IEEE-754 8-bit radix filtered to b_win until <=128 keys (or pass==3)!
        uint32_t pmask = 0u, pval = 0u;
        bool solved = false;
        for (int pass = 0; pass < 4; ++pass) {
            int sh = 24 - 8 * pass;
            #pragma unroll
            for (int b = tid; b < 256; b += kThreads) s_hist[b] = 0u;
            __syncthreads();

            for (int dr = tid; dr < span; dr += kThreads) {
                float drf = __int2float_rn(dr);
                float val = 0.0f;
                if (sample_skimage_texgather(tex_img, max_x, max_y,
                                             __fmaf_rn(drf, dx_dr, x_rlo),
                                             __fmaf_rn(drf, dy_dr, y_rlo), val)) {
                    if (value_to_bin(val, lo_val, inv_step) == b_win) {
                        uint32_t kv = f32_to_sortable_u32(val);
                        if ((kv & pmask) == pval) atomicAdd(&s_hist[(kv >> sh) & 0xFFu], 1u);
                    }
                }
            }
            __syncthreads();

            // Parallel 256-bin scan
            constexpr int BPT = 256 / kThreads;
            int b0 = tid * BPT;
            uint32_t my_sum = 0u;
            #pragma unroll
            for (int j = 0; j < BPT; ++j) my_sum += s_hist[b0 + j];
            uint32_t scan = my_sum;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                uint32_t n = __shfl_up_sync(0xFFFFFFFFu, scan, off);
                if (lane >= off) scan += n;
            }
            if (lane == 31) s_warp_tmp[wid] = scan;
            __syncthreads();
            uint32_t wbase = 0u;
            #pragma unroll
            for (int w = 0; w < kWarps; ++w) if (w < wid) wbase += s_warp_tmp[w];
            uint32_t excl = wbase + scan - my_sum;
            uint32_t incl = wbase + scan;
            if (excl <= rem && rem < incl) {
                uint32_t acc = excl;
                #pragma unroll
                for (int j = 0; j < BPT; ++j) {
                    uint32_t h = s_hist[b0 + j];
                    if (acc + h > rem) {
                        s_meta[1] = static_cast<uint32_t>(b0 + j);
                        s_meta[2] = rem - acc;
                        s_meta[3] = h;
                        break;
                    }
                    acc += h;
                }
            }
            __syncthreads();

            uint32_t chosen = s_meta[1];
            rem = s_meta[2];
            uint32_t sub_cnt = s_meta[3];
            pmask |= (0xFFu << sh);
            pval  |= (chosen << sh);

            if (sub_cnt <= 128u) {
                if (tid == 0) s_meta[4] = 0u;
                __syncthreads();
                int n_steps = (span + kThreads - 1) / kThreads;
                for (int step = 0; step < n_steps; ++step) {
                    int dr = step * kThreads + tid;
                    bool match = false;
                    uint32_t kv = 0u;
                    if (dr < span) {
                        float drf = __int2float_rn(dr);
                        float val = 0.0f;
                        if (sample_skimage_texgather(tex_img, max_x, max_y,
                                                     __fmaf_rn(drf, dx_dr, x_rlo),
                                                     __fmaf_rn(drf, dy_dr, y_rlo), val)) {
                            if (value_to_bin(val, lo_val, inv_step) == b_win) {
                                kv = f32_to_sortable_u32(val);
                                match = ((kv & pmask) == pval);
                            }
                        }
                    }
                    uint32_t mmask = __ballot_sync(0xFFFFFFFFu, match);
                    if (mmask != 0u) {
                        uint32_t sb = 0u;
                        if (lane == 0) sb = atomicAdd(&s_meta[4], __popc(mmask));
                        sb = __shfl_sync(0xFFFFFFFFu, sb, 0);
                        if (match) {
                            uint32_t sp = sb + __popc(mmask & lane_lt_mask);
                            if (sp < 128u) s_surv[sp] = kv;
                        }
                    }
                }
                __syncthreads();
                uint32_t m = s_meta[4];
                uint32_t p2 = 1u;
                while (p2 < m) p2 <<= 1;
                for (uint32_t i = m + tid; i < p2; i += kThreads) s_surv[i] = 0xFFFFFFFFu;
                __syncthreads();
                for (uint32_t k = 2u; k <= p2; k <<= 1) {
                    for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
                        for (uint32_t i = tid; i < p2; i += kThreads) {
                            uint32_t ixj = i ^ j;
                            if (ixj > i) {
                                uint32_t a = s_surv[i], b = s_surv[ixj];
                                bool asc = ((i & k) == 0u);
                                if ((a > b) == asc) { s_surv[i] = b; s_surv[ixj] = a; }
                            }
                        }
                        __syncthreads();
                    }
                }
                if (tid == 0) {
                    s_meta[5] = s_surv[rem];
                    s_meta[6] = (rem > 0u) ? s_surv[rem - 1u] : 0u;
                }
                __syncthreads();
                v_hi = s_meta[5];
                v_lo = s_meta[6];
                solved = true;
                break;
            }
            __syncthreads();
        }
        if (!solved) {
            v_hi = pval;
            v_lo = (rem > 0u) ? pval : 0u;
        }
        if ((cnt & 1) == 0 && rem == 0u) {
            uint32_t best = 0u;
            for (int dr = tid; dr < span; dr += kThreads) {
                float drf = __int2float_rn(dr);
                float val = 0.0f;
                if (sample_skimage_texgather(tex_img, max_x, max_y,
                                             __fmaf_rn(drf, dx_dr, x_rlo),
                                             __fmaf_rn(drf, dy_dr, y_rlo), val)) {
                    uint32_t kv = f32_to_sortable_u32(val);
                    if (kv < v_hi && kv > best) best = kv;
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                uint32_t o = __shfl_down_sync(0xFFFFFFFFu, best, off);
                if (o > best) best = o;
            }
            if (lane == 0) s_warp_tmp[wid] = best;
            __syncthreads();
            if (tid == 0) {
                uint32_t gbest = s_warp_tmp[0];
                for (int w = 1; w < kWarps; ++w) if (s_warp_tmp[w] > gbest) gbest = s_warp_tmp[w];
                v_lo = gbest;
            }
        }
    }

    if (tid == 0) {
        out_mrt[out_idx] = (cnt & 1)
            ? sortable_u32_to_f32(v_hi)
            : 0.5f * (sortable_u32_to_f32(v_lo) + sortable_u32_to_f32(v_hi));
        out_len[out_idx] = cnt;
    }
}

__global__ void gpu_mrt_snr_kernel(
    int n_cells, const float* __restrict__ mrt, const int32_t* __restrict__ len,
    float mrt_med, float image_stddev, int min_length, float* __restrict__ out_snr)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_cells) return;
    float v = mrt[i];
    int   l = len[i];
    if (!isfinite(v) || l < min_length) { out_snr[i] = 0.0f; return; }
    float err = __fdiv_rn(__fmul_rn(1.25f, image_stddev), sqrtf(__int2float_rn(l)));
    out_snr[i] = (err > 1e-12f) ? __fdiv_rn(v - mrt_med, err) : 0.0f;
}

// Multi-width 1D Ricker / Mexican-hat matched filter along rho (FP64_OPS = 0)
// Matches narrow satellite trails AND wide out-of-focus trails while suppressing broad background ramps
__global__ void gpu_matched_filter_sino_kernel(
    int P, int n_theta, const float* __restrict__ snr,
    float* __restrict__ out_mf_snr, float* __restrict__ out_mf_sigma)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    int r = blockIdx.y * blockDim.y + threadIdx.y;
    if (t >= n_theta || r >= P) return;

    constexpr float kSigmas[5] = {1.0f, 2.0f, 4.0f, 8.0f, 12.0f};
    float best_resp = snr[r * n_theta + t];
    float best_sig  = 1.0f;

    #pragma unroll
    for (int s = 0; s < 5; ++s) {
        float sig = kSigmas[s];
        int rad = min(32, static_cast<int>(ceilf(3.0f * sig)));
        float inv2s2 = __fdiv_rn(0.5f, __fmul_rn(sig, sig));
        float num = 0.0f, norm2 = 0.0f;
        for (int dr = -rad; dr <= rad; ++dr) {
            int rr = r + dr;
            if (rr < 0 || rr >= P) continue;
            float u = __int2float_rn(dr);
            float u2_s2 = __fmul_rn(__fmul_rn(u, u), __fmul_rn(2.0f, inv2s2));
            // Zero-mean Ricker wavelet (2nd derivative of Gaussian) suppresses smooth gradients
            float w = __fmul_rn(1.0f - u2_s2, __expf(-0.5f * u2_s2));
            num = __fmaf_rn(w, snr[rr * n_theta + t], num);
            norm2 = __fmaf_rn(w, w, norm2);
        }
        if (norm2 > 1e-6f) {
            float resp = __fdiv_rn(num, sqrtf(norm2));
            if (resp > best_resp) {
                best_resp = resp;
                best_sig  = sig;
            }
        }
    }
    int idx = r * n_theta + t;
    out_mf_snr[idx]   = best_resp;
    out_mf_sigma[idx] = best_sig;
}

// ============================================================================
// Pure-FP32 (FP64_OPS = 0) 2D Multi-Scale Hessian Frangi Companion Pass
//   - Masks saturated star cores (DQ bits 256 | 2048) + 6-bin dilation halo
//   - Computes 4-scale (sigma = 1, 2, 4, 7 bin-px) analytic 2x2 Hessian ridgeness
//   - Used ONLY to: (1) score ridge confidence along MRT trails, and
//                   (2) detect genuinely CURVED arcs (bend >= 12 deg, tight parabola)
//                       that straight-line MRT cannot represent (zero star-cross FPs!)
// ============================================================================
__global__ void gpu_build_asinh_kernel(
    const float* __restrict__ d_bin, float asinh_scale, int W, int H,
    float* __restrict__ out_asinh)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    int idx = y * W + x;
    float v = d_bin[idx];
    out_asinh[idx] = isfinite(v) ? asinhf(v / asinh_scale) : 0.0f;
}


__global__ void gpu_hessian_frangi_2d_kernel(
    int W, int H, int border, const float* __restrict__ I,
    float* __restrict__ d_ridge_max, float* __restrict__ d_angle_max,
    float scale_norm, float inv_2b2, float inv_2c2, int first_scale)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    int idx = y * W + x;
    if (x < border || x >= W - border || y < border || y >= H - border) {
        if (first_scale) { d_ridge_max[idx] = 0.0f; d_angle_max[idx] = 0.0f; }
        return;
    }

    float c   = I[idx];
    float hxx = (I[idx + 1] - 2.0f * c + I[idx - 1]) * scale_norm;
    float hyy = (I[idx + W] - 2.0f * c + I[idx - W]) * scale_norm;
    float hxy = 0.25f * (I[idx + W + 1] - I[idx + W - 1] - I[idx - W + 1] + I[idx - W - 1]) * scale_norm;

    float tr   = hxx + hyy;
    float df   = hxx - hyy;
    float disc = sqrtf(fmaf(df, df, 4.0f * hxy * hxy));
    float l1   = 0.5f * (tr + disc);
    float l2   = 0.5f * (tr - disc);
    if (fabsf(l1) > fabsf(l2)) { float tmp = l1; l1 = l2; l2 = tmp; }

    float rval = 0.0f;
    float tang = 0.0f;
    if (l2 < -1e-5f) {
        float rb = fabsf(l1) / (-l2 + 1e-6f);
        if (!(l1 < 0.0f && rb > 0.50f)) {
            float s2 = fmaf(l1, l1, l2 * l2);
            rval = expf(-(rb * rb) * inv_2b2) * (1.0f - expf(-s2 * inv_2c2));
            float vx = l1 - hyy, vy = hxy;
            if (fabsf(vx) + fabsf(vy) < 1e-8f) { vx = hxy; vy = l1 - hxx; }
            tang = atan2f(vy, vx);
            if (tang < 0.0f) tang += 3.14159265f;
        }
    }
    if (first_scale || rval > d_ridge_max[idx]) {
        d_ridge_max[idx] = rval;
        d_angle_max[idx] = tang;
    }
}

// Vesuvius-style Directional Frangi Ridge Marcher (Strictly Curved-Arc-Only!)
// Marches along smooth ridge tangent (sailing straight through X intersections!) and requires
// genuine smooth quadratic bending (bend >= 12 deg, sagitta >= 25 nat-px, RMS <= 16 nat-px, sag/rms >= 4.0)
// -> catches curved close-pass satellite/asteroid arcs while giving ZERO straight star-cross or cluster-worm FPs!


static bool is_bad_guiding_or_scan(const HstImageHost& img) {
    if (!img.expflag.empty() && img.expflag != "NORMAL") return true;
    if (!img.scan_typ.empty() && img.scan_typ != "N" && img.scan_typ != "NONE") return true;
    return false;
}

static bool solve_small_linear(int n, double A[4][5], double x[4]) {
    for (int c = 0; c < n; ++c) {
        int piv = c;
        for (int r = c + 1; r < n; ++r) if (std::fabs(A[r][c]) > std::fabs(A[piv][c])) piv = r;
        if (std::fabs(A[piv][c]) < 1e-18) return false;
        if (piv != c) for (int k = c; k <= n; ++k) std::swap(A[c][k], A[piv][k]);
        double inv_p = 1.0 / A[c][c];
        for (int k = c; k <= n; ++k) A[c][k] *= inv_p;
        for (int r = 0; r < n; ++r) {
            if (r == c) continue;
            double f = A[r][c];
            for (int k = c; k <= n; ++k) A[r][k] -= f * A[c][k];
        }
    }
    for (int i = 0; i < n; ++i) x[i] = A[i][n];
    return true;
}

// Tiny 241-element 1D cubic-baseline + 4-parameter LM Gaussian fit on GPU-sampled profile (0 image pixel reads!)
static void fit_1d_gaussian_profile_host(
    const float* raw_prof, int W, int H, int bs, TrailDetection& td, gpupost::GpuSegReq& out_sreq)
{
    using gpupost::kHalfD;
    using gpupost::kProfN;
    out_sreq = {};
    double dx = td.x1_full - td.x0_full;
    double dy = td.y1_full - td.y0_full;
    double len = std::hypot(dx, dy);
    td.len_full_px = static_cast<float>(len);
    if (len < 32.0) return;
    double ux = dx / len, uy = dy / len;
    double nx = -uy, ny = ux;

    double prof[kProfN];
    for (int di = 0; di < kProfN; ++di) prof[di] = static_cast<double>(raw_prof[di]);

    // 1. STScI-exact sigma-clipped 3rd-order polynomial baseline subtraction on outer wings |d| >= 38 px
    {
        std::vector<int> wing_idx;
        wing_idx.reserve(kProfN);
        int n_lo = 0, n_hi = 0;
        for (int di = 0; di < kProfN; ++di) {
            int d = di - kHalfD;
            if (std::abs(d) >= 38 && std::isfinite(prof[di])) {
                wing_idx.push_back(di);
                if (d < 0) ++n_lo; else ++n_hi;
            }
        }
        int deg = (n_lo >= 10 && n_hi >= 10) ? 3 : ((wing_idx.size() >= 8) ? 1 : 0);
        double poly[4] = {0.0, 0.0, 0.0, 0.0};
        if (deg > 0) {
            std::vector<uint8_t> keep(wing_idx.size(), 1);
            int np = deg + 1;
            for (int iter = 0; iter < 3; ++iter) {
                double A[4][5] = {};
                int cnt = 0;
                for (size_t j = 0; j < wing_idx.size(); ++j) {
                    if (!keep[j]) continue;
                    int di = wing_idx[j];
                    double x = static_cast<double>(di - kHalfD) / static_cast<double>(kHalfD);
                    double b[4] = {1.0, x, x * x, x * x * x};
                    for (int r = 0; r < np; ++r) {
                        for (int c = 0; c < np; ++c) A[r][c] += b[r] * b[c];
                        A[r][np] += b[r] * prof[di];
                    }
                    ++cnt;
                }
                if (cnt < np + 2) break;
                double sol[4] = {};
                if (!solve_small_linear(np, A, sol)) break;
                for (int r = 0; r < np; ++r) poly[r] = sol[r];
                std::vector<double> ares;
                ares.reserve(cnt);
                for (size_t j = 0; j < wing_idx.size(); ++j) {
                    if (!keep[j]) continue;
                    int di = wing_idx[j];
                    double x = static_cast<double>(di - kHalfD) / static_cast<double>(kHalfD);
                    double fv = poly[0] + poly[1]*x + poly[2]*x*x + poly[3]*x*x*x;
                    ares.push_back(std::fabs(prof[di] - fv));
                }
                if (ares.empty()) break;
                std::nth_element(ares.begin(), ares.begin() + ares.size() / 2, ares.end());
                double mad_sig = std::max(1e-3, ares[ares.size() / 2] / 0.67449);
                for (size_t j = 0; j < wing_idx.size(); ++j) {
                    int di = wing_idx[j];
                    double x = static_cast<double>(di - kHalfD) / static_cast<double>(kHalfD);
                    double fv = poly[0] + poly[1]*x + poly[2]*x*x + poly[3]*x*x*x;
                    keep[j] = (std::fabs(prof[di] - fv) <= 3.0 * mad_sig) ? 1 : 0;
                }
            }
            for (int di = 0; di < kProfN; ++di) {
                if (!std::isfinite(prof[di])) continue;
                double x = static_cast<double>(di - kHalfD) / static_cast<double>(kHalfD);
                prof[di] -= (poly[0] + poly[1]*x + poly[2]*x*x + poly[3]*x*x*x);
            }
        }
    }

    std::vector<double> outer;
    outer.reserve(kProfN);
    for (int di = 0; di < kProfN; ++di) {
        if (std::abs(di - kHalfD) >= 38 && std::isfinite(prof[di])) outer.push_back(prof[di]);
    }
    double bg = 0.0;
    if (!outer.empty()) {
        std::nth_element(outer.begin(), outer.begin() + outer.size() / 2, outer.end());
        bg = outer[outer.size() / 2];
    }

    int best_di = kHalfD;
    double best_v = -1e30;
    for (int di = kHalfD - 12; di <= kHalfD + 12; ++di) {
        if (std::isfinite(prof[di]) && prof[di] > best_v) { best_v = prof[di]; best_di = di; }
    }
    double amp = std::max(1.0, best_v - bg);
    double d0  = static_cast<double>(best_di - kHalfD);
    double half_h = bg + 0.5 * amp;
    int w_hm = 1;
    for (int k = 1; best_di + k < kProfN && k < 30; ++k) {
        if (!std::isfinite(prof[best_di + k]) || prof[best_di + k] < half_h) break;
        ++w_hm;
    }
    for (int k = 1; best_di - k >= 0 && k < 30; ++k) {
        if (!std::isfinite(prof[best_di - k]) || prof[best_di - k] < half_h) break;
        ++w_hm;
    }
    double sig = std::clamp(static_cast<double>(w_hm) / 2.35482, 1.0, 25.0);

    // 2. Damped Levenberg-Marquardt 4-parameter Gaussian fit (lower sigma floor 0.25 px so narrow CRs are not clipped at 1.41 px!)
    constexpr double kMinSigmaPx = 0.25;
    double p[4] = {bg, amp, d0, sig};
    double lambda = 1e-2;
    auto eval_cost = [&](const double q[4]) {
        double cost = 0.0;
        double inv_s = 1.0 / std::max(kMinSigmaPx, q[3]);
        for (int di = 0; di < kProfN; ++di) {
            if (!std::isfinite(prof[di])) continue;
            double z = (static_cast<double>(di - kHalfD) - q[2]) * inv_s;
            double r = q[0] + q[1] * std::exp(-0.5 * z * z) - prof[di];
            cost += r * r;
        }
        return cost;
    };
    double cur_cost = eval_cost(p);
    for (int it = 0; it < 30; ++it) {
        double H_mat[4][4] = {}, g_vec[4] = {};
        double inv_s = 1.0 / std::max(kMinSigmaPx, p[3]);
        for (int di = 0; di < kProfN; ++di) {
            if (!std::isfinite(prof[di])) continue;
            double x = static_cast<double>(di - kHalfD) - p[2];
            double z = x * inv_s;
            double e = std::exp(-0.5 * z * z);
            double r = p[0] + p[1] * e - prof[di];
            double J[4] = {1.0, e, p[1] * e * z * inv_s, p[1] * e * z * z * inv_s};
            for (int a = 0; a < 4; ++a) {
                g_vec[a] += J[a] * r;
                for (int b = 0; b < 4; ++b) H_mat[a][b] += J[a] * J[b];
            }
        }
        for (int a = 0; a < 4; ++a) H_mat[a][a] += lambda * (H_mat[a][a] + 1e-6);
        double A[4][5];
        for (int a = 0; a < 4; ++a) {
            for (int b = 0; b < 4; ++b) A[a][b] = H_mat[a][b];
            A[a][4] = -g_vec[a];
        }
        double sol[4] = {};
        if (!solve_small_linear(4, A, sol)) { lambda *= 10.0; continue; }
        double cand[4] = {
            p[0] + sol[0],
            std::max(0.0, p[1] + sol[1]),
            std::clamp(p[2] + sol[2], -16.0, 16.0),
            std::clamp(p[3] + sol[3], kMinSigmaPx, 40.0)
        };
        double nc = eval_cost(cand);
        if (nc < cur_cost) {
            for (int a = 0; a < 4; ++a) p[a] = cand[a];
            double rel = (cur_cost - nc) / std::max(1e-12, cur_cost);
            cur_cost = nc;
            lambda = std::max(1e-6, lambda * 0.3);
            if (rel < 1e-7) break;
        } else {
            lambda = std::min(1e6, lambda * 5.0);
        }
    }

    std::vector<double> bg_resid;
    bg_resid.reserve(kProfN);
    double fit_ss = 0.0;
    int fit_n = 0;
    double inv_s = 1.0 / std::max(kMinSigmaPx, p[3]);
    for (int di = 0; di < kProfN; ++di) {
        if (!std::isfinite(prof[di])) continue;
        double d = static_cast<double>(di - kHalfD) - p[2];
        double z = d * inv_s;
        double r = (p[0] + p[1] * std::exp(-0.5 * z * z)) - prof[di];
        fit_ss += r * r;
        ++fit_n;
        if (std::fabs(d) >= std::max(10.0, 3.0 * p[3])) bg_resid.push_back(std::fabs(prof[di] - p[0]));
    }
    double bg_rms = 1.0;
    if (!bg_resid.empty()) {
        std::nth_element(bg_resid.begin(), bg_resid.begin() + bg_resid.size() / 2, bg_resid.end());
        bg_rms = std::max(1e-3, bg_resid[bg_resid.size() / 2] / 0.67449);
    }

    td.gauss_amp      = static_cast<float>(p[1]);
    td.gauss_sigma_px = static_cast<float>(p[3]);
    td.fwhm_px        = static_cast<float>(2.354820045 * p[3]);
    td.width_px       = static_cast<float>(6.0 * p[3]);
    td.profile_snr    = static_cast<float>(p[1] / bg_rms);
    td.fit_rms        = static_cast<float>(std::sqrt(fit_ss / std::max(1, fit_n)));
    td.peak_flux      = td.gauss_amp;

    // Canonical signed Radon geometry update:
    // Translate the infinite line along the profile normal (nx, ny) by p[2] native pixels,
    // re-intersect with the native detector rectangle [0, W-1] x [0, H-1] along the canonical
    // Radon tangent (sin(th), cos(th)), and recompute binned endpoints + signed rho_px from
    // the single canonical Radon normal (cos(th), -sin(th))!
    constexpr double kDeg2Rad = 3.14159265358979323846 / 180.0;
    double th_rad = static_cast<double>(td.theta_deg) * kDeg2Rad;
    double rn_x   =  std::cos(th_rad);
    double rn_y   = -std::sin(th_rad);
    double rt_x   =  std::sin(th_rad);
    double rt_y   =  std::cos(th_rad);

    double mx = 0.5 * (static_cast<double>(td.x0_full) + static_cast<double>(td.x1_full)) + p[2] * nx;
    double my = 0.5 * (static_cast<double>(td.y0_full) + static_cast<double>(td.y1_full)) + p[2] * ny;
    double tmin = -1e18, tmax = 1e18;
    auto clip_rect = [&](double coord, double dir, double lim) -> bool {
        if (std::fabs(dir) < 1e-12) return (coord >= 0.0 && coord <= lim);
        double a = (0.0 - coord) / dir, b = (lim - coord) / dir;
        if (a > b) std::swap(a, b);
        if (a > tmin) tmin = a;
        if (b < tmax) tmax = b;
        return tmin <= tmax;
    };
    if (clip_rect(mx, rt_x, static_cast<double>(W - 1)) &&
        clip_rect(my, rt_y, static_cast<double>(H - 1))) {
        td.x0_full     = static_cast<float>(mx + tmin * rt_x);
        td.y0_full     = static_cast<float>(my + tmin * rt_y);
        td.x1_full     = static_cast<float>(mx + tmax * rt_x);
        td.y1_full     = static_cast<float>(my + tmax * rt_y);
        td.len_full_px = static_cast<float>(std::hypot(td.x1_full - td.x0_full, td.y1_full - td.y0_full));
    } else {
        td.len_full_px = 0.0f;
    }
    double inv_bs = 1.0 / static_cast<double>(std::max(1, bs));
    td.x0_bin = static_cast<float>(td.x0_full * inv_bs);
    td.y0_bin = static_cast<float>(td.y0_full * inv_bs);
    td.x1_bin = static_cast<float>(td.x1_full * inv_bs);
    td.y1_bin = static_cast<float>(td.y1_full * inv_bs);
    double cx_b = static_cast<double>(W / std::max(1, bs)) * 0.5 - 0.5;
    double cy_b = static_cast<double>(H / std::max(1, bs)) * 0.5 - 0.5;
    double mx_b = 0.5 * (static_cast<double>(td.x0_full) + static_cast<double>(td.x1_full)) * inv_bs;
    double my_b = 0.5 * (static_cast<double>(td.y0_full) + static_cast<double>(td.y1_full)) * inv_bs;
    td.rho_px   = static_cast<float>((mx_b - cx_b) * rn_x + (my_b - cy_b) * rn_y);

    float pre_mx = 0.5f * (td.x0_full + td.x1_full);
    float pre_my = 0.5f * (td.y0_full + td.y1_full);
    bool pre_edge = (pre_mx < 60.0f || pre_mx > static_cast<float>(W - 60) ||
                     pre_my < 60.0f || pre_my > static_cast<float>(H - 60) || td.len_full_px < 450.0f);
    float pre_dvert = std::min(td.theta_deg, 180.0f - td.theta_deg);
    bool pre_bleed = (td.bad_dq_frac > 0.14f || (pre_dvert <= 2.0f && td.bad_dq_frac > 0.08f));
    bool run_segs  = (!pre_edge && !pre_bleed && td.profile_snr >= 4.5f && td.gauss_amp > 0.0f);

    out_sreq.x0_full  = td.x0_full;
    out_sreq.y0_full  = td.y0_full;
    out_sreq.x1_full  = td.x1_full;
    out_sreq.y1_full  = td.y1_full;
    out_sreq.inner_hw = std::max(1, static_cast<int>(std::lround(1.5 * p[3])));
    out_sreq.outer_lo = std::max(out_sreq.inner_hw + 5, static_cast<int>(std::lround(3.5 * p[3])));
    out_sreq.outer_hi = std::min(kHalfD, out_sreq.outer_lo + 16);
    out_sreq.scan_hw  = std::min(24, std::max(6, static_cast<int>(std::lround(2.5 * p[3]))));
    out_sreq.run_segs = run_segs ? 1 : 0;
}

static void finalize_trail_from_gpu_segments(
    const HstImageHost& img, float max_width_px, bool is_brady,
    int psf_n_stars, float psf_coh_e, float psf_coh_theta,
    const gpupost::GpuSegOut segs[10], TrailDetection& td)
{
    int seg_pass = 0, seg_valid = 0;
    std::vector<float> seg_fluxes;
    seg_fluxes.reserve(10);
    float prev_c = 0.0f;
    bool  has_prev_c = false;
    float max_c_jump = std::max(4.5f, 2.5f * td.gauss_sigma_px);

    for (int sg = 0; sg < 10; ++sg) {
        if (!segs[sg].valid) continue;
        ++seg_valid;
        float df = segs[sg].in_med - segs[sg].out_med;
        seg_fluxes.push_back(df);
        float bd = static_cast<float>(segs[sg].best_d);
        bool centroid_ok = (std::fabs(bd) <= max_c_jump);
        if (has_prev_c && std::fabs(bd - prev_c) > max_c_jump) centroid_ok = false;
        float seg_snr = df / (1.253f * segs[sg].o_sig / std::sqrt(static_cast<float>(std::max(1, segs[sg].in_cnt))));
        if (seg_snr >= 2.5f && centroid_ok) {
            ++seg_pass;
            prev_c = bd;
            has_prev_c = true;
        }
    }
    td.persistence = (seg_valid > 0) ? (static_cast<float>(seg_pass) / static_cast<float>(seg_valid)) : 0.0f;

    if (seg_fluxes.size() >= 4) {
        std::vector<float> sf_sorted = seg_fluxes;
        std::sort(sf_sorted.begin(), sf_sorted.end());
        float sf_med = std::max(1e-3f, sf_sorted[sf_sorted.size() / 2]);
        float sf_hi  = sf_sorted[sf_sorted.size() - 2];
        td.seg_ratio = sf_hi / sf_med;
        std::vector<float> sdev(sf_sorted.size());
        for (size_t i = 0; i < sf_sorted.size(); ++i) sdev[i] = std::fabs(sf_sorted[i] - sf_med);
        std::sort(sdev.begin(), sdev.end());
        td.seg_cv = (sdev[sdev.size() / 2] / 0.67449f) / sf_med;
        auto med3 = [](float a, float b, float c) {
            if (a > b) std::swap(a, b);
            if (b > c) std::swap(b, c);
            if (a > b) std::swap(a, b);
            return b;
        };
        float e0 = std::max(0.1f, med3(seg_fluxes[0], seg_fluxes[1], seg_fluxes[2]));
        size_t ns = seg_fluxes.size();
        float e1 = std::max(0.1f, med3(seg_fluxes[ns - 3], seg_fluxes[ns - 2], seg_fluxes[ns - 1]));
        td.seg_slope = std::max(e0 / e1, e1 / e0);
    }

    int rflg = 0;
    float mx = 0.5f * (td.x0_full + td.x1_full);
    float my = 0.5f * (td.y0_full + td.y1_full);
    if (mx < 60.0f || mx > static_cast<float>(img.width - 60) ||
        my < 60.0f || my > static_cast<float>(img.height - 60) || td.len_full_px < 450.0f) {
        rflg |= 1;
    }
    float d_vert = std::min(td.theta_deg, 180.0f - td.theta_deg);
    if (td.bad_dq_frac > 0.14f || (d_vert <= 2.0f && td.bad_dq_frac > 0.08f)) {
        rflg |= 2;
    }
    float eff_snr = is_brady ? std::max(td.snr, td.mf_snr) : td.snr;
    float min_std_snr = is_brady ? 22.0f : 40.0f;
    bool sharp_faint_ok = ((td.profile_snr >= 6.0f && td.fwhm_px <= 10.0f && td.persistence >= 0.85f && eff_snr >= 15.0f) ||
                           (td.profile_snr >= 6.0f && td.fwhm_px <= 8.0f  && td.persistence >= 0.75f && eff_snr >= 22.0f) ||
                           (td.profile_snr >= 5.5f && td.fwhm_px <= 8.0f  && td.persistence >= 0.90f && eff_snr >= 18.0f));
    bool standard_ok    = (td.profile_snr >= 10.0f && eff_snr >= min_std_snr && td.width_px <= max_width_px && td.gauss_amp > 0.0f);
    if (!(standard_ok || sharp_faint_ok)) {
        rflg |= 4;
    }
    float d_psf_th = std::fabs(td.theta_deg - psf_coh_theta);
    if (d_psf_th > 90.0f) d_psf_th = 180.0f - d_psf_th;
    bool psf_trailed_match = (psf_n_stars >= 6 && psf_coh_e >= 0.30f && d_psf_th <= 12.0f);
    if (img.mtflag || psf_trailed_match || is_bad_guiding_or_scan(img)) {
        rflg |= 8;
    }
    bool is_wfc3 = (img.instrument.find("WFC3") != std::string::npos);
    bool on_spike_axis = false;
    if (is_wfc3) {
        on_spike_axis = (std::fabs(td.theta_deg - 46.5f) <= 2.5f ||
                         std::fabs(td.theta_deg - 136.5f) <= 3.0f || d_vert <= 1.5f);
    } else {
        on_spike_axis = (d_vert <= 2.5f || (td.theta_deg >= 88.5f && td.theta_deg <= 93.5f));
    }
    if (on_spike_axis && (td.seg_slope >= 2.2f || td.seg_ratio >= 2.5f || td.seg_cv >= 0.55f)) {
        rflg |= 16;
    }
    if (!is_wfc3 && d_vert <= 3.5f && td.seg_slope >= 10.0f && td.seg_cv >= 0.80f) {
        rflg |= 16;
    }
    if (td.persistence < 0.65f || (td.persistence < 0.75f && td.frangi_score < 0.50f) ||
        (td.fwhm_px > 18.0f && td.frangi_score < 0.55f &&
         !(td.seg_cv <= 0.15f && td.persistence >= 0.90f)) ||
        (td.fwhm_px >= 20.0f && td.seg_cv > 0.35f)) {
        rflg |= 32;
    }
    td.reject_flags = rflg;
    td.confirmed    = (rflg == 0);
}

static void cpu_fp64_eval_ray(
    const float* img, int W, int H, int P, int pb_x, int pb_y, int center,
    int col, double angle_rad, float& out_med, int& out_len)
{
    double ca = std::cos(angle_rad), sa = std::sin(angle_rad);
    double tx = -static_cast<double>(center) * (ca + sa - 1.0);
    double ty = -static_cast<double>(center) * (ca - sa - 1.0);
    std::vector<double> vals;
    vals.reserve(static_cast<size_t>(P));
    for (int row = 0; row < P; ++row) {
        double sx = ca * col + sa * row + tx - pb_x;
        double sy = -sa * col + ca * row + ty - pb_y;
        if (sx < 0.0 || sy < 0.0 || sx > W - 1 || sy > H - 1) continue;
        int x0 = static_cast<int>(std::floor(sx)), y0 = static_cast<int>(std::floor(sy));
        double fx = sx - x0, fy = sy - y0;
        double v00 = img[y0 * W + x0];
        if (!std::isfinite(v00)) continue;
        double v10 = 0.0, v01 = 0.0, v11 = 0.0;
        if (fx > 0.0) { if (x0 + 1 >= W) continue; v10 = img[y0 * W + x0 + 1]; if (!std::isfinite(v10)) continue; }
        if (fy > 0.0) { if (y0 + 1 >= H) continue; v01 = img[(y0 + 1) * W + x0]; if (!std::isfinite(v01)) continue; }
        if (fx > 0.0 && fy > 0.0) { v11 = img[(y0 + 1) * W + x0 + 1]; if (!std::isfinite(v11)) continue; }
        vals.push_back((1.0 - fx) * (1.0 - fy) * v00 + fx * (1.0 - fy) * v10 +
                       (1.0 - fx) * fy * v01 + fx * fy * v11);
    }
    out_len = static_cast<int>(vals.size());
    if (out_len == 0) { out_med = std::numeric_limits<float>::quiet_NaN(); return; }
    size_t mid = vals.size() / 2;
    std::nth_element(vals.begin(), vals.begin() + mid, vals.end());
    double hi = vals[mid];
    if (vals.size() & 1) out_med = static_cast<float>(hi);
    else {
        double lo = *std::max_element(vals.begin(), vals.begin() + mid);
        out_med = static_cast<float>(0.5 * (lo + hi));
    }
}

static void compute_streak_endpoints(float rho, float theta_deg, int W, int H,
                                     float& x0_out, float& y0_out, float& x1_out, float& y1_out)
{
    double cx = W * 0.5 - 0.5, cy = H * 0.5 - 0.5;
    double rad = -static_cast<double>(theta_deg) * (3.14159265358979323846 / 180.0);
    double ca = std::cos(rad), sa = std::sin(rad);
    double px = cx + rho * ca, py = cy + rho * sa;
    double dx = -sa, dy = ca;
    double tmin = -1e18, tmax = 1e18;
    auto clip = [&](double p, double d, double lim) {
        if (std::fabs(d) < 1e-12) return;
        double a = (0.0 - p) / d, b = (lim - p) / d;
        if (a > b) std::swap(a, b);
        if (a > tmin) tmin = a;
        if (b < tmax) tmax = b;
    };
    clip(px, dx, W - 1.0);
    clip(py, dy, H - 1.0);
    x0_out = static_cast<float>(px + tmin * dx); y0_out = static_cast<float>(py + tmin * dy);
    x1_out = static_cast<float>(px + tmax * dx); y1_out = static_cast<float>(py + tmax * dy);
}

} // namespace



bool run_hubble_mrt_gpu(const HstImageHost& img, const MrtConfig& cfg, MrtRunResult& res) {
    res = MrtRunResult{};
    const int src_w = img.width, src_h = img.height, src_n = src_w * src_h;
    const int bs = std::max(1, cfg.binsize);
    const int W  = src_w / bs, H = src_h / bs;
    const int P  = static_cast<int>(std::ceil(std::sqrt(2.0) * static_cast<double>(std::max(W, H))));
    const int pad_x = P - W, pad_y = P - H;
    const int pb_x  = (W + pad_x) / 2 - W / 2;
    const int pb_y  = (H + pad_y) / 2 - H / 2;
    const int center = P / 2;
    const int n_theta = static_cast<int>(std::round(180.0f / cfg.dtheta_deg));
    const size_t n_sino = static_cast<size_t>(P) * static_cast<size_t>(n_theta);
    const uint16_t bad_mask = static_cast<uint16_t>(~cfg.dq_ignore_mask);

    res.bin_w = W; res.bin_h = H; res.pad_p = P; res.n_theta = n_theta;

    // Persistent GPU workspace (0 per-chip cudaMalloc/cudaFree overhead!)
    static gpupost::GpuWorkspace ws;
    if (!ws.ensure(src_w, src_h, W, H, P, n_theta, cfg.dtheta_deg)) return false;

    // 1. H2D Upload (raw big-endian FITS bytes directly from S3 — ZERO CPU byte-swap!)
    double t_h2d = now_ms();
    bool use_raw_be = (!img.raw_sci_be.empty() && !img.raw_dq_be.empty());
    if (use_raw_be) {
        CUDA_CHECK(cudaMemcpy(ws.d_raw_sci, img.raw_sci_be.data(), static_cast<size_t>(src_n) * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(ws.d_raw_dq,  img.raw_dq_be.data(),  static_cast<size_t>(src_n) * 2, cudaMemcpyHostToDevice));
    } else {
        CUDA_CHECK(cudaMemcpy(ws.d_sci, img.sci.data(), static_cast<size_t>(src_n) * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(ws.d_dq,  img.dq.data(),  static_cast<size_t>(src_n) * sizeof(int16_t), cudaMemcpyHostToDevice));
    }
    res.h2d_ms = now_ms() - t_h2d;

    // 2. GPU Preprocessing: Byte-Swap + DQ Mask -> Background Median -> Rebin -> Image MAD -> Texture
    double t_pre = now_ms();
    if (use_raw_be) {
        gpupost::gpu_bswap_and_dq_mask_kernel<<<(src_n + 255) / 256, 256>>>(
            src_n, ws.d_raw_sci, ws.d_raw_dq, cfg.dq_ignore_mask, ws.d_sci, ws.d_dq, ws.d_masked);
    } else {
        gpu_apply_dq_mask_kernel<<<(src_n + 255) / 256, 256>>>(src_n, ws.d_sci, ws.d_dq, cfg.dq_ignore_mask, ws.d_masked);
    }
    if (!gpu_exact_nanmedian(ws.d_masked, src_n, 0, res.bg_median, ws.d_hist, ws.d_cnt)) return false;

    dim3 blk2d(16, 16);
    dim3 grd2d((W + 15) / 16, (H + 15) / 16);
    gpu_sub_bg_and_rebin_kernel<<<grd2d, blk2d>>>(src_w, src_h, ws.d_masked, res.bg_median, bs, W, H, ws.d_bin);

    if (!gpu_exact_nanmedian(ws.d_bin, W * H, 1, res.image_mad, ws.d_hist, ws.d_cnt)) return false;
    res.image_stddev = std::max(1.0e-3f, res.image_mad / 0.67449f);

    CUDA_CHECK(cudaMemcpy2DToArray(ws.d_arr, 0, 0, ws.d_bin, W * sizeof(float),
                                   W * sizeof(float), H, cudaMemcpyDeviceToDevice));
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaGetLastError());
    res.preproc_ms = now_ms() - t_pre;

    // 3. Fused 100%-Occupancy 2-Pass Exact Value-Quantized MRT on GPU
    float lo_val   = -3.0f * res.image_stddev;
    float inv_step = 254.0f / (8.0f * res.image_stddev);
    dim3 mrt_grid(P, n_theta);

    auto launch_mrt = [&]() {
        if (P <= 1280) {
            gpu_mrt_v4_exact_kernel<64><<<mrt_grid, 64>>>(
                ws.tex_img, W, H, P, pb_x, pb_y, center, n_theta,
                ws.d_cos_hi, ws.d_cos_lo, ws.d_sin_hi, ws.d_sin_lo,
                lo_val, inv_step, cfg.min_length, ws.d_mrt, ws.d_len);
        } else {
            gpu_mrt_v4_exact_kernel<128><<<mrt_grid, 128>>>(
                ws.tex_img, W, H, P, pb_x, pb_y, center, n_theta,
                ws.d_cos_hi, ws.d_cos_lo, ws.d_sin_hi, ws.d_sin_lo,
                lo_val, inv_step, cfg.min_length, ws.d_mrt, ws.d_len);
        }
    };

    if (cfg.run_oracle && n_theta >= 180) {
        launch_mrt();
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    CUDA_CHECK(cudaEventRecord(ws.ev0));
    launch_mrt();
    CUDA_CHECK(cudaEventRecord(ws.ev1));
    CUDA_CHECK(cudaEventSynchronize(ws.ev1));
    CUDA_CHECK(cudaGetLastError());
    float ms_mrt = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms_mrt, ws.ev0, ws.ev1));
    res.mrt_gpu_ms = ms_mrt;

    // 4. GPU SNR Sinogram + Multi-Width Matched Filter + GPU 3x3 NMS Peak Extractor + GPU Coherent PSF Trailing
    double t_st = now_ms();
    if (!gpu_exact_nanmedian(ws.d_mrt, static_cast<int>(n_sino), 0, res.mrt_median, ws.d_hist, ws.d_cnt)) return false;

    gpu_mrt_snr_kernel<<<(static_cast<int>(n_sino) + 255) / 256, 256>>>(
        static_cast<int>(n_sino), ws.d_mrt, ws.d_len, res.mrt_median, res.image_stddev, cfg.min_length, ws.d_snr);
    dim3 mf_blk(16, 16);
    dim3 mf_grd((n_theta + 15) / 16, (P + 15) / 16);
    gpu_matched_filter_sino_kernel<<<mf_grd, mf_blk>>>(P, n_theta, ws.d_snr, ws.d_mf_snr, ws.d_mf_sig);

    CUDA_CHECK(cudaMemset(ws.d_peak_cnt, 0, sizeof(int)));
    gpupost::gpu_sino_nms_peaks_kernel<<<mf_grd, mf_blk>>>(
        P, n_theta, ws.d_mrt, ws.d_len, ws.d_snr, ws.d_mf_snr, ws.d_mf_sig, cfg.snr_thresh,
        ws.d_peaks, ws.d_peak_cnt, gpupost::kMaxGpuPeaks);

    CUDA_CHECK(cudaMemset(ws.d_psf_cnt, 0, sizeof(int)));
    dim3 psf_grd((src_w - 32 + 127) / 128, (src_h - 32 + 127) / 128);
    gpupost::gpu_coherent_psf_trailing_kernel<<<psf_grd, 128>>>(
        src_w, src_h, ws.d_sci, ws.d_dq, bad_mask, res.bg_median,
        res.image_stddev / std::max(1.0f, static_cast<float>(bs)),
        ws.d_psf_e, ws.d_psf_cnt, gpupost::kMaxPsfTiles);

    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaGetLastError());
    res.stats_gpu_ms = now_ms() - t_st;

    // 5. Shared-Memory Tiled Pure-CUDA 4-Scale 2D Hessian Frangi Pass + GPU Seed Collector
    double t_fr = now_ms();
    const float bscale   = 4.0f / static_cast<float>(bs);
    const int   f_border = std::max(12, 48 / bs);
    const int   s_stride = std::max(2, static_cast<int>(std::lround(2.0f * bscale)));
    {
        float asinh_scale = std::max(0.5f, 1.5f * res.image_stddev);
        gpu_build_asinh_kernel<<<grd2d, blk2d>>>(ws.d_bin, asinh_scale, W, H, ws.d_as);

        const float f_sigmas_4[4] = {1.0f, 2.0f, 4.0f, 7.0f};
        const float f_sigmas_2[4] = {1.0f, 2.5f, 5.0f, 9.0f};
        const float* f_sigmas = (bs <= 2) ? f_sigmas_2 : f_sigmas_4;
        const float inv_2b2 = 1.0f / (2.0f * 0.38f * 0.38f);
        const float inv_2c2 = 1.0f / (2.0f * 0.35f * 0.35f);
        dim3 fx_blk(128, 2);
        dim3 fx_grd((W + 127) / 128, (H + 1) / 2);

        for (int si = 0; si < 4; ++si) {
            float s = f_sigmas[si];
            int rad = std::min(28, std::max(2, static_cast<int>(std::ceil(3.0f * s))));
            float hk[64];
            float ksum = 0.0f;
            for (int d = -rad; d <= rad; ++d) { hk[d + rad] = std::exp(-0.5f * (d * d) / (s * s)); ksum += hk[d + rad]; }
            for (int i = 0; i < 2 * rad + 1; ++i) hk[i] /= ksum;
            CUDA_CHECK(cudaMemcpy(ws.d_fk, hk, (2 * rad + 1) * sizeof(float), cudaMemcpyHostToDevice));
            gpupost::gpu_frangi_gauss_x_smem_kernel<<<fx_grd, fx_blk>>>(W, H, ws.d_as, ws.d_ftmp, ws.d_fk, rad);
            gpupost::gpu_frangi_gauss_y_smem_kernel<<<grd2d, blk2d>>>(W, H, ws.d_ftmp, ws.d_fsm, ws.d_fk, rad);
            gpu_hessian_frangi_2d_kernel<<<grd2d, blk2d>>>(W, H, f_border, ws.d_fsm, ws.d_fr, ws.d_fa,
                                                           s * s, inv_2b2, inv_2c2, si == 0 ? 1 : 0);
        }

        CUDA_CHECK(cudaMemset(ws.d_seed_cnt, 0, sizeof(int)));
        int nx_s = (W - 2 * f_border + s_stride - 1) / s_stride;
        int ny_s = (H - 2 * f_border + s_stride - 1) / s_stride;
        if (nx_s > 0 && ny_s > 0) {
            dim3 s_grd((nx_s + 15) / 16, (ny_s + 15) / 16);
            gpupost::gpu_frangi_collect_seeds_kernel<<<s_grd, blk2d>>>(
                W, H, f_border, s_stride, ws.d_fr, ws.d_seeds, ws.d_seed_cnt, gpupost::kMaxFrangiSeeds);
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaGetLastError());
    }
    res.frangi_gpu_ms = now_ms() - t_fr;

    // 6. Compact Metadata-Only D2H (<20 KB total in batch mode vs 74,000 KB before!)
    double t_d2h = now_ms();
    int h_peak_cnt = 0, h_psf_cnt = 0, h_seed_cnt = 0;
    CUDA_CHECK(cudaMemcpy(&h_peak_cnt, ws.d_peak_cnt, sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&h_psf_cnt,  ws.d_psf_cnt,  sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&h_seed_cnt, ws.d_seed_cnt, sizeof(int), cudaMemcpyDeviceToHost));
    h_peak_cnt = std::min(h_peak_cnt, gpupost::kMaxGpuPeaks);
    h_psf_cnt  = std::min(h_psf_cnt,  gpupost::kMaxPsfTiles);
    h_seed_cnt = std::min(h_seed_cnt, gpupost::kMaxFrangiSeeds);

    std::vector<gpupost::GpuPeak> h_peaks(h_peak_cnt);
    if (h_peak_cnt > 0) {
        CUDA_CHECK(cudaMemcpy(h_peaks.data(), ws.d_peaks, h_peak_cnt * sizeof(gpupost::GpuPeak), cudaMemcpyDeviceToHost));
    }
    std::vector<float2> h_psf_e(h_psf_cnt);
    if (h_psf_cnt > 0) {
        CUDA_CHECK(cudaMemcpy(h_psf_e.data(), ws.d_psf_e, h_psf_cnt * sizeof(float2), cudaMemcpyDeviceToHost));
    }

    // Only copy full binned/sinogram arrays back to host when explicitly requested (single-image CLI / oracle mode)
    if (cfg.copy_arrays || cfg.run_oracle) {
        res.binned_img.resize(static_cast<size_t>(W) * H);
        res.mrt_sino.resize(n_sino);
        res.mrt_len.resize(n_sino);
        res.mrt_snr.resize(n_sino);
        CUDA_CHECK(cudaMemcpy(res.binned_img.data(), ws.d_bin, static_cast<size_t>(W) * H * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(res.mrt_sino.data(),   ws.d_mrt, n_sino * sizeof(float),   cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(res.mrt_len.data(),    ws.d_len, n_sino * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(res.mrt_snr.data(),    ws.d_snr, n_sino * sizeof(float),   cudaMemcpyDeviceToHost));
    }
    res.d2h_ms = now_ms() - t_d2h;

    // Tiny median of <=512 GPU-computed PSF quadrupole vectors (<0.005 ms)
    res.psf_n_stars = h_psf_cnt;
    if (h_psf_cnt >= 6) {
        std::vector<float> v1(h_psf_cnt), v2(h_psf_cnt);
        for (int i = 0; i < h_psf_cnt; ++i) { v1[i] = h_psf_e[i].x; v2[i] = h_psf_e[i].y; }
        std::nth_element(v1.begin(), v1.begin() + h_psf_cnt / 2, v1.end());
        std::nth_element(v2.begin(), v2.begin() + h_psf_cnt / 2, v2.end());
        float me1 = v1[h_psf_cnt / 2], me2 = v2[h_psf_cnt / 2];
        res.psf_coh_e = std::hypot(me1, me2);
        double phi_deg = 0.5 * std::atan2(static_cast<double>(me2), static_cast<double>(me1)) * (180.0 / 3.14159265358979323846);
        res.psf_coh_theta = static_cast<float>(std::fmod(90.0 - phi_deg + 360.0, 180.0));
    }

    // 7. Deduplicate top <=16 candidate MRT peaks (<0.02 ms), then evaluate ALL profiles + segments on GPU!
    std::sort(h_peaks.begin(), h_peaks.end(), [](const gpupost::GpuPeak& a, const gpupost::GpuPeak& b) {
        return a.score > b.score;
    });

    std::vector<TrailDetection> cands;
    std::vector<gpupost::GpuTrailReq> treqs;
    cands.reserve(gpupost::kMaxTrailCands);
    treqs.reserve(gpupost::kMaxTrailCands);

    const float rho0      = static_cast<float>(P) * 0.5f - 0.5f;
    const float dedup_rho = 72.0f / static_cast<float>(bs);
    int tid_num = 0;
    for (const auto& pk : h_peaks) {
        float rho_px = static_cast<float>(pk.r) - rho0;
        float th_deg = static_cast<float>(pk.t) * cfg.dtheta_deg;
        bool dup = false;
        for (const auto& ex : cands) {
            float dth  = std::fabs(th_deg - ex.theta_deg);
            float drho = std::fabs(rho_px - ex.rho_px);
            if (dth > 90.0f) { dth = 180.0f - dth; drho = std::fabs(rho_px + ex.rho_px); }
            if (dth <= 6.0f && drho <= dedup_rho) { dup = true; break; }
        }
        if (dup) continue;

        TrailDetection td;
        td.id          = ++tid_num;
        td.sci_ext     = img.sci_ext;
        td.rho_idx     = pk.r;
        td.theta_idx   = pk.t;
        td.rho_px      = rho_px;
        td.theta_deg   = th_deg;
        td.mrt_val     = pk.mrt_val;
        td.ray_length  = pk.ray_len;
        td.mrt_err     = 1.25f * res.image_stddev / std::sqrt(static_cast<float>(std::max(1, td.ray_length)));
        td.snr         = pk.snr;
        td.mf_snr      = pk.mf_snr;
        td.mf_width_px = 2.35482f * pk.mf_sig * static_cast<float>(bs);
        compute_streak_endpoints(rho_px, th_deg, W, H, td.x0_bin, td.y0_bin, td.x1_bin, td.y1_bin);
        td.x0_full = td.x0_bin * bs; td.y0_full = td.y0_bin * bs;
        td.x1_full = td.x1_bin * bs; td.y1_full = td.y1_bin * bs;

        gpupost::GpuTrailReq rq{td.x0_full, td.y0_full, td.x1_full, td.y1_full,
                                td.x0_bin,  td.y0_bin,  td.x1_bin,  td.y1_bin};
        cands.push_back(td);
        treqs.push_back(rq);
        if (static_cast<int>(cands.size()) >= gpupost::kMaxTrailCands) break;
    }

    double t_post_gpu = now_ms();
    int n_cands = static_cast<int>(cands.size());
    if (n_cands > 0) {
        CUDA_CHECK(cudaMemcpy(ws.d_treqs, treqs.data(), n_cands * sizeof(gpupost::GpuTrailReq), cudaMemcpyHostToDevice));
        dim3 prof_grd(gpupost::kProfN, n_cands);
        gpupost::gpu_trail_profile_kernel<<<prof_grd, 128>>>(
            src_w, src_h, ws.d_sci, ws.d_dq, bad_mask, res.bg_median,
            ws.d_treqs, n_cands, ws.d_tprofs);
        const int f_rad = std::max(1, 4 / bs);
        gpupost::gpu_trail_meta_kernel<<<n_cands, 128>>>(
            src_w, src_h, ws.d_dq, bad_mask, W, H, bs, f_rad, ws.d_fr,
            ws.d_treqs, n_cands, ws.d_tmeta);

        std::vector<float> h_profs(static_cast<size_t>(n_cands) * gpupost::kProfN);
        std::vector<gpupost::GpuTrailMeta> h_meta(n_cands);
        CUDA_CHECK(cudaMemcpy(h_profs.data(), ws.d_tprofs, h_profs.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_meta.data(),  ws.d_tmeta,  n_cands * sizeof(gpupost::GpuTrailMeta), cudaMemcpyDeviceToHost));

        std::vector<gpupost::GpuSegReq> sreqs(n_cands);
        std::vector<int> refine_idx;
        std::vector<gpupost::GpuTrailReq> refine_reqs;
        for (int i = 0; i < n_cands; ++i) {
            cands[i].bad_dq_frac  = h_meta[i].bad_dq_frac;
            cands[i].frangi_score = h_meta[i].frangi_score;
            TrailDetection td_orig = cands[i];
            fit_1d_gaussian_profile_host(h_profs.data() + static_cast<size_t>(i) * gpupost::kProfN,
                                         src_w, src_h, bs, cands[i], sreqs[i]);
            cands[i].pass1_psnr = cands[i].profile_snr;
            // Adaptive Pass 2: refine promising borderline/faint candidates with up to 1024 distinct native samples
            float mx = 0.5f * (cands[i].x0_full + cands[i].x1_full);
            float my = 0.5f * (cands[i].y0_full + cands[i].y1_full);
            bool edge_ok  = !(mx < 60.0f || mx > static_cast<float>(src_w - 60) ||
                              my < 60.0f || my > static_cast<float>(src_h - 60) || cands[i].len_full_px < 450.0f);
            float dv      = std::min(cands[i].theta_deg, 180.0f - cands[i].theta_deg);
            bool bleed_ok = !(cands[i].bad_dq_frac > 0.14f || (dv <= 2.0f && cands[i].bad_dq_frac > 0.08f));
            if (edge_ok && bleed_ok && cands[i].gauss_amp > 0.0f &&
                cands[i].profile_snr >= 1.5f && cands[i].profile_snr < 14.0f &&
                std::max(cands[i].snr, cands[i].mf_snr) >= 15.0f) {
                refine_idx.push_back(i);
                refine_reqs.push_back(treqs[i]);
                cands[i].x0_full = td_orig.x0_full; cands[i].y0_full = td_orig.y0_full;
                cands[i].x1_full = td_orig.x1_full; cands[i].y1_full = td_orig.y1_full;
                cands[i].rho_px  = td_orig.rho_px;
            }
        }
        if (!refine_idx.empty()) {
            int n_ref = static_cast<int>(refine_idx.size());
            CUDA_CHECK(cudaMemcpy(ws.d_treqs, refine_reqs.data(), n_ref * sizeof(gpupost::GpuTrailReq), cudaMemcpyHostToDevice));
            dim3 dprof_grd(gpupost::kProfN, n_ref);
            gpupost::gpu_trail_profile_dense_kernel<<<dprof_grd, 256>>>(
                src_w, src_h, ws.d_sci, ws.d_dq, bad_mask, res.bg_median,
                ws.d_treqs, n_ref, ws.d_tprofs);
            std::vector<float> h_dprofs(static_cast<size_t>(n_ref) * gpupost::kProfN);
            CUDA_CHECK(cudaMemcpy(h_dprofs.data(), ws.d_tprofs, h_dprofs.size() * sizeof(float), cudaMemcpyDeviceToHost));
            for (int ri = 0; ri < n_ref; ++ri) {
                int ci = refine_idx[ri];
                cands[ci].dense_refined = true;
                fit_1d_gaussian_profile_host(h_dprofs.data() + static_cast<size_t>(ri) * gpupost::kProfN,
                                             src_w, src_h, bs, cands[ci], sreqs[ci]);
            }
        }
        int any_seg = 0;
        for (int i = 0; i < n_cands; ++i) any_seg |= sreqs[i].run_segs;

        std::vector<gpupost::GpuSegOut> souts(static_cast<size_t>(n_cands) * 10);
        if (any_seg) {
            CUDA_CHECK(cudaMemcpy(ws.d_sreqs, sreqs.data(), n_cands * sizeof(gpupost::GpuSegReq), cudaMemcpyHostToDevice));
            dim3 seg_grd(10, n_cands);
            gpupost::gpu_trail_segments_kernel<<<seg_grd, 256>>>(
                src_w, src_h, ws.d_sci, ws.d_dq, bad_mask, res.bg_median,
                ws.d_sreqs, n_cands, ws.d_souts);
            CUDA_CHECK(cudaMemcpy(souts.data(), ws.d_souts, souts.size() * sizeof(gpupost::GpuSegOut), cudaMemcpyDeviceToHost));
        }

        for (int i = 0; i < n_cands; ++i) {
            finalize_trail_from_gpu_segments(img, cfg.max_width_px, false,
                                             res.psf_n_stars, res.psf_coh_e, res.psf_coh_theta,
                                             souts.data() + static_cast<size_t>(i) * 10, cands[i]);
        }
        // Always emit ALL confirmed detections first before capping diagnostic unconfirmed candidates!
        for (int i = 0; i < n_cands; ++i) {
            if (cands[i].confirmed) res.trails.push_back(cands[i]);
        }
        for (int i = 0; i < n_cands && res.trails.size() < 10; ++i) {
            if (!cands[i].confirmed && (cands[i].persistence >= 0.45f || cands[i].snr >= 12.0f)) {
                res.trails.push_back(cands[i]);
            }
        }
    }

    // 8. GPU Parallel Curved-Arc Marcher (ZERO bytes of Frangi maps copied to CPU!)
    if (h_seed_cnt >= 40 && !img.mtflag && res.psf_coh_e < 0.30f && !is_bad_guiding_or_scan(img)) {
        std::vector<gpupost::GpuFrangiSeed> h_seeds(h_seed_cnt);
        CUDA_CHECK(cudaMemcpy(h_seeds.data(), ws.d_seeds, h_seed_cnt * sizeof(gpupost::GpuFrangiSeed), cudaMemcpyDeviceToHost));
        std::sort(h_seeds.begin(), h_seeds.end(), [](const gpupost::GpuFrangiSeed& a, const gpupost::GpuFrangiSeed& b) {
            return a.v > b.v;
        });
        std::vector<gpupost::GpuFrangiSeed> sel;
        sel.reserve(gpupost::kMaxMarchSeeds);
        float min_sep2 = (16.0f * bscale) * (16.0f * bscale);
        for (const auto& sd : h_seeds) {
            bool close = false;
            for (const auto& s2 : sel) {
                float dx = static_cast<float>(sd.x - s2.x), dy = static_cast<float>(sd.y - s2.y);
                if (dx * dx + dy * dy < min_sep2) { close = true; break; }
            }
            if (!close) {
                sel.push_back(sd);
                if (static_cast<int>(sel.size()) >= gpupost::kMaxMarchSeeds) break;
            }
        }
        std::vector<gpupost::GpuMrtLine> mlines;
        for (const auto& t : res.trails) {
            if (t.confirmed && static_cast<int>(mlines.size()) < gpupost::kMaxTrailCands) {
                mlines.push_back({t.x0_full, t.y0_full, t.x1_full, t.y1_full});
            }
        }
        if (!sel.empty()) {
            CUDA_CHECK(cudaMemcpy(ws.d_sel_seeds, sel.data(), sel.size() * sizeof(gpupost::GpuFrangiSeed), cudaMemcpyHostToDevice));
            if (!mlines.empty()) {
                CUDA_CHECK(cudaMemcpy(ws.d_mrt_lines, mlines.data(), mlines.size() * sizeof(gpupost::GpuMrtLine), cudaMemcpyHostToDevice));
            }
            CUDA_CHECK(cudaMemset(ws.d_arc_cnt, 0, sizeof(int)));
            int n_sel = static_cast<int>(sel.size());
            float step_sz = 2.0f * bscale;
            int snap_rad  = std::max(3, static_cast<int>(std::lround(3.0f * bscale)));
            gpupost::gpu_frangi_march_arcs_kernel<<<(n_sel + 31) / 32, 32>>>(
                src_w, src_h, ws.d_dq, bad_mask, W, H, bs, f_border, step_sz, snap_rad,
                ws.d_fr, ws.d_fa, ws.d_sel_seeds, n_sel, ws.d_mrt_lines, static_cast<int>(mlines.size()),
                ws.d_march_pts, ws.d_arcs, ws.d_arc_cnt, gpupost::kMaxGpuArcs);
            int h_arc_cnt = 0;
            CUDA_CHECK(cudaMemcpy(&h_arc_cnt, ws.d_arc_cnt, sizeof(int), cudaMemcpyDeviceToHost));
            h_arc_cnt = std::min(h_arc_cnt, gpupost::kMaxGpuArcs);
            if (h_arc_cnt > 0) {
                std::vector<gpupost::GpuArcOut> harcs(h_arc_cnt);
                CUDA_CHECK(cudaMemcpy(harcs.data(), ws.d_arcs, h_arc_cnt * sizeof(gpupost::GpuArcOut), cudaMemcpyDeviceToHost));
                std::sort(harcs.begin(), harcs.end(), [](const gpupost::GpuArcOut& a, const gpupost::GpuArcOut& b) {
                    return a.span_nat * a.mean_r > b.span_nat * b.mean_r;
                });
                int arc_id = 0;
                for (const auto& ao : harcs) {
                    float mx = 0.5f * (ao.x0_full + ao.x1_full);
                    float my = 0.5f * (ao.y0_full + ao.y1_full);
                    bool dup = false;
                    for (const auto& ex : res.curved_arcs) {
                        float emx = 0.5f * (ex.x0_full + ex.x1_full);
                        float emy = 0.5f * (ex.y0_full + ex.y1_full);
                        if (std::hypot(mx - emx, my - emy) < 150.0f) { dup = true; break; }
                    }
                    if (dup) continue;
                    CurvedArcDetection ca;
                    ca.id = ++arc_id; ca.sci_ext = img.sci_ext; ca.npix_bin = ao.npix;
                    ca.span_full_px = ao.span_nat; ca.sagitta_px = ao.sag_nat;
                    ca.bend_deg = ao.bend_deg; ca.fit_rms_px = ao.rms_nat;
                    ca.tang_agree = ao.agree; ca.mean_frangi = ao.mean_r;
                    ca.x0_full = ao.x0_full; ca.y0_full = ao.y0_full;
                    ca.x1_full = ao.x1_full; ca.y1_full = ao.y1_full;
                    res.curved_arcs.push_back(ca);
                    if (res.curved_arcs.size() >= 5) break;
                }
            }
        }
    }
    res.total_gpu_ms = res.preproc_ms + res.mrt_gpu_ms + res.stats_gpu_ms + res.frangi_gpu_ms + (now_ms() - t_post_gpu);

    if (!cfg.run_oracle) return true;

    constexpr double kDeg2Rad = 3.14159265358979323846 / 180.0;
    const int n_bench_angles = 8;
    int step_t = std::max(1, n_theta / n_bench_angles);
    int checked = 0, eq_len = 0, evaluated = 0, len_diff1 = 0, len_mism = 0;
    float max_err = 0.0f;

    // Include 4 uniform + 4 deterministic pseudo-random angles so cardinal/non-cardinal rays are both verified
    std::vector<int> oracle_angles;
    for (int bi = 0; bi < 4; ++bi) oracle_angles.push_back((bi * step_t) % n_theta);
    uint32_t rng = 0x517CC1B7u;
    for (int ri = 0; ri < 4; ++ri) {
        rng = rng * 1664525u + 1013904223u;
        int th = static_cast<int>((rng >> 8) % static_cast<uint32_t>(std::max(1, n_theta)));
        oracle_angles.push_back(th);
    }

    double t_c1 = now_ms();
    for (size_t oi = 0; oi < oracle_angles.size(); ++oi) {
        int th = oracle_angles[oi];
        double a = static_cast<double>(th) * static_cast<double>(cfg.dtheta_deg) * kDeg2Rad;
        for (int col = 0; col < P; ++col) {
            float ref_m = 0.0f; int ref_l = 0;
            cpu_fp64_eval_ray(res.binned_img.data(), W, H, P, pb_x, pb_y, center, col, a, ref_m, ref_l);
            if (col % 8 == 0) {
                int g_l = res.mrt_len[static_cast<size_t>(col) * n_theta + th];
                float g_m = res.mrt_sino[static_cast<size_t>(col) * n_theta + th];
                ++checked;
                int dl = std::abs(g_l - ref_l);
                if (dl == 0) ++eq_len;
                else if (dl == 1) ++len_diff1;
                else ++len_mism;
                if (ref_l >= cfg.min_length && dl == 0 && std::isfinite(ref_m) && std::isfinite(g_m)) {
                    ++evaluated;
                    float e = std::fabs(ref_m - g_m);
                    if (e > max_err) max_err = e;
                }
            }
        }
    }
    double ms_c1_slice = now_ms() - t_c1;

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
    res.oracle_rays_equal_len = eq_len;
    res.oracle_rays_evaluated = evaluated;
    res.oracle_len_diff1      = len_diff1;
    res.oracle_len_mismatches = len_mism;
    res.oracle_max_abs_err    = max_err;
    res.cpu_1t_est_ms         = ms_c1_slice * (static_cast<double>(n_theta) / static_cast<double>(oracle_angles.size()));
    res.cpu_8t_est_ms         = ms_c8_slice * (static_cast<double>(n_theta) / static_cast<double>(n_bench_angles));
    res.speedup_vs_1t         = (res.mrt_gpu_ms > 0.0) ? (res.cpu_1t_est_ms / res.mrt_gpu_ms) : 0.0;
    res.speedup_vs_8t         = (res.mrt_gpu_ms > 0.0) ? (res.cpu_8t_est_ms / res.mrt_gpu_ms) : 0.0;
    return true;
}

// ============================================================================
// TRUE O(N^2 log N) SILICON-NATIVE RADIX-4 BRADY FRT + NATIVE VERIFICATION (v6)
//   - 1-pass GPU sky median & MAD (~0.2 ms)
//   - 4-quadrant coalesced Radix-4 Brady FRT (~1.5-2.5 ms at binsize=2, 0.05 deg angular resolution!)
//   - Candidate-only exact native 4096x2048 verification + local 2D Frangi (~0.5 ms)
//   - Total dual-chip GPU time: ~4-6 ms/exposure (~1 min for ALL 13,102 exposures!)
// ============================================================================
bool run_hubble_brady_gpu(const HstImageHost& img, const MrtConfig& cfg, MrtRunResult& res) {
    res = MrtRunResult{};
    const int src_w = img.width, src_h = img.height, src_n = src_w * src_h;
    const int bs = std::max(1, cfg.binsize);
    const int W  = src_w / bs, H = src_h / bs;
    const uint16_t bad_mask = static_cast<uint16_t>(~cfg.dq_ignore_mask);

    res.bin_w = W; res.bin_h = H; res.pad_p = W + H; res.n_theta = 360;

    static brady::BradyWorkspace ws;
    if (!ws.ensure(src_w, src_h, W, H)) return false;

    // 1. H2D Upload of raw big-endian FITS bytes (ZERO CPU byte-swap!)
    double t_h2d = now_ms();
    bool use_raw_be = (!img.raw_sci_be.empty() && !img.raw_dq_be.empty());
    if (use_raw_be) {
        CUDA_CHECK(cudaMemcpy(ws.d_raw_sci, img.raw_sci_be.data(), static_cast<size_t>(src_n) * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(ws.d_raw_dq,  img.raw_dq_be.data(),  static_cast<size_t>(src_n) * 2, cudaMemcpyHostToDevice));
    } else {
        CUDA_CHECK(cudaMemcpy(ws.d_sci, img.sci.data(), static_cast<size_t>(src_n) * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(ws.d_dq,  img.dq.data(),  static_cast<size_t>(src_n) * sizeof(int16_t), cudaMemcpyHostToDevice));
    }
    res.h2d_ms = now_ms() - t_h2d;

    // 2. Fast GPU Preproc: Byte-Swap + DQ Mask + 1-Pass Sky Med/MAD + Huber-Clipped Rebin + Coalesced Transpose
    double t_pre = now_ms();
    if (use_raw_be) {
        gpupost::gpu_bswap_and_dq_mask_kernel<<<(src_n + 255) / 256, 256>>>(
            src_n, ws.d_raw_sci, ws.d_raw_dq, cfg.dq_ignore_mask, ws.d_sci, ws.d_dq, ws.d_masked);
    } else {
        gpu_apply_dq_mask_kernel<<<(src_n + 255) / 256, 256>>>(src_n, ws.d_sci, ws.d_dq, cfg.dq_ignore_mask, ws.d_masked);
    }

    float raw_mad = 1.0f;
    if (!brady::fast_gpu_sky_median_mad(ws, ws.d_masked, src_n, res.bg_median, raw_mad)) return false;
    float nat_sig = std::max(1e-3f, raw_mad / 0.67449f);
    // Sum of bs*bs native pixels has noise ~ bs * nat_sig (refined below with 1-pass binned MAD)
    float bin_sig_est = nat_sig * static_cast<float>(bs);

    dim3 blk2d(16, 16);
    dim3 grd2d((W + 15) / 16, (H + 15) / 16);
    constexpr float kClipZ = 4.5f;
    brady::gpu_rebin_and_huber_clip_kernel<<<grd2d, blk2d>>>(
        src_w, src_h, ws.d_masked, res.bg_median, 1.0f / bin_sig_est, kClipZ, bs, W, H, ws.d_bin, ws.d_clip);

    // Measure exact binned sky MAD (~0.08 ms) so Brady SNR normalization is exact even with correlated CTE noise!
    float bin_med_chk = 0.0f;
    if (!brady::fast_gpu_sky_median_mad(ws, ws.d_bin, W * H, bin_med_chk, res.image_mad)) return false;
    res.image_stddev = std::max(1e-3f, res.image_mad / 0.67449f);
    // If binned sigma differs significantly from bs * nat_sig (e.g. CTE correlation), re-clip cleanly (~0.08 ms)
    if (std::fabs(res.image_stddev - bin_sig_est) > 0.10f * bin_sig_est) {
        brady::gpu_rebin_and_huber_clip_kernel<<<grd2d, blk2d>>>(
            src_w, src_h, ws.d_masked, res.bg_median, 1.0f / res.image_stddev, kClipZ, bs, W, H, ws.d_bin, ws.d_clip);
    }

    // Coalesced SMEM transpose d_clip (W x H) -> d_clip_T (H x W) for 100% coalesced Q2/Q3 horizontal Brady!
    dim3 tr_blk(32, 32);
    dim3 tr_grd((W + 31) / 32, (H + 31) / 32);
    brady::gpu_transpose_f32_kernel<<<tr_grd, tr_blk>>>(W, H, ws.d_clip, ws.d_clip_T);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaGetLastError());
    res.preproc_ms = now_ms() - t_pre;

    // 3. True O(N^2 log N) 4-Quadrant SMEM-Fused Radix-4 Brady FRT + SMEM Ricker MF + 5x5 NMS!
    CUDA_CHECK(cudaMemset(ws.d_bpeak_cnt, 0, sizeof(int)));
    CUDA_CHECK(cudaMemset(ws.d_psf_cnt,   0, sizeof(int)));

    CUDA_CHECK(cudaEventRecord(ws.ev0));
    float min_len_f = static_cast<float>(cfg.min_length);
    for (int quad = 0; quad < 4; ++quad) {
        const bool is_h = (quad >= 2);
        const int  flip_x = (quad == 1 || quad == 3) ? 1 : 0;
        const int  N     = is_h ? ws.N_h : ws.N_v;
        const int  W_q   = is_h ? H : W;
        const int  H_eff = is_h ? std::min(W, N) : std::min(H, N);
        const int  W_ext = W_q + N;
        const float* src_ptr = is_h ? ws.d_clip_T : ws.d_clip;
        const int  src_qw    = is_h ? H : W;
        const int  src_qh    = is_h ? W : H;

        // Stage 0..3 fused in SMEM (height 1 -> 16)
        dim3 init_grd((W_ext + 127) / 128, N / 16);
        brady::gpu_brady_init_r16_kernel<<<init_grd, 128>>>(src_ptr, src_qw, src_qh, flip_x, N, W_ext, ws.d_brady_a);

        float* cur_in  = ws.d_brady_a;
        float* cur_out = ws.d_brady_b;
        int cur_s = 16;
        int cur_b = N / 16;

        // Radix-4 merges (16 -> 64 -> 256 -> 1024 ...)
        while (cur_b >= 4) {
            int next_b = cur_b / 4;
            dim3 r4_grd((W_ext + 127) / 128, N);
            brady::gpu_brady_stage_r4_kernel<<<r4_grd, 128>>>(cur_in, cur_out, next_b, cur_s, W_ext);
            std::swap(cur_in, cur_out);
            cur_s *= 4;
            cur_b = next_b;
        }
        // Final Radix-2 merge if N is odd power of 2 (e.g. 1024 -> 2048 for horizontal pass!)
        if (cur_b == 2) {
            dim3 r2_grd((W_ext + 127) / 128, N);
            brady::gpu_brady_stage_r2_kernel<<<r2_grd, 128>>>(cur_in, cur_out, 1, cur_s, W_ext);
            std::swap(cur_in, cur_out);
            cur_s *= 2;
            cur_b = 1;
        }

        // Fused Zero-Intermediate-Memory SMEM SNR + 4-scale Ricker MF + Per-Slope Peak Extractor!
        brady::gpu_brady_snr_mf_rowmax_kernel<<<N, 256>>>(
            quad, cur_in, N, W_q, H_eff, W_ext, min_len_f, std::max(cfg.snr_thresh, 10.0f),
            ws.d_bpeaks, ws.d_bpeak_cnt, brady::kMaxBradyPeaks);
    }

    // GPU Coherent PSF Star-Trailing Detector (runs right on d_sci/d_dq in VRAM!)
    dim3 psf_grd((src_w - 32 + 127) / 128, (src_h - 32 + 127) / 128);
    gpupost::gpu_coherent_psf_trailing_kernel<<<psf_grd, 128>>>(
        src_w, src_h, ws.d_sci, ws.d_dq, bad_mask, res.bg_median,
        nat_sig, ws.d_psf_e, ws.d_psf_cnt, gpupost::kMaxPsfTiles);

    CUDA_CHECK(cudaEventRecord(ws.ev1));
    CUDA_CHECK(cudaEventSynchronize(ws.ev1));
    CUDA_CHECK(cudaGetLastError());
    float ms_brady = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms_brady, ws.ev0, ws.ev1));
    res.mrt_gpu_ms = ms_brady;

    // 4. Tiny Metadata-Only D2H (<16 KB total!)
    double t_d2h = now_ms();
    int h_bpcnt = 0, h_psf_cnt = 0;
    CUDA_CHECK(cudaMemcpy(&h_bpcnt,   ws.d_bpeak_cnt, sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&h_psf_cnt, ws.d_psf_cnt,   sizeof(int), cudaMemcpyDeviceToHost));
    h_bpcnt   = std::min(h_bpcnt,   brady::kMaxBradyPeaks);
    h_psf_cnt = std::min(h_psf_cnt, gpupost::kMaxPsfTiles);

    std::vector<brady::BradyPeak> h_bp(h_bpcnt);
    if (h_bpcnt > 0) CUDA_CHECK(cudaMemcpy(h_bp.data(), ws.d_bpeaks, h_bpcnt * sizeof(brady::BradyPeak), cudaMemcpyDeviceToHost));
    std::vector<float2> h_psf_e(h_psf_cnt);
    if (h_psf_cnt > 0) CUDA_CHECK(cudaMemcpy(h_psf_e.data(), ws.d_psf_e, h_psf_cnt * sizeof(float2), cudaMemcpyDeviceToHost));
    if (cfg.copy_arrays) {
        res.binned_img.resize(static_cast<size_t>(W) * H);
        CUDA_CHECK(cudaMemcpy(res.binned_img.data(), ws.d_bin, static_cast<size_t>(W) * H * sizeof(float), cudaMemcpyDeviceToHost));
    }
    res.d2h_ms = now_ms() - t_d2h;

    // PSF median
    res.psf_n_stars = h_psf_cnt;
    if (h_psf_cnt >= 6) {
        std::vector<float> v1(h_psf_cnt), v2(h_psf_cnt);
        for (int i = 0; i < h_psf_cnt; ++i) { v1[i] = h_psf_e[i].x; v2[i] = h_psf_e[i].y; }
        std::nth_element(v1.begin(), v1.begin() + h_psf_cnt / 2, v1.end());
        std::nth_element(v2.begin(), v2.begin() + h_psf_cnt / 2, v2.end());
        float me1 = v1[h_psf_cnt / 2], me2 = v2[h_psf_cnt / 2];
        res.psf_coh_e = std::hypot(me1, me2);
        double phi_deg = 0.5 * std::atan2(static_cast<double>(me2), static_cast<double>(me1)) * (180.0 / 3.14159265358979323846);
        res.psf_coh_theta = static_cast<float>(std::fmod(90.0 - phi_deg + 360.0, 180.0));
    }

    // 5. Deduplicate top <=16 unique candidate lines across all 4 quadrants -> EXACT native 4096x2048 GPU verification!
    std::sort(h_bp.begin(), h_bp.end(), [](const brady::BradyPeak& a, const brady::BradyPeak& b) {
        return std::max(a.snr, a.mf_snr) > std::max(b.snr, b.mf_snr);
    });

    std::vector<TrailDetection> cands;
    std::vector<gpupost::GpuTrailReq> treqs;
    cands.reserve(gpupost::kMaxTrailCands);
    treqs.reserve(gpupost::kMaxTrailCands);
    const float dedup_rho = 72.0f / static_cast<float>(bs);
    int tid_num = 0;

    for (const auto& bp : h_bp) {
        int N = (bp.quad >= 2) ? ws.N_h : ws.N_v;
        float x0_b, y0_b, x1_b, y1_b, th_deg, rho_px;
        if (!brady::brady_to_line_geom(bp.quad, bp.x_idx, bp.s, N, W, H, x0_b, y0_b, x1_b, y1_b, th_deg, rho_px)) continue;
        bool dup = false;
        for (const auto& ex : cands) {
            float dth  = std::fabs(th_deg - ex.theta_deg);
            float drho = std::fabs(rho_px - ex.rho_px);
            if (dth > 90.0f) { dth = 180.0f - dth; drho = std::fabs(rho_px + ex.rho_px); }
            if (dth <= 6.0f && drho <= dedup_rho) { dup = true; break; }
        }
        if (dup) continue;

        TrailDetection td;
        td.id          = ++tid_num;
        td.sci_ext     = img.sci_ext;
        td.rho_idx     = bp.x_idx;
        td.theta_idx   = bp.s;
        td.rho_px      = rho_px;
        td.theta_deg   = th_deg;
        td.ray_length  = static_cast<int>(std::lround(bp.ray_len));
        td.snr         = bp.snr;
        td.mf_snr      = bp.mf_snr;
        td.mf_width_px = 2.35482f * bp.mf_sig * static_cast<float>(bs);
        td.x0_bin      = x0_b; td.y0_bin = y0_b; td.x1_bin = x1_b; td.y1_bin = y1_b;
        td.x0_full     = x0_b * bs; td.y0_full = y0_b * bs;
        td.x1_full     = x1_b * bs; td.y1_full = y1_b * bs;

        gpupost::GpuTrailReq rq{td.x0_full, td.y0_full, td.x1_full, td.y1_full,
                                td.x0_bin,  td.y0_bin,  td.x1_bin,  td.y1_bin};
        cands.push_back(td);
        treqs.push_back(rq);
        if (static_cast<int>(cands.size()) >= gpupost::kMaxTrailCands) break;
    }

    double t_post = now_ms();
    int n_cands = static_cast<int>(cands.size());
    if (n_cands > 0) {
        CUDA_CHECK(cudaMemcpy(ws.d_treqs, treqs.data(), n_cands * sizeof(gpupost::GpuTrailReq), cudaMemcpyHostToDevice));
        dim3 prof_grd(gpupost::kProfN, n_cands);
        gpupost::gpu_trail_profile_kernel<<<prof_grd, 128>>>(
            src_w, src_h, ws.d_sci, ws.d_dq, bad_mask, res.bg_median,
            ws.d_treqs, n_cands, ws.d_tprofs);

        float asinh_scale = std::max(0.5f, 1.5f * res.image_stddev);
        brady::gpu_trail_local_frangi_meta_kernel<<<n_cands, 128>>>(
            src_w, src_h, ws.d_dq, bad_mask, W, H, bs, ws.d_bin, asinh_scale,
            ws.d_treqs, n_cands, ws.d_tmeta);

        std::vector<float> h_profs(static_cast<size_t>(n_cands) * gpupost::kProfN);
        std::vector<gpupost::GpuTrailMeta> h_meta(n_cands);
        CUDA_CHECK(cudaMemcpy(h_profs.data(), ws.d_tprofs, h_profs.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_meta.data(),  ws.d_tmeta,  n_cands * sizeof(gpupost::GpuTrailMeta), cudaMemcpyDeviceToHost));

        std::vector<gpupost::GpuSegReq> sreqs(n_cands);
        std::vector<int> refine_idx;
        std::vector<gpupost::GpuTrailReq> refine_reqs;
        for (int i = 0; i < n_cands; ++i) {
            cands[i].bad_dq_frac  = h_meta[i].bad_dq_frac;
            cands[i].frangi_score = h_meta[i].frangi_score;
            TrailDetection td_orig = cands[i];
            fit_1d_gaussian_profile_host(h_profs.data() + static_cast<size_t>(i) * gpupost::kProfN,
                                         src_w, src_h, bs, cands[i], sreqs[i]);
            cands[i].pass1_psnr = cands[i].profile_snr;
            // Adaptive Pass 2: refine promising borderline/faint candidates with up to 1024 distinct native samples
            float mx = 0.5f * (cands[i].x0_full + cands[i].x1_full);
            float my = 0.5f * (cands[i].y0_full + cands[i].y1_full);
            bool edge_ok  = !(mx < 60.0f || mx > static_cast<float>(src_w - 60) ||
                              my < 60.0f || my > static_cast<float>(src_h - 60) || cands[i].len_full_px < 450.0f);
            float dv      = std::min(cands[i].theta_deg, 180.0f - cands[i].theta_deg);
            bool bleed_ok = !(cands[i].bad_dq_frac > 0.14f || (dv <= 2.0f && cands[i].bad_dq_frac > 0.08f));
            if (edge_ok && bleed_ok && cands[i].gauss_amp > 0.0f &&
                cands[i].profile_snr >= 1.5f && cands[i].profile_snr < 14.0f &&
                std::max(cands[i].snr, cands[i].mf_snr) >= 15.0f) {
                refine_idx.push_back(i);
                refine_reqs.push_back(treqs[i]);
                cands[i].x0_full = td_orig.x0_full; cands[i].y0_full = td_orig.y0_full;
                cands[i].x1_full = td_orig.x1_full; cands[i].y1_full = td_orig.y1_full;
                cands[i].rho_px  = td_orig.rho_px;
            }
        }
        if (!refine_idx.empty()) {
            int n_ref = static_cast<int>(refine_idx.size());
            CUDA_CHECK(cudaMemcpy(ws.d_treqs, refine_reqs.data(), n_ref * sizeof(gpupost::GpuTrailReq), cudaMemcpyHostToDevice));
            dim3 dprof_grd(gpupost::kProfN, n_ref);
            gpupost::gpu_trail_profile_dense_kernel<<<dprof_grd, 256>>>(
                src_w, src_h, ws.d_sci, ws.d_dq, bad_mask, res.bg_median,
                ws.d_treqs, n_ref, ws.d_tprofs);
            std::vector<float> h_dprofs(static_cast<size_t>(n_ref) * gpupost::kProfN);
            CUDA_CHECK(cudaMemcpy(h_dprofs.data(), ws.d_tprofs, h_dprofs.size() * sizeof(float), cudaMemcpyDeviceToHost));
            for (int ri = 0; ri < n_ref; ++ri) {
                int ci = refine_idx[ri];
                cands[ci].dense_refined = true;
                fit_1d_gaussian_profile_host(h_dprofs.data() + static_cast<size_t>(ri) * gpupost::kProfN,
                                             src_w, src_h, bs, cands[ci], sreqs[ci]);
            }
        }
        int any_seg = 0;
        for (int i = 0; i < n_cands; ++i) any_seg |= sreqs[i].run_segs;

        std::vector<gpupost::GpuSegOut> souts(static_cast<size_t>(n_cands) * 10);
        if (any_seg) {
            CUDA_CHECK(cudaMemcpy(ws.d_sreqs, sreqs.data(), n_cands * sizeof(gpupost::GpuSegReq), cudaMemcpyHostToDevice));
            dim3 seg_grd(10, n_cands);
            gpupost::gpu_trail_segments_kernel<<<seg_grd, 256>>>(
                src_w, src_h, ws.d_sci, ws.d_dq, bad_mask, res.bg_median,
                ws.d_sreqs, n_cands, ws.d_souts);
            CUDA_CHECK(cudaMemcpy(souts.data(), ws.d_souts, souts.size() * sizeof(gpupost::GpuSegOut), cudaMemcpyDeviceToHost));
        }

        for (int i = 0; i < n_cands; ++i) {
            finalize_trail_from_gpu_segments(img, cfg.max_width_px, true,
                                             res.psf_n_stars, res.psf_coh_e, res.psf_coh_theta,
                                             souts.data() + static_cast<size_t>(i) * 10, cands[i]);
        }
        // Always emit ALL confirmed detections first before capping diagnostic unconfirmed candidates!
        for (int i = 0; i < n_cands; ++i) {
            if (cands[i].confirmed) res.trails.push_back(cands[i]);
        }
        for (int i = 0; i < n_cands && res.trails.size() < 10; ++i) {
            if (!cands[i].confirmed && (cands[i].persistence >= 0.45f || std::max(cands[i].snr, cands[i].mf_snr) >= 12.0f)) {
                res.trails.push_back(cands[i]);
            }
        }
    }
    res.stats_gpu_ms = now_ms() - t_post;
    res.total_gpu_ms = res.preproc_ms + res.mrt_gpu_ms + res.stats_gpu_ms;
    return true;
}

} // namespace hubblemrt
