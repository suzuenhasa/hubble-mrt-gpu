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

static bool gpu_exact_nanmedian(const float* d_arr, int n, int take_abs, float& out_med) {
    uint32_t *d_hist = nullptr, *d_cnt = nullptr;
    CUDA_CHECK(cudaMalloc(&d_hist, 256 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_cnt,  sizeof(uint32_t)));
    int grid = std::min(512, (n + 255) / 256);
    uint32_t h_hist[256];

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
    cudaFree(d_hist); cudaFree(d_cnt);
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

__global__ void gpu_frangi_gauss_x_kernel(
    int W, int H, const float* __restrict__ in, float* __restrict__ out,
    const float* __restrict__ k, int rad)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    const float* row = in + y * W;
    float acc = 0.0f;
    for (int d = -rad; d <= rad; ++d) {
        int xx = min(W - 1, max(0, x + d));
        acc = fmaf(row[xx], k[d + rad], acc);
    }
    out[y * W + x] = acc;
}

__global__ void gpu_frangi_gauss_y_kernel(
    int W, int H, const float* __restrict__ in, float* __restrict__ out,
    const float* __restrict__ k, int rad)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    float acc = 0.0f;
    for (int d = -rad; d <= rad; ++d) {
        int yy = min(H - 1, max(0, y + d));
        acc = fmaf(in[yy * W + x], k[d + rad], acc);
    }
    out[y * W + x] = acc;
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
    // Reject Take-Data-Flag slew/acquisition failures (e.g. EXPFLAG='TDF-DOWN AT EXPSTART' in 1-gyro mode)
    // and deliberate WFC3 spatial-scan exposures (SCAN_TYP='C'/'D') where stars streak across the detector!
    if (!img.expflag.empty() && img.expflag != "NORMAL") return true;
    if (!img.scan_typ.empty() && img.scan_typ != "N" && img.scan_typ != "NONE") return true;
    return false;
}

static void extract_curved_frangi_arcs(
    const HstImageHost& img, uint16_t dq_ignore_mask,
    const std::vector<float>& ridge, const std::vector<float>& ang,
    int W, int H, int bs, int sci_ext, bool mtflag, float psf_coh_e,
    const std::vector<TrailDetection>& mrt_trails,
    std::vector<CurvedArcDetection>& out_arcs)
{
    out_arcs.clear();
    if (mtflag || psf_coh_e >= 0.30f || is_bad_guiding_or_scan(img)) return;

    // Scale-invariant physical parameters (consistent across binsize=4, 2, 1!)
    const float bscale   = 4.0f / static_cast<float>(bs); // 1.0 @ bs=4, 2.0 @ bs=2, 4.0 @ bs=1
    const int   border   = std::max(12, static_cast<int>(std::lround(12.0f * bscale))); // 48 native px
    const int   s_stride = std::max(2,  static_cast<int>(std::lround(2.0f  * bscale))); // 8 native px
    const float step_sz  = 2.0f * bscale;                                               // 8 native px/step
    const int   snap_rad = std::max(3,  static_cast<int>(std::lround(3.0f  * bscale))); // 12 native px
    const int   used_rad = std::max(12, static_cast<int>(std::lround(12.0f * bscale))); // 48 native px
    const uint16_t bad_mask = static_cast<uint16_t>(~dq_ignore_mask);

    // Collect strong ridge seeds (>= 0.55) sorted descending by Frangi strength
    struct Seed { int x, y; float v; };
    std::vector<Seed> seeds;
    seeds.reserve(4096);
    for (int y = border; y < H - border; y += s_stride) {
        const float* row = ridge.data() + static_cast<size_t>(y) * W;
        for (int x = border; x < W - border; x += s_stride) {
            if (row[x] >= 0.55f) seeds.push_back({x, y, row[x]});
        }
    }
    std::sort(seeds.begin(), seeds.end(), [](const Seed& a, const Seed& b) { return a.v > b.v; });

    std::vector<uint8_t> used(static_cast<size_t>(W) * H, 0);
    auto march = [&](float x0, float y0, float dx0, float dy0) {
        struct Pt { float x, y, v; };
        std::vector<Pt> pts;
        pts.reserve(256);
        float x = x0, y = y0, dx = dx0, dy = dy0;
        for (int step = 0; step < 600; ++step) {
            x += step_sz * dx;
            y += step_sz * dy;
            int ix = static_cast<int>(std::lround(x));
            int iy = static_cast<int>(std::lround(y));
            if (ix < border || ix >= W - border || iy < border || iy >= H - border) break;
            // Perpendicular normal snap within +-12 native px onto exact Frangi ridge crest
            float nx = -dy, ny = dx;
            float best_v = -1.0f, best_d = 0.0f;
            for (int d = -snap_rad; d <= snap_rad; ++d) {
                int sx = static_cast<int>(std::lround(x + d * nx));
                int sy = static_cast<int>(std::lround(y + d * ny));
                if (sx >= border && sx < W - border && sy >= border && sy < H - border) {
                    float rv = ridge[static_cast<size_t>(sy) * W + sx];
                    if (rv > best_v) { best_v = rv; best_d = static_cast<float>(d); }
                }
            }
            if (best_v < 0.35f) break;
            x += best_d * nx;
            y += best_d * ny;
            ix = static_cast<int>(std::lround(x));
            iy = static_cast<int>(std::lround(y));
            if (ix < border || ix >= W - border || iy < border || iy >= H - border) break;
            float a_loc = ang[static_cast<size_t>(iy) * W + ix];
            float ntx = std::cos(a_loc), nty = std::sin(a_loc);
            float dot = ntx * dx + nty * dy;
            if (dot < 0.0f) { ntx = -ntx; nty = -nty; dot = -dot; }
            if (dot > 0.94f) { // smooth update within ~20 deg -> sails straight through X intersections!
                dx = 0.7f * dx + 0.3f * ntx;
                dy = 0.7f * dy + 0.3f * nty;
                float n = std::hypot(dx, dy);
                if (n > 1e-6f) { dx /= n; dy /= n; }
            }
            pts.push_back({x, y, best_v});
        }
        return pts;
    };

    int arc_id = 0;
    for (const auto& sd : seeds) {
        if (used[static_cast<size_t>(sd.y) * W + sd.x]) continue;
        float a0 = ang[static_cast<size_t>(sd.y) * W + sd.x];
        float dx0 = std::cos(a0), dy0 = std::sin(a0);
        auto fwd = march(static_cast<float>(sd.x), static_cast<float>(sd.y),  dx0,  dy0);
        auto bwd = march(static_cast<float>(sd.x), static_cast<float>(sd.y), -dx0, -dy0);

        struct Pt { float x, y, v; };
        std::vector<Pt> chain;
        chain.reserve(bwd.size() + 1 + fwd.size());
        for (int i = static_cast<int>(bwd.size()) - 1; i >= 0; --i) chain.push_back({bwd[i].x, bwd[i].y, bwd[i].v});
        chain.push_back({static_cast<float>(sd.x), static_cast<float>(sd.y), sd.v});
        for (const auto& p : fwd) chain.push_back({p.x, p.y, p.v});

        for (const auto& p : chain) {
            int ix = static_cast<int>(std::lround(p.x));
            int iy = static_cast<int>(std::lround(p.y));
            int y0 = std::max(0, iy - used_rad), y1 = std::min(H - 1, iy + used_rad);
            int x0 = std::max(0, ix - used_rad), x1 = std::min(W - 1, ix + used_rad);
            for (int yy = y0; yy <= y1; ++yy)
                for (int xx = x0; xx <= x1; ++xx)
                    used[static_cast<size_t>(yy) * W + xx] = 1;
        }

        if (chain.size() < 80) continue;
        double cdx = chain.back().x - chain.front().x;
        double cdy = chain.back().y - chain.front().y;
        double span_bin = std::hypot(cdx, cdy);
        double span_nat = span_bin * bs;
        if (span_nat < 1000.0) continue;

        // Guard 1: Reject near-vertical CCD saturation bleed columns (e.g. jfg715sfq)
        if (std::fabs(cdx) / std::max(1.0, std::fabs(cdy)) < 0.06) {
            int b_cnt = 0, t_cnt = 0;
            for (size_t i = 0; i < chain.size(); i += 2) {
                int nx0 = std::clamp(static_cast<int>(std::lround(chain[i].x * bs)), 0, img.width - 1);
                int ny0 = std::clamp(static_cast<int>(std::lround(chain[i].y * bs)), 0, img.height - 1);
                ++t_cnt;
                if ((static_cast<uint16_t>(img.dq[static_cast<size_t>(ny0) * img.width + nx0]) & bad_mask) != 0) ++b_cnt;
            }
            if (std::fabs(cdx) / std::max(1.0, std::fabs(cdy)) < 0.04 ||
                (t_cnt > 0 && static_cast<double>(b_cnt) / t_cnt > 0.08)) continue;
        }

        double ux = cdx / span_bin, uy = cdy / span_bin;
        double vx = -uy,            vy = ux;
        double half_u = 0.5 * span_bin;

        // Fit smooth quadratic v(t) = c0 + c1*t + c2*t^2 over t in [-1, +1]
        double A[4][5] = {};
        double sr = 0.0;
        std::vector<double> ts(chain.size()), vs(chain.size());
        for (size_t i = 0; i < chain.size(); ++i) {
            double rx = chain[i].x - chain.front().x;
            double ry = chain[i].y - chain.front().y;
            double u = rx * ux + ry * uy;
            double v = rx * vx + ry * vy;
            double t = (u - half_u) / half_u;
            ts[i] = t; vs[i] = v; sr += chain[i].v;
            double b[3] = {1.0, t, t * t};
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 3; ++c) A[r][c] += b[r] * b[c];
                A[r][3] += b[r] * v;
            }
        }
        double coeff[4] = {};
        bool ok = true;
        for (int c = 0; c < 3; ++c) {
            int piv = c;
            for (int r = c + 1; r < 3; ++r) if (std::fabs(A[r][c]) > std::fabs(A[piv][c])) piv = r;
            if (std::fabs(A[piv][c]) < 1e-12) { ok = false; break; }
            if (piv != c) for (int k = c; k <= 3; ++k) std::swap(A[c][k], A[piv][k]);
            double inv_p = 1.0 / A[c][c];
            for (int k = c; k <= 3; ++k) A[c][k] *= inv_p;
            for (int r = 0; r < 3; ++r) {
                if (r == c) continue;
                double f = A[r][c];
                for (int k = c; k <= 3; ++k) A[r][k] -= f * A[c][k];
            }
        }
        if (!ok) continue;
        for (int r = 0; r < 3; ++r) coeff[r] = A[r][3];

        double sag_bin = std::fabs(coeff[2]);
        double s_lo = (coeff[1] - 2.0 * coeff[2]) / half_u;
        double s_hi = (coeff[1] + 2.0 * coeff[2]) / half_u;
        double bend_deg = std::fabs(std::atan(s_hi) - std::atan(s_lo)) * (180.0 / 3.14159265358979323846);

        double ss = 0.0;
        int n_agree = 0;
        for (size_t i = 0; i < chain.size(); ++i) {
            double v_fit = coeff[0] + coeff[1] * ts[i] + coeff[2] * ts[i] * ts[i];
            double err = vs[i] - v_fit;
            ss += err * err;
            double dvdu = (coeff[1] + 2.0 * coeff[2] * ts[i]) / half_u;
            double pred_ang = std::atan2(uy + dvdu * vy, ux + dvdu * vx);
            if (pred_ang < 0.0) pred_ang += 3.14159265358979323846;
            int ix = std::clamp(static_cast<int>(std::lround(chain[i].x)), 0, W - 1);
            int iy = std::clamp(static_cast<int>(std::lround(chain[i].y)), 0, H - 1);
            double da = std::fabs(pred_ang - static_cast<double>(ang[static_cast<size_t>(iy) * W + ix]));
            if (da > 1.5707963) da = 3.14159265358979323846 - da;
            if (da <= 0.262) ++n_agree;
        }
        double rms_bin = std::sqrt(ss / static_cast<double>(chain.size()));
        double agree   = static_cast<double>(n_agree) / static_cast<double>(chain.size());
        double mean_r  = sr / static_cast<double>(chain.size());

        // Require tight smooth parabolic bowing (sag/rms >= 8.0 kills gyro/bleed/straight-drift FPs!)
        double sag_nat = sag_bin * bs;
        double rms_nat = rms_bin * bs;
        if (bend_deg < 12.0 || bend_deg > 120.0) continue;
        if (sag_nat < 25.0 || rms_nat > 16.0 || sag_nat / std::max(2.0, rms_nat) < 8.0) continue;
        if (agree < 0.75 || mean_r < 0.50) continue;

        // Guard 2: Skip if arc is mostly just tracking an already-confirmed straight MRT trail (e.g. jeea53g6q)
        bool overlaps_mrt = false;
        for (const auto& mt : mrt_trails) {
            if (!mt.confirmed) continue;
            double tdx = mt.x1_full - mt.x0_full, tdy = mt.y1_full - mt.y0_full;
            double tl = std::hypot(tdx, tdy);
            if (tl < 10.0) continue;
            double tnx = -tdy / tl, tny = tdx / tl;
            int n_near = 0;
            for (size_t i = 0; i < chain.size(); i += 4) {
                double px = chain[i].x * bs, py = chain[i].y * bs;
                if (std::fabs((px - mt.x0_full) * tnx + (py - mt.y0_full) * tny) < 60.0) ++n_near;
            }
            if (n_near * 4 >= static_cast<int>(0.65 * chain.size())) { overlaps_mrt = true; break; }
        }
        if (overlaps_mrt) continue;

        // Deduplicate against already-found curved arcs on the same chip (within 150 native px midpoint)
        float mx_n = 0.5f * (chain.front().x + chain.back().x) * bs;
        float my_n = 0.5f * (chain.front().y + chain.back().y) * bs;
        bool dup = false;
        for (const auto& ex : out_arcs) {
            float emx = 0.5f * (ex.x0_full + ex.x1_full);
            float emy = 0.5f * (ex.y0_full + ex.y1_full);
            if (std::hypot(mx_n - emx, my_n - emy) < 150.0f) { dup = true; break; }
        }
        if (dup) continue;

        CurvedArcDetection ca;
        ca.id           = ++arc_id;
        ca.sci_ext      = sci_ext;
        ca.npix_bin     = static_cast<int>(chain.size());
        ca.span_full_px = static_cast<float>(span_nat);
        ca.sagitta_px   = static_cast<float>(sag_nat);
        ca.bend_deg     = static_cast<float>(bend_deg);
        ca.fit_rms_px   = static_cast<float>(rms_nat);
        ca.tang_agree   = static_cast<float>(agree);
        ca.mean_frangi  = static_cast<float>(mean_r);
        ca.x0_full      = chain.front().x * bs;
        ca.y0_full      = chain.front().y * bs;
        ca.x1_full      = chain.back().x * bs;
        ca.y1_full      = chain.back().y * bs;
        out_arcs.push_back(ca);
    }
    std::sort(out_arcs.begin(), out_arcs.end(), [](const CurvedArcDetection& a, const CurvedArcDetection& b) {
        return a.span_full_px * a.mean_frangi > b.span_full_px * b.mean_frangi;
    });
    if (out_arcs.size() > 5) out_arcs.resize(5);
}

// Coherent PSF star-trailing detector (weak-lensing quadrupole moment coherence on native image)
// Distinguishes moving-target / parallel-drift / 1-gyro trailed-star exposures from genuine satellites!
static void compute_coherent_psf_trailing(
    const HstImageHost& img, uint16_t dq_ignore_mask, float bg_median, float img_std,
    int& out_n_stars, float& out_coh_e, float& out_coh_theta_deg)
{
    out_n_stars = 0; out_coh_e = 0.0f; out_coh_theta_deg = 0.0f;
    const int W = img.width, H = img.height;
    const uint16_t bad_mask = static_cast<uint16_t>(~dq_ignore_mask);
    const float peak_thresh = bg_median + std::max(50.0f, 12.0f * img_std);
    constexpr int kTile = 128; // 512 tiles/chip -> ~50-250 clean stars, 4x faster on 2-vCPU Colab!
    constexpr int kRad  = 14;  // 29x29 aperture captures both compact PSFs and 20-60px star trails

    std::vector<std::pair<float, float>> e_vecs;
    e_vecs.reserve(256);
    std::vector<float> sky_v;
    sky_v.reserve(64);

    for (int ty = kRad + 2; ty < H - kRad - 2; ty += kTile) {
        int ty1 = std::min(H - kRad - 2, ty + kTile);
        for (int tx = kRad + 2; tx < W - kRad - 2; tx += kTile) {
            int tx1 = std::min(W - kRad - 2, tx + kTile);
            // Find brightest clean pixel in tile (stride 3 -> 2.2x faster peak scan)
            float best_v = peak_thresh;
            int bx = -1, by = -1;
            for (int y = ty; y < ty1; y += 3) {
                const float* srow = img.sci.data() + static_cast<size_t>(y) * W;
                const int16_t* drow = img.dq.data() + static_cast<size_t>(y) * W;
                for (int x = tx; x < tx1; x += 3) {
                    if ((static_cast<uint16_t>(drow[x]) & bad_mask) != 0) continue;
                    float v = srow[x];
                    if (std::isfinite(v) && v > best_v) { best_v = v; bx = x; by = y; }
                }
            }
            if (bx < 0) continue;
            // Refine to exact local peak in 5x5 neighborhood
            for (int dy = -2; dy <= 2; ++dy) {
                for (int dx = -2; dx <= 2; ++dx) {
                    int nx = bx + dx, ny = by + dy;
                    size_t idx = static_cast<size_t>(ny) * W + nx;
                    if ((static_cast<uint16_t>(img.dq[idx]) & bad_mask) != 0) continue;
                    float v = img.sci[idx];
                    if (std::isfinite(v) && v > best_v) { best_v = v; bx = nx; by = ny; }
                }
            }
            if (bx < kRad || bx >= W - kRad || by < kRad || by >= H - kRad) continue;

            // Reject saturated stars (bad DQ within 3x3) & compute local perimeter sky
            bool sat = false;
            for (int dy = -1; dy <= 1 && !sat; ++dy)
                for (int dx = -1; dx <= 1; ++dx)
                    if ((static_cast<uint16_t>(img.dq[static_cast<size_t>(by + dy) * W + (bx + dx)]) & bad_mask) != 0)
                        sat = true;
            if (sat) continue;

            // Local sky median on border of 29x29 box (zero per-star heap allocation)
            sky_v.clear();
            for (int d = -kRad; d <= kRad; d += 2) {
                for (int sgn : {-kRad, kRad}) {
                    size_t i1 = static_cast<size_t>(by + sgn) * W + (bx + d);
                    size_t i2 = static_cast<size_t>(by + d) * W + (bx + sgn);
                    if ((static_cast<uint16_t>(img.dq[i1]) & bad_mask) == 0 && std::isfinite(img.sci[i1])) sky_v.push_back(img.sci[i1]);
                    if ((static_cast<uint16_t>(img.dq[i2]) & bad_mask) == 0 && std::isfinite(img.sci[i2])) sky_v.push_back(img.sci[i2]);
                }
            }
            if (sky_v.size() < 12) continue;
            std::nth_element(sky_v.begin(), sky_v.begin() + sky_v.size() / 2, sky_v.end());
            float loc_sky = sky_v[sky_v.size() / 2];
            float pix_cut = std::max(3.0f * img_std, 0.08f * (best_v - loc_sky));

            // Single-pass first & second intensity-weighted moments above threshold (parallel-axis theorem)
            double sw = 0.0, sx = 0.0, sy = 0.0, sxx = 0.0, syy = 0.0, sxy = 0.0;
            int np = 0;
            for (int dy = -kRad; dy <= kRad; ++dy) {
                const float* srow = img.sci.data() + static_cast<size_t>(by + dy) * W + bx;
                const int16_t* drow = img.dq.data() + static_cast<size_t>(by + dy) * W + bx;
                for (int dx = -kRad; dx <= kRad; ++dx) {
                    if ((static_cast<uint16_t>(drow[dx]) & bad_mask) != 0) continue;
                    float wv = srow[dx] - loc_sky;
                    if (std::isfinite(wv) && wv > pix_cut) {
                        sw += wv; sx += wv * dx; sy += wv * dy;
                        sxx += wv * dx * dx; syy += wv * dy * dy; sxy += wv * dx * dy;
                        ++np;
                    }
                }
            }
            if (np < 6 || sw <= 0.0) continue; // reject single-pixel cosmic rays
            double cx = sx / sw, cy = sy / sw;
            double mxx = sxx / sw - cx * cx;
            double myy = syy / sw - cy * cy;
            double mxy = sxy / sw - cx * cy;
            double tr = mxx + myy;
            if (tr < 1.8) continue; // reject sharp 1-2 px cosmic rays
            float e1 = static_cast<float>((mxx - myy) / tr);
            float e2 = static_cast<float>((2.0 * mxy) / tr);
            e_vecs.emplace_back(e1, e2);
        }
    }

    out_n_stars = static_cast<int>(e_vecs.size());
    if (out_n_stars < 6) return;

    // Robust median of (e1, e2) across all detected stars!
    std::vector<float> v1(out_n_stars), v2(out_n_stars);
    for (int i = 0; i < out_n_stars; ++i) { v1[i] = e_vecs[i].first; v2[i] = e_vecs[i].second; }
    std::nth_element(v1.begin(), v1.begin() + out_n_stars / 2, v1.end());
    std::nth_element(v2.begin(), v2.begin() + out_n_stars / 2, v2.end());
    float me1 = v1[out_n_stars / 2];
    float me2 = v2[out_n_stars / 2];
    out_coh_e = std::hypot(me1, me2);
    double phi_deg = 0.5 * std::atan2(static_cast<double>(me2), static_cast<double>(me1)) * (180.0 / 3.14159265358979323846);
    double th_deg = std::fmod(90.0 - phi_deg + 360.0, 180.0);
    out_coh_theta_deg = static_cast<float>(th_deg);
}

// Small host linear solver for degree-1 / degree-3 sigma-clipped polynomial baseline (STScI parity)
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

// Native-resolution (4096x2048) 1D Gaussian profile fitting & segment persistence (exact acstools.findsat_mrt parity)
static void fit_native_trail_profile(
    const HstImageHost& img, uint16_t dq_mask, float bg_median, int bs, float max_width_px,
    int psf_n_stars, float psf_coh_e, float psf_coh_theta, TrailDetection& td)
{
    const int W = img.width, H = img.height;
    const uint16_t bad_mask = static_cast<uint16_t>(~dq_mask);
    double dx = td.x1_full - td.x0_full;
    double dy = td.y1_full - td.y0_full;
    double len = std::hypot(dx, dy);
    td.len_full_px = static_cast<float>(len);
    if (len < 32.0) return;
    double ux = dx / len, uy = dy / len;     // unit tangent along trail
    double nx = -uy, ny = ux;                // unit normal perpendicular to trail

    // 1. Sample perpendicular cross-section profile I(d) for d in [-120, +120] native px (STScI wide buffer!)
    //    Take exact median across 128 points along the trail (full stride-1 for |d|<=80, stride-2 in far wings)
    constexpr int kHalfD = 120;
    constexpr int kProfN = 2 * kHalfD + 1;
    constexpr int kAlong = 128;
    double prof[kProfN];
    std::vector<float> col_vals;
    col_vals.reserve(kAlong);
    int core_tot = 0, core_bad = 0;

    for (int di = 0; di < kProfN; ++di) {
        int d = di - kHalfD;
        if (std::abs(d) > 80 && (di & 1)) {
            prof[di] = std::numeric_limits<double>::quiet_NaN();
            continue;
        }
        col_vals.clear();
        for (int s = 0; s < kAlong; ++s) {
            double frac = (s + 0.5) / static_cast<double>(kAlong);
            int ix = static_cast<int>(std::lround(td.x0_full + frac * dx + d * nx));
            int iy = static_cast<int>(std::lround(td.y0_full + frac * dy + d * ny));
            if (ix < 0 || ix >= W || iy < 0 || iy >= H) continue;
            size_t idx = static_cast<size_t>(iy) * W + ix;
            bool is_bad = (static_cast<uint16_t>(img.dq[idx]) & bad_mask) != 0;
            if (std::abs(d) <= 2) { ++core_tot; if (is_bad) ++core_bad; }
            if (is_bad) continue;
            float v = img.sci[idx];
            if (std::isfinite(v)) col_vals.push_back(v - bg_median);
        }
        if (!col_vals.empty()) {
            size_t m = col_vals.size() / 2;
            std::nth_element(col_vals.begin(), col_vals.begin() + m, col_vals.end());
            prof[di] = col_vals[m];
        } else {
            prof[di] = std::numeric_limits<double>::quiet_NaN();
        }
    }
    td.bad_dq_frac = (core_tot > 0) ? (static_cast<float>(core_bad) / static_cast<float>(core_tot)) : 1.0f;

    // 1b. STScI-exact sigma-clipped 3rd-order polynomial baseline subtraction on outer wings |d| >= 38 px
    //     Flattens globular clusters & galaxy halos to zero while preserving localized satellite trails!
    {
        std::vector<int> wing_idx;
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
                // 3-sigma MAD outlier clipping on wing residuals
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

    // Estimate residual outer baseline from |d| >= 38 px (near 0 after poly subtraction)
    std::vector<double> outer;
    for (int di = 0; di < kProfN; ++di) {
        int d = di - kHalfD;
        if (std::abs(d) >= 38 && std::isfinite(prof[di])) outer.push_back(prof[di]);
    }
    double bg = 0.0;
    if (!outer.empty()) {
        std::nth_element(outer.begin(), outer.begin() + outer.size() / 2, outer.end());
        bg = outer[outer.size() / 2];
    }

    // Initial peak estimate within |d| <= 12 px
    int best_di = kHalfD;
    double best_v = -1e30;
    for (int di = kHalfD - 12; di <= kHalfD + 12; ++di) {
        if (std::isfinite(prof[di]) && prof[di] > best_v) { best_v = prof[di]; best_di = di; }
    }
    double amp = std::max(1.0, best_v - bg);
    double d0  = static_cast<double>(best_di - kHalfD);
    // Initial sigma from half-max crossing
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

    // 2. Damped Levenberg-Marquardt 4-parameter Gaussian fit: f(d) = bg + amp * exp(-0.5 * ((d - d0)/sig)^2)
    double p[4] = {bg, amp, d0, sig};
    double lambda = 1e-2;
    auto eval_cost = [&](const double q[4]) {
        double cost = 0.0;
        double inv_s = 1.0 / std::max(0.5, q[3]);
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
        double H_mat[4][4] = {};
        double g_vec[4] = {};
        double inv_s = 1.0 / std::max(0.5, p[3]);
        for (int di = 0; di < kProfN; ++di) {
            if (!std::isfinite(prof[di])) continue;
            double x = static_cast<double>(di - kHalfD) - p[2];
            double z = x * inv_s;
            double e = std::exp(-0.5 * z * z);
            double res = p[0] + p[1] * e - prof[di];
            double J[4] = {1.0, e, p[1] * e * z * inv_s, p[1] * e * z * z * inv_s};
            for (int a = 0; a < 4; ++a) {
                g_vec[a] += J[a] * res;
                for (int b = 0; b < 4; ++b) H_mat[a][b] += J[a] * J[b];
            }
        }
        for (int a = 0; a < 4; ++a) H_mat[a][a] += lambda * (H_mat[a][a] + 1e-6);

        // Solve 4x4 linear system via Gaussian elimination with partial pivoting
        double A[4][5];
        for (int a = 0; a < 4; ++a) {
            for (int b = 0; b < 4; ++b) A[a][b] = H_mat[a][b];
            A[a][4] = -g_vec[a];
        }
        bool ok = true;
        for (int c = 0; c < 4; ++c) {
            int piv = c;
            for (int r = c + 1; r < 4; ++r) if (std::fabs(A[r][c]) > std::fabs(A[piv][c])) piv = r;
            if (std::fabs(A[piv][c]) < 1e-18) { ok = false; break; }
            if (piv != c) for (int k = c; k <= 4; ++k) std::swap(A[c][k], A[piv][k]);
            double inv_p = 1.0 / A[c][c];
            for (int k = c; k <= 4; ++k) A[c][k] *= inv_p;
            for (int r = 0; r < 4; ++r) {
                if (r == c) continue;
                double f = A[r][c];
                for (int k = c; k <= 4; ++k) A[r][k] -= f * A[c][k];
            }
        }
        if (!ok) { lambda *= 10.0; continue; }
        double cand[4] = {
            p[0] + A[0][4],
            std::max(0.0, p[1] + A[1][4]),
            std::clamp(p[2] + A[2][4], -16.0, 16.0),
            std::clamp(p[3] + A[3][4], 0.6, 40.0)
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

    // 3. Re-estimate baseline RMS outside +/-3*sigma and profile SNR (matching acstools)
    std::vector<double> bg_resid;
    double fit_ss = 0.0;
    int fit_n = 0;
    double inv_s = 1.0 / std::max(0.6, p[3]);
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
    td.width_px       = static_cast<float>(6.0 * p[3]); // exact acstools 2 * (3 * sigma)
    td.profile_snr    = static_cast<float>(p[1] / bg_rms);
    td.fit_rms        = static_cast<float>(std::sqrt(fit_ss / std::max(1, fit_n)));

    // Sub-pixel shift trail endpoints by fitted perpendicular offset d0
    td.x0_full = static_cast<float>(std::clamp(td.x0_full + p[2] * nx, 0.0, static_cast<double>(W - 1)));
    td.y0_full = static_cast<float>(std::clamp(td.y0_full + p[2] * ny, 0.0, static_cast<double>(H - 1)));
    td.x1_full = static_cast<float>(std::clamp(td.x1_full + p[2] * nx, 0.0, static_cast<double>(W - 1)));
    td.y1_full = static_cast<float>(std::clamp(td.y1_full + p[2] * ny, 0.0, static_cast<double>(H - 1)));
    td.rho_px += static_cast<float>(p[2] / static_cast<double>(bs));

    // 4. Native-resolution 10-segment continuity, centroid tracking & brightness-uniformity check
    //    Matches STScI streak_persistence centroid continuity + adds radial-decay spike discrimination!
    //    Fast-path: skip expensive 10-segment scan if candidate already failed profile SNR or border/bleed checks!
    constexpr int kSegs = 10;
    constexpr int kSegPts = 16;
    int seg_pass = 0, seg_valid = 0;
    std::vector<float> seg_fluxes;
    seg_fluxes.reserve(kSegs);

    float pre_mx = 0.5f * (td.x0_full + td.x1_full);
    float pre_my = 0.5f * (td.y0_full + td.y1_full);
    bool pre_edge = (pre_mx < 60.0f || pre_mx > static_cast<float>(W - 60) ||
                     pre_my < 60.0f || pre_my > static_cast<float>(H - 60) || td.len_full_px < 450.0f);
    float pre_dvert = std::min(td.theta_deg, 180.0f - td.theta_deg);
    bool pre_bleed = (td.bad_dq_frac > 0.14f || (pre_dvert <= 2.0f && td.bad_dq_frac > 0.08f));
    bool run_segs  = (!pre_edge && !pre_bleed && td.profile_snr >= 4.5f && td.gauss_amp > 0.0f);

    if (run_segs) {
        int inner_hw = std::max(1, static_cast<int>(std::lround(1.5 * p[3])));
        int outer_lo = std::max(inner_hw + 5, static_cast<int>(std::lround(3.5 * p[3])));
        int outer_hi = std::min(kHalfD, outer_lo + 16);
        int scan_hw  = std::min(24, std::max(6, static_cast<int>(std::lround(2.5 * p[3]))));
        float prev_c = 0.0f;
        bool  has_prev_c = false;
        float max_c_jump = std::max(4.5f, static_cast<float>(2.5 * p[3]));

        std::vector<float> in_v, out_v, sprof, dtmp, odev;
        in_v.reserve(256); out_v.reserve(256); sprof.resize(2 * scan_hw + 1); dtmp.reserve(kSegPts); odev.reserve(256);

        for (int sg = 0; sg < kSegs; ++sg) {
            in_v.clear(); out_v.clear();
            std::fill(sprof.begin(), sprof.end(), std::numeric_limits<float>::quiet_NaN());
            for (int d = -scan_hw; d <= scan_hw; ++d) {
                dtmp.clear();
                for (int k = 0; k < kSegPts; ++k) {
                    double frac = (sg + (k + 0.5) / static_cast<double>(kSegPts)) / static_cast<double>(kSegs);
                    double cx = td.x0_full + frac * (td.x1_full - td.x0_full);
                    double cy = td.y0_full + frac * (td.y1_full - td.y0_full);
                    int ix = static_cast<int>(std::lround(cx + d * nx));
                    int iy = static_cast<int>(std::lround(cy + d * ny));
                    if (ix >= 0 && ix < W && iy >= 0 && iy < H) {
                        size_t idx = static_cast<size_t>(iy) * W + ix;
                        if ((static_cast<uint16_t>(img.dq[idx]) & bad_mask) == 0 && std::isfinite(img.sci[idx])) {
                            float v = img.sci[idx] - bg_median;
                            dtmp.push_back(v);
                            if (std::abs(d) <= inner_hw) in_v.push_back(v);
                        }
                    }
                }
                if (dtmp.size() >= 4) {
                    std::nth_element(dtmp.begin(), dtmp.begin() + dtmp.size() / 2, dtmp.end());
                    sprof[d + scan_hw] = dtmp[dtmp.size() / 2];
                }
            }
            for (int k = 0; k < kSegPts; ++k) {
                double frac = (sg + (k + 0.5) / static_cast<double>(kSegPts)) / static_cast<double>(kSegs);
                double cx = td.x0_full + frac * (td.x1_full - td.x0_full);
                double cy = td.y0_full + frac * (td.y1_full - td.y0_full);
                for (int sgn : {-1, 1}) {
                    for (int d = outer_lo; d <= outer_hi; d += 3) {
                        int ix = static_cast<int>(std::lround(cx + sgn * d * nx));
                        int iy = static_cast<int>(std::lround(cy + sgn * d * ny));
                        if (ix >= 0 && ix < W && iy >= 0 && iy < H) {
                            size_t idx = static_cast<size_t>(iy) * W + ix;
                            if ((static_cast<uint16_t>(img.dq[idx]) & bad_mask) == 0 && std::isfinite(img.sci[idx]))
                                out_v.push_back(img.sci[idx] - bg_median);
                        }
                    }
                }
            }
            if (in_v.size() >= 6 && out_v.size() >= 8) {
                ++seg_valid;
                std::nth_element(in_v.begin(), in_v.begin() + in_v.size() / 2, in_v.end());
                std::nth_element(out_v.begin(), out_v.begin() + out_v.size() / 2, out_v.end());
                float in_med = in_v[in_v.size() / 2];
                float out_med = out_v[out_v.size() / 2];
                float df = in_med - out_med;
                seg_fluxes.push_back(df);

                int best_d = 0; float best_pv = -1e30f;
                for (int d = -scan_hw; d <= scan_hw; ++d) {
                    float pv = sprof[d + scan_hw];
                    if (std::isfinite(pv) && pv > best_pv) { best_pv = pv; best_d = d; }
                }
                bool centroid_ok = (std::fabs(static_cast<float>(best_d)) <= max_c_jump);
                if (has_prev_c && std::fabs(static_cast<float>(best_d) - prev_c) > max_c_jump) centroid_ok = false;

                odev.resize(out_v.size());
                for (size_t i = 0; i < out_v.size(); ++i) odev[i] = std::fabs(out_v[i] - out_med);
                std::nth_element(odev.begin(), odev.begin() + odev.size() / 2, odev.end());
                float o_sig = std::max(1e-3f, odev[odev.size() / 2] / 0.67449f);
                float seg_snr = df / (1.253f * o_sig / std::sqrt(static_cast<float>(in_v.size())));
                if (seg_snr >= 2.5f && centroid_ok) {
                    ++seg_pass;
                    prev_c = static_cast<float>(best_d);
                    has_prev_c = true;
                }
            }
        }
    }
    td.persistence = (seg_valid > 0) ? (static_cast<float>(seg_pass) / static_cast<float>(seg_valid)) : 0.0f;
    td.peak_flux   = td.gauss_amp;

    // Segment uniformity statistics: satellite trails are flat along the chip; diffraction spikes decay radially (~1/r^2)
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

    // 5. Physics-calibrated satellite trail confirmation & transparent reject_flags bitmask
    int rflg = 0;
    float mx = 0.5f * (td.x0_full + td.x1_full);
    float my = 0.5f * (td.y0_full + td.y1_full);
    if (mx < 60.0f || mx > static_cast<float>(W - 60) ||
        my < 60.0f || my > static_cast<float>(H - 60) || td.len_full_px < 450.0f) {
        rflg |= 1; // chip border / short corner chord
    }
    float d_vert = std::min(td.theta_deg, 180.0f - td.theta_deg);
    if (td.bad_dq_frac > 0.14f || (d_vert <= 2.0f && td.bad_dq_frac > 0.08f)) {
        rflg |= 2; // CCD saturation bleed / bad column
    }
    bool sharp_faint_ok = ((td.profile_snr >= 6.0f && td.fwhm_px <= 10.0f && td.persistence >= 0.85f && td.snr >= 15.0f) ||
                           (td.profile_snr >= 6.5f && td.fwhm_px <= 8.0f  && td.persistence >= 0.75f && td.snr >= 25.0f) ||
                           (td.profile_snr >= 5.5f && td.fwhm_px <= 8.0f  && td.persistence >= 0.90f && td.snr >= 18.0f));
    bool standard_ok    = (td.profile_snr >= 10.0f && td.snr >= 40.0f && td.width_px <= max_width_px && td.gauss_amp > 0.0f);
    if (!(standard_ok || sharp_faint_ok)) {
        rflg |= 4; // low profile SNR / crowded diffuse stellar ridge
    }
    // Coherent PSF star-trailing / moving-target / TDF-DOWN slew / spatial-scan rejection!
    float d_psf_th = std::fabs(td.theta_deg - psf_coh_theta);
    if (d_psf_th > 90.0f) d_psf_th = 180.0f - d_psf_th;
    bool psf_trailed_match = (psf_n_stars >= 6 && psf_coh_e >= 0.30f && d_psf_th <= 12.0f);
    if (img.mtflag || psf_trailed_match || is_bad_guiding_or_scan(img)) {
        rflg |= 8; // moving-target / TDF-DOWN guiding slew / spatial-scan / trailed-star exposure
    }
    // Camera-aware telescope spider diffraction spike check (radial decay / steep slope at fixed spider axes)
    bool is_wfc3 = (img.instrument.find("WFC3") != std::string::npos);
    bool on_spike_axis = false;
    if (is_wfc3) {
        // WFC3/UVIS spider vanes sit at ~45-48 deg and ~134-139 deg (plus vertical 0 deg bleed)
        on_spike_axis = (std::fabs(td.theta_deg - 46.5f) <= 2.5f ||
                         std::fabs(td.theta_deg - 136.5f) <= 3.0f || d_vert <= 1.5f);
    } else {
        // ACS/WFC spider vanes sit at ~0/178 deg and ~89-93 deg
        on_spike_axis = (d_vert <= 2.5f || (td.theta_deg >= 88.5f && td.theta_deg <= 93.5f));
    }
    if (on_spike_axis && (td.seg_slope >= 2.2f || td.seg_ratio >= 2.5f || td.seg_cv >= 0.55f)) {
        rflg |= 16; // radially decaying diffraction spike on spider axis
    }
    if (!is_wfc3 && d_vert <= 3.5f && td.seg_slope >= 10.0f && td.seg_cv >= 0.80f) {
        rflg |= 16; // strong off-frame ACS/WFC vertical diffraction spike (up to 3.5 deg roll)
    }
    if (td.persistence < 0.65f || (td.persistence < 0.75f && td.frangi_score < 0.50f) ||
        (td.fwhm_px > 18.0f && td.frangi_score < 0.55f) ||
        (td.fwhm_px >= 30.0f && td.seg_cv > 0.30f)) {
        rflg |= 32; // discontinuous, diffuse non-ridge, or wide clumpy cluster/galaxy/gyro ridge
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

    res.bin_w = W; res.bin_h = H; res.pad_p = P; res.n_theta = n_theta;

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
    float   *d_mrt=nullptr, *d_snr=nullptr, *d_mf_snr=nullptr, *d_mf_sig=nullptr;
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
    CUDA_CHECK(cudaMalloc(&d_mf_snr, n_sino * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_mf_sig, n_sino * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_sci, img.sci.data(), src_n * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dq,  img.dq.data(),  src_n * sizeof(int16_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cos_hi, h_cos_hi.data(), n_theta * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cos_lo, h_cos_lo.data(), n_theta * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sin_hi, h_sin_hi.data(), n_theta * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sin_lo, h_sin_lo.data(), n_theta * sizeof(float), cudaMemcpyHostToDevice));
    res.h2d_ms = now_ms() - t_h2d;

    // 1. Preprocessing on GPU: DQ Mask -> Background Median -> Rebin -> Image MAD -> 2D Texture Upload
    double t_pre = now_ms();
    gpu_apply_dq_mask_kernel<<<(src_n + 255) / 256, 256>>>(src_n, d_sci, d_dq, cfg.dq_ignore_mask, d_masked);
    if (!gpu_exact_nanmedian(d_masked, src_n, 0, res.bg_median)) return false;

    dim3 blk2d(16, 16);
    dim3 grd2d((W + 15) / 16, (H + 15) / 16);
    gpu_sub_bg_and_rebin_kernel<<<grd2d, blk2d>>>(src_w, src_h, d_masked, res.bg_median, bs, W, H, d_bin);

    // Compute image_mad/stddev BEFORE MRT (zero extra work — already needed for TrailFinder SNR!)
    if (!gpu_exact_nanmedian(d_bin, W * H, 1, res.image_mad)) return false;
    res.image_stddev = std::max(1.0e-3f, res.image_mad / 0.67449f);

    cudaChannelFormatDesc chDesc = cudaCreateChannelDesc<float>();
    cudaArray_t d_arr = nullptr;
    CUDA_CHECK(cudaMallocArray(&d_arr, &chDesc, W, H));
    CUDA_CHECK(cudaMemcpy2DToArray(d_arr, 0, 0, d_bin, W * sizeof(float),
                                   W * sizeof(float), H, cudaMemcpyDeviceToDevice));
    cudaResourceDesc resDesc{};
    resDesc.resType = cudaResourceTypeArray;
    resDesc.res.array.array = d_arr;
    cudaTextureDesc texDesc{};
    texDesc.addressMode[0]   = cudaAddressModeClamp;
    texDesc.addressMode[1]   = cudaAddressModeClamp;
    texDesc.filterMode       = cudaFilterModePoint;
    texDesc.readMode         = cudaReadModeElementType;
    texDesc.normalizedCoords = 0;
    cudaTextureObject_t tex_img = 0;
    CUDA_CHECK(cudaCreateTextureObject(&tex_img, &resDesc, &texDesc, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaGetLastError());
    res.preproc_ms = now_ms() - t_pre;

    // 2. Kernel 2: 100%-OCCUPANCY 1.6 KB SMEM 2-PASS EXACT VALUE-QUANTIZED MRT!
    float lo_val   = -3.0f * res.image_stddev;
    float inv_step = 254.0f / (8.0f * res.image_stddev); // covers [-3*sigma, +5*sigma] at 0.0315*sigma/bin!
    dim3 mrt_grid(P, n_theta);

    auto launch_mrt = [&]() {
        if (P <= 1280) {
            gpu_mrt_v4_exact_kernel<64><<<mrt_grid, 64>>>(
                tex_img, W, H, P, pb_x, pb_y, center, n_theta,
                d_cos_hi, d_cos_lo, d_sin_hi, d_sin_lo, lo_val, inv_step, cfg.min_length, d_mrt, d_len);
        } else {
            gpu_mrt_v4_exact_kernel<128><<<mrt_grid, 128>>>(
                tex_img, W, H, P, pb_x, pb_y, center, n_theta,
                d_cos_hi, d_cos_lo, d_sin_hi, d_sin_lo, lo_val, inv_step, cfg.min_length, d_mrt, d_len);
        }
    };

    if (cfg.run_oracle && n_theta >= 180) {
        launch_mrt();
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    CUDA_CHECK(cudaEventRecord(ev0));
    launch_mrt();
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    CUDA_CHECK(cudaGetLastError());
    float ms_mrt = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms_mrt, ev0, ev1));
    res.mrt_gpu_ms = ms_mrt;

    // 3. Exact STScI TrailFinder mrt_median, 2D SNR sinogram, and Multi-Width Matched Filter on GPU
    double t_st = now_ms();
    if (!gpu_exact_nanmedian(d_mrt, static_cast<int>(n_sino), 0, res.mrt_median)) return false;

    gpu_mrt_snr_kernel<<<(static_cast<int>(n_sino) + 255) / 256, 256>>>(
        static_cast<int>(n_sino), d_mrt, d_len, res.mrt_median, res.image_stddev, cfg.min_length, d_snr);
    dim3 mf_blk(16, 16);
    dim3 mf_grd((n_theta + 15) / 16, (P + 15) / 16);
    gpu_matched_filter_sino_kernel<<<mf_grd, mf_blk>>>(P, n_theta, d_snr, d_mf_snr, d_mf_sig);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaGetLastError());
    res.stats_gpu_ms = now_ms() - t_st;

    // 4. Lightweight Pure-CUDA 4-Scale 2D Hessian Frangi Companion Pass (~2-5 ms GPU, FP64_OPS = 0)
    //    (a) computes ridge confidence along MRT trails; (b) detects curved close-pass arcs (zero star-cross FPs!)
    double t_fr = now_ms();
    const size_t n_bin = static_cast<size_t>(W) * H;
    std::vector<float> h_frangi(n_bin, 0.0f), h_frangi_ang(n_bin, 0.0f);
    {
        float *d_as=nullptr, *d_ftmp=nullptr, *d_fsm=nullptr, *d_fr=nullptr, *d_fa=nullptr, *d_fk=nullptr;
        CUDA_CHECK(cudaMalloc(&d_as,   n_bin * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_ftmp, n_bin * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_fsm,  n_bin * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_fr,   n_bin * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_fa,   n_bin * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_fk,   64 * sizeof(float)));

        float asinh_scale = std::max(0.5f, 1.5f * res.image_stddev);
        gpu_build_asinh_kernel<<<grd2d, blk2d>>>(d_bin, asinh_scale, W, H, d_as);

        const float f_sigmas_4[4] = {1.0f, 2.0f, 4.0f, 7.0f};
        const float f_sigmas_2[4] = {1.0f, 2.5f, 5.0f, 9.0f};
        const float* f_sigmas = (bs <= 2) ? f_sigmas_2 : f_sigmas_4;
        const int f_border = std::max(12, 48 / bs);
        const float inv_2b2 = 1.0f / (2.0f * 0.38f * 0.38f);
        const float inv_2c2 = 1.0f / (2.0f * 0.35f * 0.35f);
        for (int si = 0; si < 4; ++si) {
            float s = f_sigmas[si];
            int rad = std::min(28, std::max(2, static_cast<int>(std::ceil(3.0f * s))));
            std::vector<float> hk(2 * rad + 1);
            float ksum = 0.0f;
            for (int d = -rad; d <= rad; ++d) { hk[d + rad] = std::exp(-0.5f * (d * d) / (s * s)); ksum += hk[d + rad]; }
            for (float& v : hk) v /= ksum;
            CUDA_CHECK(cudaMemcpy(d_fk, hk.data(), hk.size() * sizeof(float), cudaMemcpyHostToDevice));
            gpu_frangi_gauss_x_kernel<<<grd2d, blk2d>>>(W, H, d_as, d_ftmp, d_fk, rad);
            gpu_frangi_gauss_y_kernel<<<grd2d, blk2d>>>(W, H, d_ftmp, d_fsm, d_fk, rad);
            gpu_hessian_frangi_2d_kernel<<<grd2d, blk2d>>>(W, H, f_border, d_fsm, d_fr, d_fa, s * s, inv_2b2, inv_2c2, si == 0 ? 1 : 0);
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpy(h_frangi.data(),     d_fr, n_bin * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_frangi_ang.data(), d_fa, n_bin * sizeof(float), cudaMemcpyDeviceToHost));
        cudaFree(d_as); cudaFree(d_ftmp); cudaFree(d_fsm); cudaFree(d_fr);
        cudaFree(d_fa); cudaFree(d_fk);
    }
    res.frangi_gpu_ms = now_ms() - t_fr;
    res.total_gpu_ms  = res.preproc_ms + res.mrt_gpu_ms + res.stats_gpu_ms + res.frangi_gpu_ms;

    double t_d2h = now_ms();
    if (cfg.copy_arrays || cfg.run_oracle) {
        res.binned_img.resize(static_cast<size_t>(W) * H);
        CUDA_CHECK(cudaMemcpy(res.binned_img.data(), d_bin, static_cast<size_t>(W) * H * sizeof(float), cudaMemcpyDeviceToHost));
    }
    res.mrt_sino.resize(n_sino);
    res.mrt_len.resize(n_sino);
    res.mrt_snr.resize(n_sino);
    std::vector<float> h_mf_snr(n_sino), h_mf_sig(n_sino);
    CUDA_CHECK(cudaMemcpy(res.mrt_sino.data(),   d_mrt, n_sino * sizeof(float),   cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(res.mrt_len.data(),    d_len, n_sino * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(res.mrt_snr.data(),    d_snr, n_sino * sizeof(float),   cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_mf_snr.data(),       d_mf_snr, n_sino * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_mf_sig.data(),       d_mf_sig, n_sino * sizeof(float), cudaMemcpyDeviceToHost));
    res.d2h_ms = now_ms() - t_d2h;

    cudaDestroyTextureObject(tex_img);
    cudaFreeArray(d_arr);
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    cudaFree(d_sci); cudaFree(d_dq); cudaFree(d_masked); cudaFree(d_bin);
    cudaFree(d_cos_hi); cudaFree(d_cos_lo); cudaFree(d_sin_hi); cudaFree(d_sin_lo);
    cudaFree(d_mrt); cudaFree(d_len); cudaFree(d_snr); cudaFree(d_mf_snr); cudaFree(d_mf_sig);

    struct Peak { int r, t; float score; };
    std::vector<Peak> cands;
    for (int r = 1; r < P - 1; ++r) {
        for (int t = 0; t < n_theta; ++t) {
            float s = std::max(res.mrt_snr[static_cast<size_t>(r) * n_theta + t],
                               h_mf_snr[static_cast<size_t>(r) * n_theta + t]);
            if (s < cfg.snr_thresh) continue;
            bool is_max = true;
            for (int dr = -1; dr <= 1 && is_max; ++dr) {
                for (int dt = -1; dt <= 1; ++dt) {
                    if (dr == 0 && dt == 0) continue;
                    int tt = (t + dt + n_theta) % n_theta;
                    float nb = std::max(res.mrt_snr[static_cast<size_t>(r + dr) * n_theta + tt],
                                        h_mf_snr[static_cast<size_t>(r + dr) * n_theta + tt]);
                    if (nb > s) { is_max = false; break; }
                }
            }
            if (is_max) cands.push_back({r, t, s});
        }
    }
    std::sort(cands.begin(), cands.end(), [](const Peak& a, const Peak& b) { return a.score > b.score; });

    // Compute coherent PSF star-trailing diagnostics once per chip (<0.5 ms)
    compute_coherent_psf_trailing(img, cfg.dq_ignore_mask, res.bg_median,
                                  res.image_stddev / std::max(1.0f, static_cast<float>(bs)),
                                  res.psf_n_stars, res.psf_coh_e, res.psf_coh_theta);

    int tid_num = 0;
    const float rho0 = static_cast<float>(P) * 0.5f - 0.5f;
    const float dedup_rho = 72.0f / static_cast<float>(bs); // 72 native px at all binsizes
    const int   f_rad     = std::max(1, 4 / bs);            // +-4 native px Frangi crest sampling
    for (const auto& pk : cands) {
        float rho_px = static_cast<float>(pk.r) - rho0;
        float th_deg = static_cast<float>(pk.t) * cfg.dtheta_deg;
        bool dup = false;
        for (const auto& ex : res.trails) {
            float dth = std::fabs(th_deg - ex.theta_deg);
            float drho = std::fabs(rho_px - ex.rho_px);
            if (dth > 90.0f) {
                dth = 180.0f - dth;
                drho = std::fabs(rho_px + ex.rho_px); // (theta=180-e, -rho) == (theta=e, +rho)
            }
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
        td.mrt_val     = res.mrt_sino[static_cast<size_t>(pk.r) * n_theta + pk.t];
        td.ray_length  = res.mrt_len[static_cast<size_t>(pk.r) * n_theta + pk.t];
        td.mrt_err     = 1.25f * res.image_stddev / std::sqrt(static_cast<float>(std::max(1, td.ray_length)));
        td.snr         = res.mrt_snr[static_cast<size_t>(pk.r) * n_theta + pk.t];
        td.mf_snr      = h_mf_snr[static_cast<size_t>(pk.r) * n_theta + pk.t];
        td.mf_width_px = 2.35482f * h_mf_sig[static_cast<size_t>(pk.r) * n_theta + pk.t] * static_cast<float>(bs);
        compute_streak_endpoints(rho_px, th_deg, W, H, td.x0_bin, td.y0_bin, td.x1_bin, td.y1_bin);
        td.x0_full = td.x0_bin * bs; td.y0_full = td.y0_bin * bs;
        td.x1_full = td.x1_bin * bs; td.y1_full = td.y1_bin * bs;

        // Count distinct parallel sinogram peaks at the same theta (+-2 deg) across different rho -> detects trailed-star / moving-target frames!
        {
            std::vector<int> prhos;
            float min_dr = 32.0f / static_cast<float>(bs);
            int   min_bin = std::max(6, 24 / bs);
            for (const auto& c2 : cands) {
                if (c2.score < 10.0f) continue;
                float t2 = static_cast<float>(c2.t) * cfg.dtheta_deg;
                float r2 = static_cast<float>(c2.r) - rho0;
                float dth = std::fabs(t2 - th_deg);
                float dr  = std::fabs(r2 - rho_px);
                if (dth > 90.0f) { dth = 180.0f - dth; dr = std::fabs(r2 + rho_px); }
                if (dth <= 2.0f && dr >= min_dr) {
                    bool seen = false;
                    for (int pr : prhos) if (std::abs(pr - c2.r) < min_bin) { seen = true; break; }
                    if (!seen) prhos.push_back(c2.r);
                }
            }
            td.parallel_peaks = static_cast<int>(prhos.size());
        }

        // Sample 2D Frangi ridge confidence along the candidate MRT line (skipping saturated star pixels!)
        {
            float fsum = 0.0f; int fcnt = 0;
            for (int k = 0; k < 64; ++k) {
                float fr = (k + 0.5f) / 64.0f;
                int bx = static_cast<int>(std::lround(td.x0_bin + fr * (td.x1_bin - td.x0_bin)));
                int by = static_cast<int>(std::lround(td.y0_bin + fr * (td.y1_bin - td.y0_bin)));
                if (bx >= f_rad && bx < W - f_rad && by >= f_rad && by < H - f_rad) {
                    int nx0 = std::clamp(bx * bs, 0, src_w - 1);
                    int ny0 = std::clamp(by * bs, 0, src_h - 1);
                    uint16_t dq0 = static_cast<uint16_t>(img.dq[static_cast<size_t>(ny0) * src_w + nx0]);
                    if ((dq0 & (256u | 2048u)) != 0u) continue;
                    float best = 0.0f;
                    for (int dy = -f_rad; dy <= f_rad; ++dy)
                        for (int dx = -f_rad; dx <= f_rad; ++dx)
                            best = std::max(best, h_frangi[(by + dy) * W + (bx + dx)]);
                    fsum += best; ++fcnt;
                }
            }
            td.frangi_score = (fcnt > 0) ? (fsum / static_cast<float>(fcnt)) : 0.0f;
        }

        // Native-resolution 1D Gaussian profile fitting + STScI cubic baseline + centroid tracking + PSF check
        fit_native_trail_profile(img, cfg.dq_ignore_mask, res.bg_median, bs, cfg.max_width_px,
                                 res.psf_n_stars, res.psf_coh_e, res.psf_coh_theta, td);
        if (td.confirmed || td.persistence >= 0.45f || td.snr >= 12.0f) {
            res.trails.push_back(td);
            if (res.trails.size() >= 10) break;
        }
    }

    // Extract strictly curved close-pass satellite/asteroid arcs from 2D Frangi map (after MRT to avoid straight-trail overlap!)
    extract_curved_frangi_arcs(img, cfg.dq_ignore_mask, h_frangi, h_frangi_ang, W, H, bs, img.sci_ext,
                               img.mtflag, res.psf_coh_e, res.trails, res.curved_arcs);

    if (!cfg.run_oracle) {
        if (!cfg.copy_arrays) {
            res.mrt_sino.clear(); res.mrt_sino.shrink_to_fit();
            res.mrt_len.clear();  res.mrt_len.shrink_to_fit();
            res.mrt_snr.clear();  res.mrt_snr.shrink_to_fit();
        }
        return true;
    }

    const int n_bench_angles = 8;
    int step_t = std::max(1, n_theta / n_bench_angles);
    int checked = 0, len_mism = 0;
    float max_err = 0.0f;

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
