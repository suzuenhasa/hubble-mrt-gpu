#pragma once
// Dekker-Knuth Double-Float (df64) Arithmetic — ZERO FP64 SASS Instructions!
#include <cuda_runtime.h>
#include <cmath>

struct df64 {
    float hi;
    float lo;
    df64() = default;
    __device__ __host__ __forceinline__ df64(float h) : hi(h), lo(0.0f) {}
    __device__ __host__ __forceinline__ df64(float h, float l) : hi(h), lo(l) {}
};

__host__ inline df64 df64_from_double_host(double v) {
    float hi = static_cast<float>(v);
    float lo = static_cast<float>(v - static_cast<double>(hi));
    return df64(hi, lo);
}

__device__ __forceinline__ df64 df64_quick_two_sum(float a, float b) {
    float s = __fadd_rn(a, b);
    float e = __fadd_rn(b, -__fadd_rn(s, -a));
    return df64(s, e);
}

__device__ __forceinline__ df64 df64_two_sum(float a, float b) {
    float s = __fadd_rn(a, b);
    float v = __fadd_rn(s, -a);
    float e = __fadd_rn(__fadd_rn(a, -__fadd_rn(s, -v)), __fadd_rn(b, -v));
    return df64(s, e);
}

__device__ __forceinline__ df64 df64_two_prod(float a, float b) {
    float p = __fmul_rn(a, b);
    float e = __fmaf_rn(a, b, -p);
    return df64(p, e);
}

__device__ __forceinline__ df64 df64_add(df64 a, df64 b) {
    df64 s = df64_two_sum(a.hi, b.hi);
    df64 t = df64_two_sum(a.lo, b.lo);
    s.lo = __fadd_rn(s.lo, t.hi);
    s = df64_two_sum(s.hi, s.lo);
    s.lo = __fadd_rn(s.lo, t.lo);
    return df64_two_sum(s.hi, s.lo);
}

__device__ __forceinline__ df64 df64_sub(df64 a, df64 b) {
    return df64_add(a, df64(-b.hi, -b.lo));
}

__device__ __forceinline__ df64 df64_mul(df64 a, df64 b) {
    df64 p = df64_two_prod(a.hi, b.hi);
    p.lo = __fmaf_rn(a.hi, b.lo, __fmaf_rn(a.lo, b.hi, p.lo));
    return df64_quick_two_sum(p.hi, p.lo);
}

__device__ __forceinline__ df64 df64_add_f32(df64 a, float b) {
    df64 s = df64_two_sum(a.hi, b);
    s.lo = __fadd_rn(s.lo, a.lo);
    return df64_quick_two_sum(s.hi, s.lo);
}

__device__ __forceinline__ df64 df64_mul_f32(df64 a, float b) {
    df64 p = df64_two_prod(a.hi, b);
    p.lo = __fmaf_rn(a.lo, b, p.lo);
    return df64_quick_two_sum(p.hi, p.lo);
}

__device__ __forceinline__ df64 df64_sqrt(df64 a) {
    if (a.hi <= 0.0f) return df64(0.0f, 0.0f);
    float x = __fsqrt_rn(a.hi);
    df64 ax = df64_sub(a, df64_two_prod(x, x));
    float dx = __fdiv_rn(ax.hi, __fmul_rn(2.0f, x));
    return df64_quick_two_sum(x, dx);
}

__device__ __forceinline__ float df64_to_f32(df64 a) {
    return __fadd_rn(a.hi, a.lo);
}

__device__ __forceinline__ df64 df64_sin_small_core(df64 u) {
    df64 u2 = df64_mul(u, u);
    df64 u3 = df64_mul(u2, u);
    df64 u5 = df64_mul(u3, u2);
    df64 u7 = df64_mul(u5, u2);
    df64 u9 = df64_mul(u7, u2);
    df64 c3(-0.1666666716337204f,  4.96705375e-9f);
    df64 c5( 0.008333333767950535f,-4.34617209e-10f);
    df64 c7(-1.9841270113829523e-4f, 2.7256e-12f);
    df64 c9( 2.7557318844628753e-6f, 0.0f);
    df64 r = df64_add(u, df64_mul(u3, c3));
    r = df64_add(r, df64_mul(u5, c5));
    r = df64_add(r, df64_mul(u7, c7));
    r = df64_add(r, df64_mul(u9, c9));
    return r;
}

__device__ __forceinline__ df64 df64_cos_small_core(df64 u) {
    df64 u2 = df64_mul(u, u);
    df64 u4 = df64_mul(u2, u2);
    df64 u6 = df64_mul(u4, u2);
    df64 u8 = df64_mul(u6, u2);
    df64 c2(-0.5f, 0.0f);
    df64 c4( 0.0416666679084301f,  -1.2417634e-9f);
    df64 c6(-0.0013888889225199819f, 3.3631e-11f);
    df64 c8( 2.4801587642286904e-5f, 0.0f);
    df64 r = df64_add(df64(1.0f, 0.0f), df64_mul(u2, c2));
    r = df64_add(r, df64_mul(u4, c4));
    r = df64_add(r, df64_mul(u6, c6));
    r = df64_add(r, df64_mul(u8, c8));
    return r;
}

__device__ __forceinline__ df64 df64_sin_rad(df64 x) {
    if (fabsf(x.hi) < 0.25f) return df64_sin_small_core(x);
    df64 u = df64_mul_f32(x, 0.25f);
    df64 su = df64_sin_small_core(u);
    df64 cu = df64_cos_small_core(u);
    df64 s2 = df64_mul_f32(df64_mul(su, cu), 2.0f);
    df64 c2 = df64_sub(df64_mul(cu, cu), df64_mul(su, su));
    return df64_mul_f32(df64_mul(s2, c2), 2.0f);
}

__device__ __forceinline__ df64 df64_asin_unit(df64 root) {
    float rf = df64_to_f32(root);
    if (rf < 0.15f) {
        df64 r2 = df64_mul(root, root);
        df64 r3 = df64_mul(r2, root);
        df64 r5 = df64_mul(r3, r2);
        df64 r7 = df64_mul(r5, r2);
        df64 c3(0.1666666716337204f, -4.96705375e-9f);
        df64 c5(0.075f, 0.0f);
        df64 c7(0.0446428582072258f, 0.0f);
        return df64_add(root, df64_add(df64_mul(r3, c3), df64_add(df64_mul(r5, c5), df64_mul(r7, c7))));
    }
    bool hi_range = (rf > 0.5f);
    float z = hi_range ? __fsqrt_rn(__fmul_rn(0.5f, __fadd_rn(1.0f, -rf))) : rf;
    float z2 = __fmul_rn(z, z);
    float p = 0.017352764f;
    p = __fmaf_rn(p, z2, 0.022372159f);
    p = __fmaf_rn(p, z2, 0.030381944f);
    p = __fmaf_rn(p, z2, 0.044642857f);
    p = __fmaf_rn(p, z2, 0.075000000f);
    p = __fmaf_rn(p, z2, 0.166666667f);
    float a = __fmaf_rn(__fmul_rn(z, z2), p, z);
    if (hi_range) a = __fadd_rn(1.57079637f, __fmul_rn(-2.0f, a));
    return df64(a, 0.0f);
}

__device__ __forceinline__ float df64_haversine_km(
    df64 lat1, df64 lon1, float cos_lat1,
    df64 lat2, df64 lon2, float cos_lat2)
{
    df64 dlat = df64_mul_f32(df64_sub(lat2, lat1), 0.5f);
    df64 dlon = df64_mul_f32(df64_sub(lon2, lon1), 0.5f);
    df64 s1 = df64_sin_rad(dlat);
    df64 s2 = df64_sin_rad(dlon);
    df64 a = df64_add(df64_mul(s1, s1), df64_mul(df64_two_prod(cos_lat1, cos_lat2), df64_mul(s2, s2)));
    float af = df64_to_f32(a);
    if (af <= 0.0f) return 0.0f;
    if (af >= 1.0f) return 20015.115f;
    df64 twoR(12742.017578125f, 2.1875e-5f);
    return df64_to_f32(df64_mul(twoR, df64_asin_unit(df64_sqrt(a))));
}
