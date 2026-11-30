#include <cuda_bf16.h>
#include <cuda_fp16.h>

#ifndef INFINITY
#define INFINITY __int_as_float(0x7f800000)
#endif

struct Ink2Args {
    unsigned long long a[12];
    float f[4];
    unsigned int u[16];
};

#define PF(i) ((float*)args.a[i])
#define CPF(i) ((const float*)args.a[i])
#define CPB(i) ((const __nv_bfloat16*)args.a[i])
#define PB(i) ((__nv_bfloat16*)args.a[i])

__device__ __forceinline__ float ink2_ld(unsigned long long p, unsigned long long i, unsigned bf) {
    return bf ? __bfloat162float(((const __nv_bfloat16*)p)[i]) : ((const float*)p)[i];
}

__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + expf(-x)); }

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float block_sum(float v, float* red) {
    v = warp_sum(v);
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    __syncthreads();
    if (lane == 0) red[wid] = v;
    __syncthreads();
    int nw = (blockDim.x + 31) >> 5;
    float r = 0.0f;
    for (int i = 0; i < nw; ++i) r += red[i];
    return r;
}

#define INK2_KV_BF16 0u
#define INK2_KV_MXFP8 1u
#define INK2_KV_INT8 2u

__device__ __forceinline__ float ink2_e8m0(unsigned s) { return __uint_as_float(s << 23); }

__device__ __forceinline__ unsigned char ink2_f2e4m3(float y) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    unsigned short r;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(0.0f), "f"(y));
    return (unsigned char)(r & 0xFFu);
#else
    unsigned sign = signbit(y) ? 0x80u : 0u;
    float a = fminf(fabsf(y), 448.0f);
    if (a < 0.015625f) return (unsigned char)(sign | (unsigned)min(8, (int)nearbyintf(a * 512.0f)));
    int e;
    float m = frexpf(a, &e);
    int q = (int)nearbyintf(m * 16.0f);
    if (q == 16) { q = 8; ++e; }
    return (unsigned char)(sign | ((unsigned)(e + 6) << 3) | (unsigned)(q - 8));
#endif
}

__device__ __forceinline__ unsigned char ink2_kv_enc(float x, unsigned fmt, unsigned& sbyte) {
    float amax = fabsf(x);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    if (!(amax > 0.0f)) { sbyte = 127u; return 0; }
    int e;
    float m = frexpf(amax / (fmt == INK2_KV_MXFP8 ? 448.0f : 127.0f), &e);
    if (m == 0.5f) --e;
    e = max(-126, min(127, e));
    sbyte = (unsigned)(e + 127);
    float y = ldexpf(x, -e);
    if (fmt == INK2_KV_MXFP8) return ink2_f2e4m3(y);
    int q = max(-127, min(127, __float2int_rn(y)));
    return (unsigned char)(signed char)q;
}

__device__ __forceinline__ void ink2_kv_dec4(unsigned w, unsigned fmt, float sc, float* y) {
    if (fmt == INK2_KV_INT8) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) y[j] = (float)(signed char)(w >> (8 * j)) * sc;
        return;
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        unsigned h2;
        unsigned short pair = (unsigned short)(w >> (16 * j));
        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(pair));
        float2 f = __half22float2(*reinterpret_cast<__half2*>(&h2));
        y[2 * j] = f.x * sc;
        y[2 * j + 1] = f.y * sc;
    }
#else
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        unsigned b = (w >> (8 * j)) & 0xFFu, ex = (b >> 3) & 15u, mt = b & 7u;
        float v = ex ? ldexpf(1.0f + mt / 8.0f, (int)ex - 7) : ldexpf((float)mt, -9);
        y[j] = ((b & 0x80u) ? -v : v) * sc;
    }
#endif
}
