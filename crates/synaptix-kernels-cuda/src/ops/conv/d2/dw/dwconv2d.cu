// Поканальная свёртка K×K (groups == C), «каналы последними», шаг 1, дополнение нулями K/2.
// Блок потоков считает плитку TILE×TILE пикселей для 8 каналов: окно с полями один раз
// читается в разделяемую память (вместо K² чтений видеопамяти на каждый выход).
#include <cuda_fp16.h>
#include <cuda_bf16.h>

#define TILE 16
#define CH 8

struct f8 { float4 a, b; };

__device__ __forceinline__ f8 dw2_load(const __nv_bfloat16* p) {
    uint4 v = *(const uint4*)p;
    f8 r;
    r.a = make_float4(__uint_as_float(v.x << 16), __uint_as_float(v.x & 0xffff0000u), __uint_as_float(v.y << 16), __uint_as_float(v.y & 0xffff0000u));
    r.b = make_float4(__uint_as_float(v.z << 16), __uint_as_float(v.z & 0xffff0000u), __uint_as_float(v.w << 16), __uint_as_float(v.w & 0xffff0000u));
    return r;
}
__device__ __forceinline__ f8 dw2_load(const __half* p) {
    f8 r;
    r.a = make_float4(__half2float(p[0]), __half2float(p[1]), __half2float(p[2]), __half2float(p[3]));
    r.b = make_float4(__half2float(p[4]), __half2float(p[5]), __half2float(p[6]), __half2float(p[7]));
    return r;
}
__device__ __forceinline__ f8 dw2_load(const float* p) {
    f8 r;
    r.a = *(const float4*)p;
    r.b = *(const float4*)(p + 4);
    return r;
}
__device__ __forceinline__ void dw2_put(float* p, float v) { *p = v; }
__device__ __forceinline__ void dw2_put(__half* p, float v) { *p = __float2half(v); }
__device__ __forceinline__ void dw2_put(__nv_bfloat16* p, float v) { *p = __float2bfloat16(v); }

__device__ __forceinline__ void dw2_fma(float4& s, const float4& x, const float4& w) {
    s.x = fmaf(x.x, w.x, s.x);
    s.y = fmaf(x.y, w.y, s.y);
    s.z = fmaf(x.z, w.z, s.z);
    s.w = fmaf(x.w, w.w, s.w);
}

// x [B, H, W, C], w [K·K, C] → out [B, H, W, C]; сетка: (плитки кадра, C/8, B).
template <typename T, int K>
__device__ __forceinline__ void dw2_run(const T* __restrict__ x, const T* __restrict__ w, T* __restrict__ out, int h, int wd, int c) {
    constexpr int P = K / 2;
    constexpr int S = TILE + K - 1;
    extern __shared__ float4 sh[];
    float4* xa = sh;
    float4* xb = sh + S * S;
    float4* wa = sh + 2 * S * S;
    float4* wb = wa + K * K;
    const int tw = (wd + TILE - 1) / TILE;
    const int ty = (blockIdx.x / tw) * TILE, tx = (blockIdx.x % tw) * TILE;
    const int c0 = blockIdx.y * CH;
    const T* xf = x + (long long)blockIdx.z * h * wd * c + c0;
    T* of = out + (long long)blockIdx.z * h * wd * c + c0;
    for (int i = threadIdx.x; i < S * S; i += TILE * TILE) {
        const int yy = ty + i / S - P, xx = tx + i % S - P;
        f8 v;
        if (yy >= 0 && yy < h && xx >= 0 && xx < wd) {
            v = dw2_load(xf + ((long long)yy * wd + xx) * c);
        } else {
            v.a = v.b = make_float4(0.f, 0.f, 0.f, 0.f);
        }
        xa[i] = v.a;
        xb[i] = v.b;
    }
    if (threadIdx.x < K * K) {
        const f8 v = dw2_load(w + (long long)threadIdx.x * c + c0);
        wa[threadIdx.x] = v.a;
        wb[threadIdx.x] = v.b;
    }
    __syncthreads();
    const int ly = threadIdx.x / TILE, lx = threadIdx.x % TILE;
    if (ty + ly >= h || tx + lx >= wd) return;
    float4 a = make_float4(0.f, 0.f, 0.f, 0.f), b = a;
    for (int j = 0; j < K; ++j) {
        const int row = (ly + j) * S + lx;
#pragma unroll
        for (int i = 0; i < K; ++i) {
            dw2_fma(a, xa[row + i], wa[j * K + i]);
            dw2_fma(b, xb[row + i], wb[j * K + i]);
        }
    }
    T* o = of + ((long long)(ty + ly) * wd + tx + lx) * c;
    dw2_put(o, a.x); dw2_put(o + 1, a.y); dw2_put(o + 2, a.z); dw2_put(o + 3, a.w);
    dw2_put(o + 4, b.x); dw2_put(o + 5, b.y); dw2_put(o + 6, b.z); dw2_put(o + 7, b.w);
}

#define DW2(name, T) \
extern "C" __global__ void name(const T* x, const T* w, T* out, int h, int wd, int c, int k) { \
    if (k == 3) dw2_run<T, 3>(x, w, out, h, wd, c); \
    else if (k == 5) dw2_run<T, 5>(x, w, out, h, wd, c); \
    else dw2_run<T, 7>(x, w, out, h, wd, c); \
}

DW2(dwconv2d_f32, float)
DW2(dwconv2d_f16, __half)
DW2(dwconv2d_bf16, __nv_bfloat16)
