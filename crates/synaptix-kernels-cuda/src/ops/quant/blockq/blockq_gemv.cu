#ifdef SYN_ACT_BF16
#include <cuda_bf16.h>
typedef __nv_bfloat16 act_t;
typedef __nv_bfloat162 act2_t;
__device__ __forceinline__ float act_to_f(act_t v) { return __bfloat162float(v); }
__device__ __forceinline__ float2 act2_to_f2(act2_t v) { return __bfloat1622float2(v); }
__device__ __forceinline__ act_t to_act(float v) { return __float2bfloat16_rn(v); }
#else
typedef __half act_t;
typedef __half2 act2_t;
__device__ __forceinline__ float act_to_f(act_t v) { return __half2float(v); }
__device__ __forceinline__ float2 act2_to_f2(act2_t v) { return __half22float2(v); }
__device__ __forceinline__ act_t to_act(float v) { return __float2half_rn(v); }
#endif

#define GEMV_MAX_M 8
#define GEMV_WARPS 4

__device__ __forceinline__ float dot32(const float *y, const act_t *x) {
    const uint4 *xp = reinterpret_cast<const uint4 *>(x);
    float acc = 0.f;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        uint4 v = xp[q];
        const act2_t *h = reinterpret_cast<const act2_t *>(&v);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f = act2_to_f2(h[i]);
            acc += y[q * 8 + 2 * i] * f.x;
            acc += y[q * 8 + 2 * i + 1] * f.y;
        }
    }
    return acc;
}

#define GEMV_ROW ((blockIdx.x * GEMV_WARPS + (threadIdx.x >> 5)) * (32u / lpr) + ((threadIdx.x & 31u) / lpr))
#define GEMV_BODY(LOAD32)                                                                  \
    GEMV_BODY_EPI(LOAD32, ([&](int m, float v) { out[(size_t)m * out_stride + row] = to_act(v); }))
#define GEMV_BODY_EPI(LOAD32, STORE)                                                       \
    const unsigned sub = threadIdx.x & (lpr - 1);                                          \
    const unsigned subs = K / 32;                                                          \
    float acc[GEMV_MAX_M];                                                                 \
    _Pragma("unroll") for (int m = 0; m < GEMV_MAX_M; ++m) acc[m] = 0.f;                   \
    if (row_ok) {                                                                          \
        for (unsigned s = sub; s < subs; s += lpr) {                                       \
            float y[32];                                                                   \
            LOAD32(row, s, y);                                                             \
            const act_t *xs = x + (size_t)s * 32;                                          \
            for (int m = 0; m < M; ++m) acc[m] += dot32(y, xs + (size_t)m * x_stride);     \
        }                                                                                  \
    }                                                                                      \
    _Pragma("unroll") for (int m = 0; m < GEMV_MAX_M; ++m) {                               \
        float v = acc[m];                                                                  \
        for (unsigned o = lpr >> 1; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o, lpr); \
        acc[m] = v;                                                                        \
    }                                                                                      \
    if (row_ok && sub == 0) {                                                              \
        for (int m = 0; m < M; ++m) STORE(m, acc[m]);                                      \
    }

#define GEMV_INDEXED_HEAD                                                                         \
        const unsigned p = blockIdx.y;                                                            \
        const unsigned e = idx[p];                                                                \
        if (e >= experts) return;                                                                 \
        const act_t *x = xb + (rows_per_pair ? (size_t)p * K : 0);                                \
        act_t *out = ob + (size_t)p * N;                                                          \
        const int M = 1;                                                                          \
        const unsigned x_stride = 0, out_stride = 0;                                              \
        const unsigned row = GEMV_ROW;                               \
        const bool row_ok = row < N;

#define GEMV_GROUPED_ARGS                                                                         \
        unsigned long long w0, unsigned long long w1, unsigned long long w2, unsigned long long w3, \
        unsigned long long s0, unsigned long long s1, unsigned long long s2, unsigned long long s3, \
        unsigned c1, unsigned c2, unsigned c3, const act_t *__restrict__ x, act_t *__restrict__ out, \
        unsigned N, unsigned K, unsigned row_bytes, unsigned lpr

#define GEMV_GROUPED_HEAD                                                                         \
        const int M = 1;                                                                          \
        const unsigned x_stride = 0, out_stride = 0;                                              \
        const unsigned row = GEMV_ROW;                               \
        const bool row_ok = row < N;                                                             \
        const unsigned g = (row >= c1) + (row >= c2) + (row >= c3);                               \
        const unsigned lrow = row - (g == 0 ? 0u : g == 1 ? c1 : g == 2 ? c2 : c3);               \
        const uint8_t *w = (const uint8_t *)(g == 0 ? w0 : g == 1 ? w1 : g == 2 ? w2 : w3);       \
        const uint8_t *sw = (const uint8_t *)(g == 0 ? s0 : g == 1 ? s1 : g == 2 ? s2 : s3);      \
        (void)sw;

#define GEMV_INDEXED_ACC_ARGS                                                                     \
        const unsigned long long *__restrict__ w_table, const unsigned long long *__restrict__ sw_table, \
        const unsigned *__restrict__ idx, const float *__restrict__ pw, const act_t *__restrict__ xb, \
        float *__restrict__ accum, unsigned N, unsigned K, unsigned row_bytes, unsigned experts,  \
        int rows_per_pair, unsigned lpr

#define GEMV_INDEXED_ACC_HEAD                                                                     \
        const unsigned p = blockIdx.y;                                                            \
        const unsigned e = idx[p];                                                                \
        if (e >= experts) return;                                                                 \
        const act_t *x = xb + (rows_per_pair ? (size_t)p * K : 0);                                \
        const float wp = pw[p];                                                                   \
        const int M = 1;                                                                          \
        const unsigned x_stride = 0;                                                              \
        const unsigned row = GEMV_ROW;                               \
        const bool row_ok = row < N;

#define GEMV_INDEXED_ARGS                                                                         \
        const unsigned long long *__restrict__ w_table, const unsigned long long *__restrict__ sw_table, \
        const unsigned *__restrict__ idx, const act_t *__restrict__ xb, act_t *__restrict__ ob,   \
        unsigned N, unsigned K, unsigned row_bytes, unsigned experts, int rows_per_pair, unsigned lpr

#define GEMV_BLOB(NAME, FN, BB, SUBS_PER_BLK)                                                      \
    extern "C" __global__ void NAME(const uint8_t *__restrict__ w, const uint8_t *__restrict__ sw, \
                                    const act_t *__restrict__ x, act_t *__restrict__ out,         \
                                    unsigned N, unsigned K, int M, unsigned x_stride,             \
                                    unsigned out_stride, unsigned row_bytes, unsigned lpr) {      \
        const unsigned row = GEMV_ROW;                               \
        const bool row_ok = row < N;                                                             \
        const uint8_t *wrow = w + (size_t)row * row_bytes;                                        \
        (void)sw;                                                                                 \
        _Pragma("unroll") for (int m = 0; m < GEMV_MAX_M; ++m) {}                                 \
        GEMV_BODY(([&](unsigned r, unsigned s, float *y) {                                        \
            (void)r;                                                                              \
            FN(wrow + (size_t)(s / SUBS_PER_BLK) * (BB), (int)(s % SUBS_PER_BLK), y);             \
        }))                                                                                       \
    }                                                                                             \
    extern "C" __global__ void NAME##_batched(                                                    \
        const unsigned long long *__restrict__ w_ptrs, const unsigned long long *__restrict__ sw_ptrs, \
        const unsigned long long *__restrict__ x_ptrs, const unsigned long long *__restrict__ out_ptrs, \
        unsigned N, unsigned K, unsigned row_bytes, unsigned lpr) {                               \
        const unsigned e = blockIdx.y;                                                            \
        const uint8_t *w = (const uint8_t *)w_ptrs[e];                                            \
        const act_t *x = (const act_t *)x_ptrs[e];                                                \
        act_t *out = (act_t *)out_ptrs[e];                                                        \
        (void)sw_ptrs;                                                                            \
        const int M = 1;                                                                          \
        const unsigned x_stride = 0, out_stride = 0;                                              \
        const unsigned row = GEMV_ROW;                               \
        const bool row_ok = row < N;                                                             \
        const uint8_t *wrow = w + (size_t)row * row_bytes;                                        \
        GEMV_BODY(([&](unsigned r, unsigned s, float *y) {                                        \
            (void)r;                                                                              \
            FN(wrow + (size_t)(s / SUBS_PER_BLK) * (BB), (int)(s % SUBS_PER_BLK), y);             \
        }))                                                                                       \
    } \
    extern "C" __global__ void NAME##_indexed(GEMV_INDEXED_ARGS) {                                \
        GEMV_INDEXED_HEAD                                                                         \
        (void)sw_table;                                                                           \
        const uint8_t *wrow = (const uint8_t *)w_table[e] + (size_t)row * row_bytes;              \
        GEMV_BODY(([&](unsigned r, unsigned s, float *y) {                                        \
            (void)r;                                                                              \
            FN(wrow + (size_t)(s / SUBS_PER_BLK) * (BB), (int)(s % SUBS_PER_BLK), y);             \
        }))                                                                                       \
    } \
    extern "C" __global__ void NAME##_grouped(GEMV_GROUPED_ARGS) {                                \
        GEMV_GROUPED_HEAD                                                                         \
        const uint8_t *wrow = w + (size_t)lrow * row_bytes;                                       \
        GEMV_BODY(([&](unsigned r, unsigned s, float *y) {                                        \
            (void)r;                                                                              \
            FN(wrow + (size_t)(s / SUBS_PER_BLK) * (BB), (int)(s % SUBS_PER_BLK), y);             \
        }))                                                                                       \
    }                                                                                             \
    extern "C" __global__ void NAME##_indexed_acc(GEMV_INDEXED_ACC_ARGS) {                        \
        GEMV_INDEXED_ACC_HEAD                                                                     \
        (void)sw_table;                                                                           \
        const uint8_t *wrow = (const uint8_t *)w_table[e] + (size_t)row * row_bytes;              \
        GEMV_BODY_EPI(([&](unsigned r, unsigned s, float *y) {                                    \
            (void)r;                                                                              \
            FN(wrow + (size_t)(s / SUBS_PER_BLK) * (BB), (int)(s % SUBS_PER_BLK), y);             \
        }), ([&](int, float v) { atomicAdd(accum + row, wp * v); }))                             \
    }

#define GEMV_SYN(NAME, FN)                                                                         \
    extern "C" __global__ void NAME(const uint8_t *__restrict__ w, const uint8_t *__restrict__ sw, \
                                    const act_t *__restrict__ x, act_t *__restrict__ out,         \
                                    unsigned N, unsigned K, int M, unsigned x_stride,             \
                                    unsigned out_stride, unsigned row_bytes, unsigned lpr) {      \
        const unsigned row = GEMV_ROW;                               \
        const bool row_ok = row < N;                                                             \
        (void)row_bytes;                                                                          \
        GEMV_BODY(([&](unsigned r, unsigned s, float *y) { FN(w, sw, r, K, s, y); }))             \
    }                                                                                             \
    extern "C" __global__ void NAME##_batched(                                                    \
        const unsigned long long *__restrict__ w_ptrs, const unsigned long long *__restrict__ sw_ptrs, \
        const unsigned long long *__restrict__ x_ptrs, const unsigned long long *__restrict__ out_ptrs, \
        unsigned N, unsigned K, unsigned row_bytes, unsigned lpr) {                               \
        const unsigned e = blockIdx.y;                                                            \
        const uint8_t *w = (const uint8_t *)w_ptrs[e];                                            \
        const uint8_t *sw = (const uint8_t *)sw_ptrs[e];                                          \
        const act_t *x = (const act_t *)x_ptrs[e];                                                \
        act_t *out = (act_t *)out_ptrs[e];                                                        \
        (void)row_bytes;                                                                          \
        const int M = 1;                                                                          \
        const unsigned x_stride = 0, out_stride = 0;                                              \
        const unsigned row = GEMV_ROW;                               \
        const bool row_ok = row < N;                                                             \
        GEMV_BODY(([&](unsigned r, unsigned s, float *y) { FN(w, sw, r, K, s, y); }))             \
    }                                                                                             \
    extern "C" __global__ void NAME##_indexed(GEMV_INDEXED_ARGS) {                                \
        GEMV_INDEXED_HEAD                                                                         \
        (void)row_bytes;                                                                          \
        const uint8_t *w = (const uint8_t *)w_table[e];                                           \
        const uint8_t *sw = (const uint8_t *)sw_table[e];                                         \
        GEMV_BODY(([&](unsigned r, unsigned s, float *y) { FN(w, sw, r, K, s, y); }))             \
    } \
    extern "C" __global__ void NAME##_grouped(GEMV_GROUPED_ARGS) {                                \
        GEMV_GROUPED_HEAD                                                                         \
        (void)row_bytes;                                                                          \
        GEMV_BODY(([&](unsigned r, unsigned s, float *y) { (void)r; FN(w, sw, lrow, K, s, y); })) \
    }                                                                                             \
    extern "C" __global__ void NAME##_indexed_acc(GEMV_INDEXED_ACC_ARGS) {                        \
        GEMV_INDEXED_ACC_HEAD                                                                     \
        (void)row_bytes;                                                                          \
        const uint8_t *w = (const uint8_t *)w_table[e];                                           \
        const uint8_t *sw = (const uint8_t *)sw_table[e];                                         \
        GEMV_BODY_EPI(([&](unsigned r, unsigned s, float *y) { FN(w, sw, r, K, s, y); }),         \
                      ([&](int, float v) { atomicAdd(accum + row, wp * v); }))                    \
    }

GEMV_BLOB(gemv_sq1, deq_sq<1>, 52, 8)
GEMV_BLOB(gemv_sq2, deq_sq<2>, 84, 8)
GEMV_BLOB(gemv_sq3, deq_sq<3>, 116, 8)
GEMV_BLOB(gemv_sq4, deq_sq<4>, 148, 8)
GEMV_BLOB(gemv_sq5, deq_sq<5>, 180, 8)
GEMV_BLOB(gemv_sq6, deq_sq<6>, 212, 8)
GEMV_BLOB(gemv_sq7, deq_sq<7>, 244, 8)
GEMV_BLOB(gemv_sq8, deq_sq<8>, 276, 8)

GEMV_BLOB(gemv_q4_0, deq_q4_0, 18, 1)
GEMV_BLOB(gemv_q4_1, deq_q4_1, 20, 1)
GEMV_BLOB(gemv_q5_0, deq_q5_0, 22, 1)
GEMV_BLOB(gemv_q5_1, deq_q5_1, 24, 1)
GEMV_BLOB(gemv_q8_0, deq_q8_0, 34, 1)
GEMV_BLOB(gemv_q1_0, deq_q1_0, 18, 4)
GEMV_BLOB(gemv_q2_0, deq_q2_0, 18, 2)
__device__ __forceinline__ float fp4_nib_f(unsigned nib) {
    unsigned mag = nib & 7u;
    unsigned lut = (mag < 4u) ? 0x03020100u : 0x0C080604u;
    float v = (float)((lut >> ((mag & 3u) * 8u)) & 0xFFu);
    return (nib & 8u) ? -v : v;
}

__device__ __forceinline__ float dot4_mxfp4_pair(uint32_t q, act2_t lo0, act2_t lo1, act2_t hi0, act2_t hi1) {
    float2 fl0 = act2_to_f2(lo0);
    float2 fl1 = act2_to_f2(lo1);
    float2 fh0 = act2_to_f2(hi0);
    float2 fh1 = act2_to_f2(hi1);
    float s = 0.f;
    s = fmaf(fp4_nib_f(q & 0xFu), fl0.x, s);
    s = fmaf(fp4_nib_f((q >> 4) & 0xFu), fh0.x, s);
    s = fmaf(fp4_nib_f((q >> 8) & 0xFu), fl0.y, s);
    s = fmaf(fp4_nib_f((q >> 12) & 0xFu), fh0.y, s);
    s = fmaf(fp4_nib_f((q >> 16) & 0xFu), fl1.x, s);
    s = fmaf(fp4_nib_f((q >> 20) & 0xFu), fh1.x, s);
    s = fmaf(fp4_nib_f((q >> 24) & 0xFu), fl1.y, s);
    s = fmaf(fp4_nib_f((q >> 28) & 0xFu), fh1.y, s);
    return s;
}

__device__ __forceinline__ float dot32_mxfp4(const uint8_t *__restrict__ blk, const act_t *__restrict__ x) {
    unsigned long long addr = (unsigned long long)blk;
    unsigned off = (unsigned)(addr & 3ull);
    const uint32_t *p = (const uint32_t *)(addr & ~3ull);
    uint32_t r0 = __ldg(p);
    uint32_t r1 = __ldg(p + 1);
    uint32_t r2 = __ldg(p + 2);
    uint32_t r3 = __ldg(p + 3);
    uint32_t r4 = __ldg(p + 4);
    uint8_t e8m0 = (uint8_t)(r0 >> (off * 8u));
    uint32_t q0, q1, q2, q3;
    if (off == 3u) {
        q0 = r1; q1 = r2; q2 = r3; q3 = r4;
    } else {
        unsigned sh = (off + 1u) * 8u;
        q0 = __funnelshift_r(r0, r1, sh);
        q1 = __funnelshift_r(r1, r2, sh);
        q2 = __funnelshift_r(r2, r3, sh);
        q3 = __funnelshift_r(r3, r4, sh);
    }
    const uint4 *xp = reinterpret_cast<const uint4 *>(x);
    uint4 xv0 = xp[0], xv1 = xp[1], xv2 = xp[2], xv3 = xp[3];
    const act2_t *h0 = reinterpret_cast<const act2_t *>(&xv0);
    const act2_t *h1 = reinterpret_cast<const act2_t *>(&xv1);
    const act2_t *h2 = reinterpret_cast<const act2_t *>(&xv2);
    const act2_t *h3 = reinterpret_cast<const act2_t *>(&xv3);
    float sum = dot4_mxfp4_pair(q0, h0[0], h0[1], h2[0], h2[1])
              + dot4_mxfp4_pair(q1, h0[2], h0[3], h2[2], h2[3])
              + dot4_mxfp4_pair(q2, h1[0], h1[1], h3[0], h3[1])
              + dot4_mxfp4_pair(q3, h1[2], h1[3], h3[2], h3[3]);
    return e8m0_half(e8m0) * sum;
}

#define GEMV_MXFP4_BODY_EPI(WROW_EXPR, STORE)                                                      \
    const unsigned sub = threadIdx.x & (lpr - 1);                                                  \
    const unsigned subs = K / 32;                                                                  \
    float acc[GEMV_MAX_M];                                                                         \
    _Pragma("unroll") for (int m = 0; m < GEMV_MAX_M; ++m) acc[m] = 0.f;                           \
    if (row_ok) {                                                                                  \
        const uint8_t *wrow_ = (WROW_EXPR);                                                        \
        for (unsigned s = sub; s < subs; s += lpr) {                                               \
            const uint8_t *blk = wrow_ + (size_t)s * 17;                                           \
            const act_t *xs = x + (size_t)s * 32;                                                  \
            for (int m = 0; m < M; ++m) acc[m] += dot32_mxfp4(blk, xs + (size_t)m * x_stride);     \
        }                                                                                          \
    }                                                                                              \
    _Pragma("unroll") for (int m = 0; m < GEMV_MAX_M; ++m) {                                       \
        float v = acc[m];                                                                          \
        for (unsigned o = lpr >> 1; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o, lpr); \
        acc[m] = v;                                                                                \
    }                                                                                              \
    if (row_ok && sub == 0) {                                                                      \
        for (int m = 0; m < M; ++m) STORE(m, acc[m]);                                              \
    }

extern "C" __global__ void gemv_mxfp4(const uint8_t *__restrict__ w, const uint8_t *__restrict__ sw,
                                      const act_t *__restrict__ x, act_t *__restrict__ out,
                                      unsigned N, unsigned K, int M, unsigned x_stride,
                                      unsigned out_stride, unsigned row_bytes, unsigned lpr) {
    const unsigned row = GEMV_ROW;
    const bool row_ok = row < N;
    (void)sw;
    GEMV_MXFP4_BODY_EPI(w + (size_t)row * row_bytes,
                        ([&](int m, float v) { out[(size_t)m * out_stride + row] = to_act(v); }))
}

extern "C" __global__ void gemv_mxfp4_batched(
    const unsigned long long *__restrict__ w_ptrs, const unsigned long long *__restrict__ sw_ptrs,
    const unsigned long long *__restrict__ x_ptrs, const unsigned long long *__restrict__ out_ptrs,
    unsigned N, unsigned K, unsigned row_bytes, unsigned lpr) {
    const unsigned e = blockIdx.y;
    const uint8_t *w = (const uint8_t *)w_ptrs[e];
    const act_t *x = (const act_t *)x_ptrs[e];
    act_t *out = (act_t *)out_ptrs[e];
    (void)sw_ptrs;
    const int M = 1;
    const unsigned x_stride = 0, out_stride = 0;
    const unsigned row = GEMV_ROW;
    const bool row_ok = row < N;
    GEMV_MXFP4_BODY_EPI(w + (size_t)row * row_bytes,
                        ([&](int m, float v) { out[(size_t)m * out_stride + row] = to_act(v); }))
}

extern "C" __global__ void gemv_mxfp4_indexed(GEMV_INDEXED_ARGS) {
    GEMV_INDEXED_HEAD
    (void)sw_table;
    GEMV_MXFP4_BODY_EPI((const uint8_t *)w_table[e] + (size_t)row * row_bytes,
                        ([&](int m, float v) { out[(size_t)m * out_stride + row] = to_act(v); }))
}

extern "C" __global__ void gemv_mxfp4_grouped(GEMV_GROUPED_ARGS) {
    GEMV_GROUPED_HEAD
    GEMV_MXFP4_BODY_EPI(w + (size_t)lrow * row_bytes,
                        ([&](int m, float v) { out[(size_t)m * out_stride + row] = to_act(v); }))
}

extern "C" __global__ void gemv_mxfp4_indexed_acc(GEMV_INDEXED_ACC_ARGS) {
    GEMV_INDEXED_ACC_HEAD
    (void)sw_table;
    GEMV_MXFP4_BODY_EPI((const uint8_t *)w_table[e] + (size_t)row * row_bytes,
                        ([&](int, float v) { atomicAdd(accum + row, wp * v); }))
}

extern "C" __global__ void gemv_mxfp4_indexed_relu2c(GEMV_INDEXED_ARGS, float lim) {
    GEMV_INDEXED_HEAD
    (void)sw_table;
    const float inv_lim = 1.0f / lim;
    GEMV_MXFP4_BODY_EPI((const uint8_t *)w_table[e] + (size_t)row * row_bytes,
                        ([&](int, float acc_v) {
                            float v = act_to_f(to_act(acc_v));
                            float r = 0.f;
                            if (v > 0.f) {
                                float c = act_to_f(to_act(lim * tanhf(v * inv_lim)));
                                r = c * c;
                            }
                            out[row] = to_act(r);
                        }))
}
GEMV_BLOB(gemv_nvfp4, deq_nvfp4, 36, 2)
GEMV_BLOB(gemv_iq4_nl, deq_iq4_nl, 18, 1)
GEMV_BLOB(gemv_q2_k, deq_q2_k, 84, 8)
GEMV_BLOB(gemv_q3_k, deq_q3_k, 110, 8)
GEMV_BLOB(gemv_q4_k, deq_q4_k, 144, 8)
GEMV_BLOB(gemv_q5_k, deq_q5_k, 176, 8)
GEMV_BLOB(gemv_q6_k, deq_q6_k, 210, 8)
GEMV_BLOB(gemv_iq4_xs, deq_iq4_xs, 136, 8)
GEMV_BLOB(gemv_iq2_xxs, deq_iq2_xxs, 66, 8)
GEMV_BLOB(gemv_iq2_xs, deq_iq2_xs, 74, 8)
GEMV_BLOB(gemv_iq2_s, deq_iq2_s, 82, 8)
GEMV_BLOB(gemv_iq3_xxs, deq_iq3_xxs, 98, 8)
GEMV_BLOB(gemv_iq3_s, deq_iq3_s, 110, 8)

__device__ __forceinline__ float dot32_iq3_s128(const uint8_t *__restrict__ b, int sb, const act_t *__restrict__ x) {
    float d = rd_f16(b, 0);
    float db = d * (float)(1 + 2 * (int)((b[54 + (sb >> 1)] >> (4 * (sb & 1))) & 0xF));
    unsigned qh = b[34 + sb];
    const uint8_t *qs = b + 2 + sb * 8;
    const uint16_t *sg16 = reinterpret_cast<const uint16_t *>(b + 38 + sb * 4);
    unsigned sg = (unsigned)sg16[0] | ((unsigned)sg16[1] << 16);
    const uint4 *xp = reinterpret_cast<const uint4 *>(x);
    float sum = 0.f;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        uint4 xv = xp[q];
        const act2_t *h = reinterpret_cast<const act2_t *>(&xv);
        unsigned g0 = (unsigned)qs[q * 2]     | (((qh >> (q * 2))     & 1u) << 8);
        unsigned g1 = (unsigned)qs[q * 2 + 1] | (((qh >> (q * 2 + 1)) & 1u) << 8);
        uint32_t w0 = __ldg(iq3s_grid + g0);
        uint32_t w1 = __ldg(iq3s_grid + g1);
        unsigned s8 = (sg >> (q * 8)) & 0xFFu;
        float2 f0 = act2_to_f2(h[0]);
        float2 f1 = act2_to_f2(h[1]);
        float2 f2 = act2_to_f2(h[2]);
        float2 f3 = act2_to_f2(h[3]);
        sum = fmaf((s8 & 0x01u) ? -(float)(w0 & 0xFFu)        : (float)(w0 & 0xFFu),        f0.x, sum);
        sum = fmaf((s8 & 0x02u) ? -(float)((w0 >> 8) & 0xFFu) : (float)((w0 >> 8) & 0xFFu), f0.y, sum);
        sum = fmaf((s8 & 0x04u) ? -(float)((w0 >> 16) & 0xFFu): (float)((w0 >> 16) & 0xFFu),f1.x, sum);
        sum = fmaf((s8 & 0x08u) ? -(float)(w0 >> 24)          : (float)(w0 >> 24),          f1.y, sum);
        sum = fmaf((s8 & 0x10u) ? -(float)(w1 & 0xFFu)        : (float)(w1 & 0xFFu),        f2.x, sum);
        sum = fmaf((s8 & 0x20u) ? -(float)((w1 >> 8) & 0xFFu) : (float)((w1 >> 8) & 0xFFu), f2.y, sum);
        sum = fmaf((s8 & 0x40u) ? -(float)((w1 >> 16) & 0xFFu): (float)((w1 >> 16) & 0xFFu),f3.x, sum);
        sum = fmaf((s8 & 0x80u) ? -(float)(w1 >> 24)          : (float)(w1 >> 24),          f3.y, sum);
    }
    return db * sum;
}

#define GEMV_IQ3S128_BODY_EPI(WROW_EXPR, STORE)                                                    \
    const unsigned sub = threadIdx.x & (lpr - 1);                                                  \
    const unsigned subs = K / 32;                                                                  \
    float acc[GEMV_MAX_M];                                                                         \
    _Pragma("unroll") for (int m = 0; m < GEMV_MAX_M; ++m) acc[m] = 0.f;                           \
    if (row_ok) {                                                                                  \
        const uint8_t *wrow_ = (WROW_EXPR);                                                        \
        for (unsigned s = sub; s < subs; s += lpr) {                                               \
            const uint8_t *blk = wrow_ + (size_t)(s >> 2) * 56;                                    \
            int sb = (int)(s & 3u);                                                                \
            const act_t *xs = x + (size_t)s * 32;                                                  \
            for (int m = 0; m < M; ++m) acc[m] += dot32_iq3_s128(blk, sb, xs + (size_t)m * x_stride); \
        }                                                                                          \
    }                                                                                              \
    _Pragma("unroll") for (int m = 0; m < GEMV_MAX_M; ++m) {                                       \
        float v = acc[m];                                                                          \
        for (unsigned o = lpr >> 1; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o, lpr); \
        acc[m] = v;                                                                                \
    }                                                                                              \
    if (row_ok && sub == 0) {                                                                      \
        for (int m = 0; m < M; ++m) STORE(m, acc[m]);                                              \
    }

extern "C" __global__ void gemv_iq3_s128(const uint8_t *__restrict__ w, const uint8_t *__restrict__ sw,
                                         const act_t *__restrict__ x, act_t *__restrict__ out,
                                         unsigned N, unsigned K, int M, unsigned x_stride,
                                         unsigned out_stride, unsigned row_bytes, unsigned lpr) {
    const unsigned row = GEMV_ROW;
    const bool row_ok = row < N;
    (void)sw;
    GEMV_IQ3S128_BODY_EPI(w + (size_t)row * row_bytes,
                          ([&](int m, float v) { out[(size_t)m * out_stride + row] = to_act(v); }))
}

extern "C" __global__ void gemv_iq3_s128_batched(
    const unsigned long long *__restrict__ w_ptrs, const unsigned long long *__restrict__ sw_ptrs,
    const unsigned long long *__restrict__ x_ptrs, const unsigned long long *__restrict__ out_ptrs,
    unsigned N, unsigned K, unsigned row_bytes, unsigned lpr) {
    const unsigned e = blockIdx.y;
    const uint8_t *w = (const uint8_t *)w_ptrs[e];
    const act_t *x = (const act_t *)x_ptrs[e];
    act_t *out = (act_t *)out_ptrs[e];
    (void)sw_ptrs;
    const int M = 1;
    const unsigned x_stride = 0, out_stride = 0;
    const unsigned row = GEMV_ROW;
    const bool row_ok = row < N;
    GEMV_IQ3S128_BODY_EPI(w + (size_t)row * row_bytes,
                          ([&](int m, float v) { out[(size_t)m * out_stride + row] = to_act(v); }))
}

extern "C" __global__ void gemv_iq3_s128_indexed(GEMV_INDEXED_ARGS) {
    GEMV_INDEXED_HEAD
    (void)sw_table;
    GEMV_IQ3S128_BODY_EPI((const uint8_t *)w_table[e] + (size_t)row * row_bytes,
                          ([&](int m, float v) { out[(size_t)m * out_stride + row] = to_act(v); }))
}

extern "C" __global__ void gemv_iq3_s128_grouped(GEMV_GROUPED_ARGS) {
    GEMV_GROUPED_HEAD
    GEMV_IQ3S128_BODY_EPI(w + (size_t)lrow * row_bytes,
                          ([&](int m, float v) { out[(size_t)m * out_stride + row] = to_act(v); }))
}

extern "C" __global__ void gemv_iq3_s128_indexed_acc(GEMV_INDEXED_ACC_ARGS) {
    GEMV_INDEXED_ACC_HEAD
    (void)sw_table;
    GEMV_IQ3S128_BODY_EPI((const uint8_t *)w_table[e] + (size_t)row * row_bytes,
                          ([&](int, float v) { atomicAdd(accum + row, wp * v); }))
}

extern "C" __global__ void gemv_iq3_s128_indexed_swiglu(GEMV_INDEXED_ARGS) {
    const unsigned p = blockIdx.y;
    const unsigned e = idx[p];
    if (e >= experts) return;
    (void)sw_table;
    const act_t *x = xb + (rows_per_pair ? (size_t)p * K : 0);
    act_t *out = ob + (size_t)p * N;
    const unsigned row = GEMV_ROW;
    const bool row_ok = row < N;
    const unsigned sub = threadIdx.x & (lpr - 1);
    const unsigned subs = K / 32;
    float acc_g = 0.f, acc_u = 0.f;
    if (row_ok) {
        const uint8_t *wbase = (const uint8_t *)w_table[e];
        const uint8_t *wg = wbase + (size_t)row * row_bytes;
        const uint8_t *wu = wbase + (size_t)(row + N) * row_bytes;
        for (unsigned s = sub; s < subs; s += lpr) {
            const act_t *xs = x + (size_t)s * 32;
            const size_t boff = (size_t)(s >> 2) * 56;
            const int sb = (int)(s & 3u);
            acc_g += dot32_iq3_s128(wg + boff, sb, xs);
            acc_u += dot32_iq3_s128(wu + boff, sb, xs);
        }
    }
    for (unsigned o = lpr >> 1; o > 0; o >>= 1) {
        acc_g += __shfl_down_sync(0xffffffffu, acc_g, o, lpr);
        acc_u += __shfl_down_sync(0xffffffffu, acc_u, o, lpr);
    }
    if (row_ok && sub == 0) {
        float silu_g = acc_g / (1.f + __expf(-acc_g));
        out[row] = to_act(silu_g * acc_u);
    }
}
GEMV_BLOB(gemv_iq1_s, deq_iq1_s, 50, 8)
GEMV_BLOB(gemv_iq1_m, deq_iq1_m, 56, 8)
GEMV_BLOB(gemv_tq1_0, deq_tq1_0, 54, 8)
GEMV_BLOB(gemv_tq2_0, deq_tq2_0, 66, 8)

extern "C" __global__ void quantize_q8_1_syn(const act_t *__restrict__ x,
                                             int *__restrict__ out_i,
                                             unsigned K, unsigned M, unsigned x_stride) {
    const unsigned blocks_per_row = K >> 5;
    const unsigned nblk = K >> 7;
    const unsigned g_warp = blockIdx.x * 4 + (threadIdx.x >> 5);
    const unsigned total_blocks = M * blocks_per_row;
    if (g_warp >= total_blocks) return;
    const unsigned lane = threadIdx.x & 31u;
    const unsigned row = g_warp / blocks_per_row;
    const unsigned blk32 = g_warp % blocks_per_row;
    const unsigned b = blk32 >> 2;
    const unsigned sb = blk32 & 3u;

    const act_t *xp = x + (size_t)row * x_stride + (size_t)blk32 * 32;
#ifdef SYN_ACT_BF16
    float v = __bfloat162float(xp[lane]);
#else
    float v = __half2float(xp[lane]);
#endif
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    float d = amax * (1.0f / 127.0f);
    float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(v * id);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    int sumi = q;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sumi += __shfl_xor_sync(0xffffffffu, sumi, o);

    int *row_i = out_i + (size_t)row * ((size_t)nblk * 40);
    int q0 = __shfl_sync(0xffffffffu, q, (lane & ~3u) + 0);
    int q1 = __shfl_sync(0xffffffffu, q, (lane & ~3u) + 1);
    int q2 = __shfl_sync(0xffffffffu, q, (lane & ~3u) + 2);
    int q3 = __shfl_sync(0xffffffffu, q, (lane & ~3u) + 3);
    if ((lane & 3u) == 0) {
        uint32_t packed = ((uint32_t)(q0 & 0xFF))
                        | ((uint32_t)(q1 & 0xFF) << 8)
                        | ((uint32_t)(q2 & 0xFF) << 16)
                        | ((uint32_t)(q3 & 0xFF) << 24);
        unsigned widx = sb * 8 + (lane >> 2);
        row_i[(size_t)widx * nblk + b] = (int)packed;
    }
    if (lane == 0) {
        float *row_f = reinterpret_cast<float *>(row_i);
        row_f[(size_t)(32 + sb) * nblk + b] = d;
        row_f[(size_t)(36 + sb) * nblk + b] = d * (float)sumi;
    }
}

template <int M_STATIC>
__device__ __forceinline__ void ptq_dp4a_block_t(const uint8_t *__restrict__ blk,
                                                 const int *__restrict__ q8_i,
                                                 unsigned nblk,
                                                 unsigned b,
                                                 float acc[M_STATIC]) {
    const uint32_t *u = reinterpret_cast<const uint32_t *>(blk);
    const uint32_t qs0 = __ldg(u + 0);
    const uint32_t qs1 = __ldg(u + 1);
    const uint32_t qs2 = __ldg(u + 2);
    const uint32_t qs3 = __ldg(u + 3);
    const uint32_t qs4 = __ldg(u + 4);
    const uint32_t qs5 = __ldg(u + 5);
    const uint32_t tail = __ldg(u + 6);
    const float d_w = __half2float(__ushort_as_half((uint16_t)(tail >> 16)));
    const size_t m_stride = (size_t)nblk * 40;

    int sumi[M_STATIC][4];
#pragma unroll
    for (int m = 0; m < M_STATIC; ++m) {
        sumi[m][0] = 0; sumi[m][1] = 0; sumi[m][2] = 0; sumi[m][3] = 0;
    }

    const uint32_t g16[4] = {qs0, qs1, qs2, qs3};
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        uint32_t v_lo = __byte_perm(g16[g], 0u, 0x4140u);
        uint32_t v_hi = __byte_perm(g16[g], 0u, 0x4342u);
#pragma unroll
        for (int t = 0; t < 5; ++t) {
            uint32_t w_lo = v_lo * 3u;
            uint32_t w_hi = v_hi * 3u;
            v_lo = w_lo & 0x00FF00FFu;
            v_hi = w_hi & 0x00FF00FFu;
            int q = (int)__byte_perm(w_lo, w_hi, 0x7531u);
            const int e = t * 16 + 4 * g;
            const int sb = e >> 5;
            const size_t woff = (size_t)(e >> 2) * nblk + b;
#pragma unroll
            for (int m = 0; m < M_STATIC; ++m) {
                int xv = __ldg(q8_i + (size_t)m * m_stride + woff);
                sumi[m][sb] = __dp4a(q, xv, sumi[m][sb]);
            }
        }
    }

    const uint32_t g8[2] = {qs4, qs5};
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        uint32_t v_lo = __byte_perm(g8[g], 0u, 0x4140u);
        uint32_t v_hi = __byte_perm(g8[g], 0u, 0x4342u);
#pragma unroll
        for (int t = 0; t < 5; ++t) {
            uint32_t w_lo = v_lo * 3u;
            uint32_t w_hi = v_hi * 3u;
            v_lo = w_lo & 0x00FF00FFu;
            v_hi = w_hi & 0x00FF00FFu;
            int q = (int)__byte_perm(w_lo, w_hi, 0x7531u);
            const int e = 80 + t * 8 + 4 * g;
            const int sb = e >> 5;
            const size_t woff = (size_t)(e >> 2) * nblk + b;
#pragma unroll
            for (int m = 0; m < M_STATIC; ++m) {
                int xv = __ldg(q8_i + (size_t)m * m_stride + woff);
                sumi[m][sb] = __dp4a(q, xv, sumi[m][sb]);
            }
        }
    }

    uint32_t vh = (tail & 0xFFu) | ((tail & 0xFF00u) << 8);
#pragma unroll
    for (int t = 0; t < 2; ++t) {
        uint32_t w0 = vh * 3u;
        vh = w0 & 0x00FF00FFu;
        uint32_t w1 = vh * 3u;
        vh = w1 & 0x00FF00FFu;
        int q = (int)__byte_perm(w0, w1, 0x7531u);
        const size_t woff = (size_t)(30 + t) * nblk + b;
#pragma unroll
        for (int m = 0; m < M_STATIC; ++m) {
            int xv = __ldg(q8_i + (size_t)m * m_stride + woff);
            sumi[m][3] = __dp4a(q, xv, sumi[m][3]);
        }
    }

    const float *q8_f = reinterpret_cast<const float *>(q8_i);
#pragma unroll
    for (int m = 0; m < M_STATIC; ++m) {
        const float *fm = q8_f + (size_t)m * m_stride;
        float s = 0.f;
#pragma unroll
        for (int sb = 0; sb < 4; ++sb) {
            float dx = __ldg(fm + (size_t)(32 + sb) * nblk + b);
            float sx = __ldg(fm + (size_t)(36 + sb) * nblk + b);
            s += fmaf(dx, (float)sumi[m][sb], -sx);
        }
        acc[m] = fmaf(d_w, s, acc[m]);
    }
}

template <int M_STATIC>
__device__ __forceinline__ void gemv_ptq1_0_dp4a_impl(const uint8_t *__restrict__ w,
                                                      const int *__restrict__ q8_i,
                                                      act_t *__restrict__ out,
                                                      unsigned N, unsigned K,
                                                      unsigned out_stride, unsigned row_bytes, unsigned lpr) {
    const unsigned row = GEMV_ROW;
    const bool row_ok = row < N;
    const unsigned sub = threadIdx.x & (lpr - 1);
    const unsigned nblk = K >> 7;
    float acc[M_STATIC];
#pragma unroll
    for (int m = 0; m < M_STATIC; ++m) acc[m] = 0.f;
    if (row_ok) {
        const uint8_t *wrow = w + (size_t)row * row_bytes;
        for (unsigned b = sub; b < nblk; b += lpr) {
            ptq_dp4a_block_t<M_STATIC>(wrow + (size_t)b * 28, q8_i, nblk, b, acc);
        }
    }
#pragma unroll
    for (int m = 0; m < M_STATIC; ++m) {
        float v = acc[m];
        for (unsigned o = lpr >> 1; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o, lpr);
        acc[m] = v;
    }
    if (row_ok && sub == 0) {
#pragma unroll
        for (int m = 0; m < M_STATIC; ++m) out[(size_t)m * out_stride + row] = to_act(acc[m]);
    }
}

#define PTQ1_DP4A_ENTRY(NAME, M_CONST)                                                              \
extern "C" __global__ void NAME(const uint8_t *__restrict__ w,                                      \
                                const int *__restrict__ q8_i,                                       \
                                act_t *__restrict__ out,                                            \
                                unsigned N, unsigned K,                                             \
                                unsigned out_stride, unsigned row_bytes, unsigned lpr) {            \
    gemv_ptq1_0_dp4a_impl<M_CONST>(w, q8_i, out, N, K, out_stride, row_bytes, lpr);                 \
}

PTQ1_DP4A_ENTRY(gemv_ptq1_0_dp4a_m1, 1)
PTQ1_DP4A_ENTRY(gemv_ptq1_0_dp4a_m2, 2)
PTQ1_DP4A_ENTRY(gemv_ptq1_0_dp4a_m3, 3)
PTQ1_DP4A_ENTRY(gemv_ptq1_0_dp4a_m4, 4)
PTQ1_DP4A_ENTRY(gemv_ptq1_0_dp4a_m5, 5)
PTQ1_DP4A_ENTRY(gemv_ptq1_0_dp4a_m6, 6)
PTQ1_DP4A_ENTRY(gemv_ptq1_0_dp4a_m7, 7)
PTQ1_DP4A_ENTRY(gemv_ptq1_0_dp4a_m8, 8)

__device__ __forceinline__ float ptq_dp4a_block_m1_smem(
    const uint8_t *__restrict__ blk,
    const int *__restrict__ s_q8,
    unsigned nblk,
    unsigned b
) {
    const uint32_t *u = reinterpret_cast<const uint32_t *>(blk);
    const uint32_t qs0 = __ldg(u + 0);
    const uint32_t qs1 = __ldg(u + 1);
    const uint32_t qs2 = __ldg(u + 2);
    const uint32_t qs3 = __ldg(u + 3);
    const uint32_t qs4 = __ldg(u + 4);
    const uint32_t qs5 = __ldg(u + 5);
    const uint32_t tail = __ldg(u + 6);
    const float d_w = __half2float(__ushort_as_half((uint16_t)(tail >> 16)));

    int sumi0 = 0, sumi1 = 0, sumi2 = 0, sumi3 = 0;

    const uint32_t g16[4] = {qs0, qs1, qs2, qs3};
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        uint32_t v_lo = __byte_perm(g16[g], 0u, 0x4140u);
        uint32_t v_hi = __byte_perm(g16[g], 0u, 0x4342u);
#pragma unroll
        for (int t = 0; t < 5; ++t) {
            uint32_t w_lo = v_lo * 3u;
            uint32_t w_hi = v_hi * 3u;
            v_lo = w_lo & 0x00FF00FFu;
            v_hi = w_hi & 0x00FF00FFu;
            int q = (int)__byte_perm(w_lo, w_hi, 0x7531u);
            const int e = t * 16 + 4 * g;
            const int xv = s_q8[(e >> 2) * nblk + b];
            const int sb = e >> 5;
            if (sb == 0) sumi0 = __dp4a(q, xv, sumi0);
            else if (sb == 1) sumi1 = __dp4a(q, xv, sumi1);
            else sumi2 = __dp4a(q, xv, sumi2);
        }
    }

    const uint32_t g8[2] = {qs4, qs5};
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        uint32_t v_lo = __byte_perm(g8[g], 0u, 0x4140u);
        uint32_t v_hi = __byte_perm(g8[g], 0u, 0x4342u);
#pragma unroll
        for (int t = 0; t < 5; ++t) {
            uint32_t w_lo = v_lo * 3u;
            uint32_t w_hi = v_hi * 3u;
            v_lo = w_lo & 0x00FF00FFu;
            v_hi = w_hi & 0x00FF00FFu;
            int q = (int)__byte_perm(w_lo, w_hi, 0x7531u);
            const int e = 80 + t * 8 + 4 * g;
            const int xv = s_q8[(e >> 2) * nblk + b];
            if ((e >> 5) == 2) sumi2 = __dp4a(q, xv, sumi2);
            else sumi3 = __dp4a(q, xv, sumi3);
        }
    }

    uint32_t vh = (tail & 0xFFu) | ((tail & 0xFF00u) << 8);
#pragma unroll
    for (int t = 0; t < 2; ++t) {
        uint32_t w0 = vh * 3u;
        vh = w0 & 0x00FF00FFu;
        uint32_t w1 = vh * 3u;
        vh = w1 & 0x00FF00FFu;
        int q = (int)__byte_perm(w0, w1, 0x7531u);
        const int xv = s_q8[(30 + t) * nblk + b];
        sumi3 = __dp4a(q, xv, sumi3);
    }

    const float *sf = reinterpret_cast<const float *>(s_q8);
    float s = fmaf(sf[32 * nblk + b], (float)sumi0, -sf[36 * nblk + b]);
    s += fmaf(sf[33 * nblk + b], (float)sumi1, -sf[37 * nblk + b]);
    s += fmaf(sf[34 * nblk + b], (float)sumi2, -sf[38 * nblk + b]);
    s += fmaf(sf[35 * nblk + b], (float)sumi3, -sf[39 * nblk + b]);
    return d_w * s;
}

extern "C" __global__ void gemv_ptq1_0_dp4a_m1_smem(
    const uint8_t *__restrict__ w,
    const int *__restrict__ q8_i,
    act_t *__restrict__ out,
    unsigned N,
    unsigned K,
    unsigned row_bytes,
    unsigned lpr
) {
    extern __shared__ int s_q8[];
    const unsigned nblk = K >> 7;
    const unsigned q8_ints = nblk * 40;
    for (unsigned i = threadIdx.x; i < q8_ints; i += GEMV_WARPS * 32) {
        s_q8[i] = __ldg(q8_i + i);
    }
    __syncthreads();

    const unsigned row = GEMV_ROW;
    const bool row_ok = row < N;
    const unsigned sub = threadIdx.x & (lpr - 1);
    float acc = 0.f;
    if (row_ok) {
        const uint8_t *wrow = w + (size_t)row * row_bytes;
        for (unsigned b = sub; b < nblk; b += lpr) {
            acc += ptq_dp4a_block_m1_smem(wrow + (size_t)b * 28, s_q8, nblk, b);
        }
    }
    for (unsigned o = lpr >> 1; o > 0; o >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, o, lpr);
    }
    if (row_ok && sub == 0) {
        out[row] = to_act(acc);
    }
}

extern "C" __global__ void gemv_ptq1_0_dp4a_m1_swiglu(
    const uint8_t *__restrict__ wg,
    const uint8_t *__restrict__ wu,
    const int *__restrict__ q8_i,
    act_t *__restrict__ out,
    unsigned N,
    unsigned K,
    unsigned row_bytes,
    unsigned lpr
) {
    extern __shared__ int s_q8[];
    const unsigned nblk = K >> 7;
    const unsigned q8_ints = nblk * 40;
    for (unsigned i = threadIdx.x; i < q8_ints; i += GEMV_WARPS * 32) {
        s_q8[i] = __ldg(q8_i + i);
    }
    __syncthreads();

    const unsigned row = GEMV_ROW;
    const bool row_ok = row < N;
    const unsigned sub = threadIdx.x & (lpr - 1);
    float acc_g = 0.f;
    float acc_u = 0.f;
    if (row_ok) {
        const uint8_t *wgr = wg + (size_t)row * row_bytes;
        const uint8_t *wur = wu + (size_t)row * row_bytes;
        for (unsigned b = sub; b < nblk; b += lpr) {
            acc_g += ptq_dp4a_block_m1_smem(wgr + (size_t)b * 28, s_q8, nblk, b);
            acc_u += ptq_dp4a_block_m1_smem(wur + (size_t)b * 28, s_q8, nblk, b);
        }
    }
    for (unsigned o = lpr >> 1; o > 0; o >>= 1) {
        acc_g += __shfl_down_sync(0xffffffffu, acc_g, o, lpr);
        acc_u += __shfl_down_sync(0xffffffffu, acc_u, o, lpr);
    }
    if (row_ok && sub == 0) {
        float silu_g = acc_g / (1.f + __expf(-acc_g));
        out[row] = to_act(silu_g * acc_u);
    }
}

GEMV_SYN(gemv_nvfp4_syn, deq_nvfp4_syn)
GEMV_SYN(gemv_mxfp8_syn, deq_mxfp8_syn)
