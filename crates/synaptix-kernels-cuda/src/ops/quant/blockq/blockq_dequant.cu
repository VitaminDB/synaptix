#include <cuda_fp8.h>
#ifdef SYN_OUT_BF16
#include <cuda_bf16.h>
typedef __nv_bfloat16 out_t;
__device__ __forceinline__ out_t to_out(float v) { return __float2bfloat16_rn(v); }
#else
typedef __half out_t;
__device__ __forceinline__ out_t to_out(float v) { return __float2half_rn(v); }
#endif

__device__ __forceinline__ void store32(out_t *o, const float *y) {
    if ((reinterpret_cast<unsigned long long>(o) & 15ull) == 0) {
        uint4 *o4 = reinterpret_cast<uint4 *>(o);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            out_t h[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) h[i] = to_out(y[q * 8 + i]);
            o4[q] = *reinterpret_cast<const uint4 *>(h);
        }
    } else {
#pragma unroll
        for (int i = 0; i < 32; ++i) o[i] = to_out(y[i]);
    }
}

#define DEQ_ENTRY(NAME, FN, BB, SUBS_PER_BLK)                                                    \
    extern "C" __global__ void NAME(const uint8_t *__restrict__ src, out_t *__restrict__ out,   \
                                    unsigned rows, unsigned k, unsigned row_bytes) {           \
        unsigned tid = blockIdx.x * blockDim.x + threadIdx.x;                                  \
        unsigned subs_per_row = k / 32;                                                        \
        if (tid >= rows * subs_per_row) return;                                                \
        unsigned row = tid / subs_per_row;                                                     \
        unsigned s = tid % subs_per_row;                                                       \
        const uint8_t *blk = src + (size_t)row * row_bytes + (size_t)(s / SUBS_PER_BLK) * (BB);\
        float y[32];                                                                           \
        FN(blk, (int)(s % SUBS_PER_BLK), y);                                                   \
        out_t *o = out + (size_t)row * k + (size_t)s * 32;                                     \
        store32(o, y);                                                                         \
    }

#define DEQG_ENTRY(NAME, FN, BB, SUBS_PER_BLK)                                                  \
    extern "C" __global__ void NAME(const uint8_t *__restrict__ src,                          \
                                    const unsigned *__restrict__ ids, out_t *__restrict__ out, \
                                    unsigned n_ids, unsigned vocab, unsigned k,               \
                                    unsigned row_bytes) {                                      \
        unsigned tid = blockIdx.x * blockDim.x + threadIdx.x;                                  \
        unsigned subs_per_row = k / 32;                                                        \
        if (tid >= n_ids * subs_per_row) return;                                               \
        unsigned r = tid / subs_per_row;                                                       \
        unsigned s = tid % subs_per_row;                                                       \
        unsigned row = ids[r];                                                                 \
        out_t *o = out + (size_t)r * k + (size_t)s * 32;                                       \
        if (row >= vocab) {                                                                    \
            _Pragma("unroll") for (int i = 0; i < 32; ++i) o[i] = to_out(0.f);                 \
            return;                                                                            \
        }                                                                                      \
        const uint8_t *blk = src + (size_t)row * row_bytes + (size_t)(s / SUBS_PER_BLK) * (BB);\
        float y[32];                                                                           \
        FN(blk, (int)(s % SUBS_PER_BLK), y);                                                   \
        store32(o, y);                                                                         \
    }

DEQ_ENTRY(deq_sq1, deq_sq<1>, 52, 8)
DEQ_ENTRY(deq_sq2, deq_sq<2>, 84, 8)
DEQ_ENTRY(deq_sq3, deq_sq<3>, 116, 8)
DEQ_ENTRY(deq_sq4, deq_sq<4>, 148, 8)
DEQ_ENTRY(deq_sq5, deq_sq<5>, 180, 8)
DEQ_ENTRY(deq_sq6, deq_sq<6>, 212, 8)
DEQ_ENTRY(deq_sq7, deq_sq<7>, 244, 8)
DEQ_ENTRY(deq_sq8, deq_sq<8>, 276, 8)

DEQ_ENTRY(deq_q4_0, deq_q4_0, 18, 1)
DEQ_ENTRY(deq_q4_1, deq_q4_1, 20, 1)
DEQ_ENTRY(deq_q5_0, deq_q5_0, 22, 1)
DEQ_ENTRY(deq_q5_1, deq_q5_1, 24, 1)
DEQ_ENTRY(deq_q8_0, deq_q8_0, 34, 1)
DEQ_ENTRY(deq_q8_1, deq_q8_1, 36, 1)
DEQ_ENTRY(deq_q8_k, deq_q8_k, 292, 8)
DEQ_ENTRY(deq_q1_0, deq_q1_0, 18, 4)
DEQ_ENTRY(deq_q2_0, deq_q2_0, 18, 2)
DEQ_ENTRY(deq_mxfp4, deq_mxfp4, 17, 1)
DEQ_ENTRY(deq_nvfp4, deq_nvfp4, 36, 2)
DEQ_ENTRY(deq_iq4_nl, deq_iq4_nl, 18, 1)
DEQ_ENTRY(deq_q2_k, deq_q2_k, 84, 8)
DEQ_ENTRY(deq_q3_k, deq_q3_k, 110, 8)
DEQ_ENTRY(deq_q4_k, deq_q4_k, 144, 8)
DEQ_ENTRY(deq_q5_k, deq_q5_k, 176, 8)
DEQ_ENTRY(deq_q6_k, deq_q6_k, 210, 8)
DEQ_ENTRY(deq_iq4_xs, deq_iq4_xs, 136, 8)
DEQ_ENTRY(deq_iq2_xxs, deq_iq2_xxs, 66, 8)
DEQ_ENTRY(deq_iq2_xs, deq_iq2_xs, 74, 8)
DEQ_ENTRY(deq_iq2_s, deq_iq2_s, 82, 8)
DEQ_ENTRY(deq_iq3_xxs, deq_iq3_xxs, 98, 8)
DEQ_ENTRY(deq_iq3_s, deq_iq3_s, 110, 8)
DEQ_ENTRY(deq_iq3_s128, deq_iq3_s128, 56, 4)
DEQ_ENTRY(deq_iq1_s, deq_iq1_s, 50, 8)
DEQ_ENTRY(deq_iq1_m, deq_iq1_m, 56, 8)
DEQ_ENTRY(deq_tq1_0, deq_tq1_0, 54, 8)
DEQ_ENTRY(deq_tq2_0, deq_tq2_0, 66, 8)
DEQ_ENTRY(deq_ptq1_0, deq_ptq1_0, 28, 4)

DEQG_ENTRY(deqg_sq1, deq_sq<1>, 52, 8)
DEQG_ENTRY(deqg_sq2, deq_sq<2>, 84, 8)
DEQG_ENTRY(deqg_sq3, deq_sq<3>, 116, 8)
DEQG_ENTRY(deqg_sq4, deq_sq<4>, 148, 8)
DEQG_ENTRY(deqg_sq5, deq_sq<5>, 180, 8)
DEQG_ENTRY(deqg_sq6, deq_sq<6>, 212, 8)
DEQG_ENTRY(deqg_sq7, deq_sq<7>, 244, 8)
DEQG_ENTRY(deqg_sq8, deq_sq<8>, 276, 8)
DEQG_ENTRY(deqg_q4_0, deq_q4_0, 18, 1)
DEQG_ENTRY(deqg_q4_1, deq_q4_1, 20, 1)
DEQG_ENTRY(deqg_q5_0, deq_q5_0, 22, 1)
DEQG_ENTRY(deqg_q5_1, deq_q5_1, 24, 1)
DEQG_ENTRY(deqg_q8_0, deq_q8_0, 34, 1)
DEQG_ENTRY(deqg_q8_1, deq_q8_1, 36, 1)
DEQG_ENTRY(deqg_q8_k, deq_q8_k, 292, 8)
DEQG_ENTRY(deqg_q1_0, deq_q1_0, 18, 4)
DEQG_ENTRY(deqg_q2_0, deq_q2_0, 18, 2)
DEQG_ENTRY(deqg_mxfp4, deq_mxfp4, 17, 1)
DEQG_ENTRY(deqg_nvfp4, deq_nvfp4, 36, 2)
DEQG_ENTRY(deqg_iq4_nl, deq_iq4_nl, 18, 1)
DEQG_ENTRY(deqg_q2_k, deq_q2_k, 84, 8)
DEQG_ENTRY(deqg_q3_k, deq_q3_k, 110, 8)
DEQG_ENTRY(deqg_q4_k, deq_q4_k, 144, 8)
DEQG_ENTRY(deqg_q5_k, deq_q5_k, 176, 8)
DEQG_ENTRY(deqg_q6_k, deq_q6_k, 210, 8)
DEQG_ENTRY(deqg_iq4_xs, deq_iq4_xs, 136, 8)
DEQG_ENTRY(deqg_iq2_xxs, deq_iq2_xxs, 66, 8)
DEQG_ENTRY(deqg_iq2_xs, deq_iq2_xs, 74, 8)
DEQG_ENTRY(deqg_iq2_s, deq_iq2_s, 82, 8)
DEQG_ENTRY(deqg_iq3_xxs, deq_iq3_xxs, 98, 8)
DEQG_ENTRY(deqg_iq3_s, deq_iq3_s, 110, 8)
DEQG_ENTRY(deqg_iq3_s128, deq_iq3_s128, 56, 4)
DEQG_ENTRY(deqg_iq1_s, deq_iq1_s, 50, 8)
DEQG_ENTRY(deqg_iq1_m, deq_iq1_m, 56, 8)
DEQG_ENTRY(deqg_tq1_0, deq_tq1_0, 54, 8)
DEQG_ENTRY(deqg_tq2_0, deq_tq2_0, 66, 8)
DEQG_ENTRY(deqg_ptq1_0, deq_ptq1_0, 28, 4)

#define DEQ_ENTRY_SYN(NAME, FN)                                                                 \
    extern "C" __global__ void NAME(const uint8_t *__restrict__ w, const uint8_t *__restrict__ sw, \
                                    out_t *__restrict__ out, unsigned rows, unsigned k,         \
                                    unsigned row_off) {                                        \
        unsigned tid = blockIdx.x * blockDim.x + threadIdx.x;                                  \
        unsigned subs_per_row = k / 32;                                                        \
        if (tid >= rows * subs_per_row) return;                                                \
        unsigned row = tid / subs_per_row;                                                     \
        unsigned s = tid % subs_per_row;                                                       \
        float y[32];                                                                           \
        FN(w, sw, row + row_off, k, s, y);                                                     \
        out_t *o = out + (size_t)row * k + (size_t)s * 32;                                     \
        store32(o, y);                                                                         \
    }
DEQ_ENTRY_SYN(deq_nvfp4_syn, deq_nvfp4_syn)
DEQ_ENTRY_SYN(deq_mxfp8_syn, deq_mxfp8_syn)

extern "C" __global__ void deq_ptq1_0_mxfp8(
    const uint8_t *__restrict__ src,
    uint8_t *__restrict__ out_fp8,
    uint8_t *__restrict__ out_scales,
    unsigned rows,
    unsigned k,
    unsigned row_bytes
) {
    const unsigned nblk = k >> 7;
    const unsigned tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= rows * nblk) return;
    const unsigned row = tid / nblk;
    const unsigned b = tid % nblk;
    const uint32_t *u = reinterpret_cast<const uint32_t *>(src + (size_t)row * row_bytes + (size_t)b * 28);
    const uint32_t qs0 = __ldg(u + 0);
    const uint32_t qs1 = __ldg(u + 1);
    const uint32_t qs2 = __ldg(u + 2);
    const uint32_t qs3 = __ldg(u + 3);
    const uint32_t qs4 = __ldg(u + 4);
    const uint32_t qs5 = __ldg(u + 5);
    const uint32_t tail = __ldg(u + 6);
    const float d = __half2float(__ushort_as_half((uint16_t)(tail >> 16)));
    const float ad = fabsf(d);
    uint8_t e8m0 = 0u;
    uint32_t lut32 = 0u;
    if (ad >= 1.17549435e-38f) {
        unsigned bits = __float_as_uint(ad);
        e8m0 = (uint8_t)((bits >> 23) & 0xFFu);
        float m = __uint_as_float((bits & 0x007FFFFFu) | 0x3F800000u);
        uint8_t mag = (uint8_t)__nv_cvt_float_to_fp8(m, __NV_SATFINITE, __NV_E4M3);
        uint8_t p = (d >= 0.0f) ? mag : (uint8_t)(mag | 0x80u);
        uint8_t n = (d >= 0.0f) ? (uint8_t)(mag | 0x80u) : mag;
        lut32 = (uint32_t)n | ((uint32_t)p << 16);
    }
    *reinterpret_cast<uint32_t *>(out_scales + (size_t)row * (k >> 5) + (size_t)b * 4) =
        (uint32_t)e8m0 * 0x01010101u;
    uint32_t *dst = reinterpret_cast<uint32_t *>(out_fp8 + (size_t)row * k + (size_t)b * 128);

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
            uint32_t q = __byte_perm(w_lo, w_hi, 0x7531u);
            unsigned sel = (q & 3u) | ((q >> 4) & 0x30u) | ((q >> 8) & 0x300u) | ((q >> 12) & 0x3000u);
            dst[t * 4 + g] = __byte_perm(lut32, 0u, sel);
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
            uint32_t q = __byte_perm(w_lo, w_hi, 0x7531u);
            unsigned sel = (q & 3u) | ((q >> 4) & 0x30u) | ((q >> 8) & 0x300u) | ((q >> 12) & 0x3000u);
            dst[20 + t * 2 + g] = __byte_perm(lut32, 0u, sel);
        }
    }

    uint32_t vh = (tail & 0xFFu) | ((tail & 0xFF00u) << 8);
#pragma unroll
    for (int t = 0; t < 2; ++t) {
        uint32_t w0 = vh * 3u;
        vh = w0 & 0x00FF00FFu;
        uint32_t w1 = vh * 3u;
        vh = w1 & 0x00FF00FFu;
        uint32_t q = __byte_perm(w0, w1, 0x7531u);
        unsigned sel = (q & 3u) | ((q >> 4) & 0x30u) | ((q >> 8) & 0x300u) | ((q >> 12) & 0x3000u);
        dst[30 + t] = __byte_perm(lut32, 0u, sel);
    }
}
