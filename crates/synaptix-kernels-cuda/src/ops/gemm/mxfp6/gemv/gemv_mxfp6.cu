#include <cuda_fp16.h>

#ifdef SYN_OUT_BF16
#include <cuda_bf16.h>
typedef __nv_bfloat16 syn_io_t;
__device__ __forceinline__ float syn_in_to_f32(syn_io_t v) { return __bfloat162float(v); }
__device__ __forceinline__ syn_io_t syn_f32_to_out(float v) { return __float2bfloat16(v); }
#else
typedef __half syn_io_t;
__device__ __forceinline__ float syn_in_to_f32(syn_io_t v) { return __half2float(v); }
__device__ __forceinline__ syn_io_t syn_f32_to_out(float v) { return __float2half(v); }
#endif

__device__ __forceinline__ float e3m2_to_f32_fast(unsigned int q) {
    unsigned int em = q & 0x1Fu;
    float mag = (em >= 4u)
        ? __uint_as_float((em << 21) + (124u << 23))
        : (float)em * 0.0625f;
    return (q & 0x20u) ? -mag : mag;
}

__device__ __forceinline__ void unpack8_e3m2_f32(unsigned int lo32, unsigned int hi16, float *dst) {
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        unsigned int lo = (lo32 >> (i * 4)) & 0xFu;
        unsigned int hi = (hi16 >> (i * 2)) & 0x3u;
        dst[i] = e3m2_to_f32_fast(lo | (hi << 4));
    }
}

template <int M>
__device__ __forceinline__ void gemv_mxfp6_a16_impl(
    const unsigned char *__restrict__ w,
    const unsigned char *__restrict__ sw,
    const syn_io_t *__restrict__ x,
    syn_io_t *__restrict__ out,
    int N,
    int K) {
    const int warps = blockDim.x >> 5;
    const int row = blockIdx.x * warps + (threadIdx.x >> 5);
    if (row >= N) return;
    const int lane = threadIdx.x & 31;
    const int kb = K >> 5;
    const size_t row_bytes = (size_t)kb * 24ull;
    const unsigned char *w_row = w + (size_t)row * row_bytes;
    const unsigned char *sw_row = sw + (size_t)row * (size_t)kb;

    float acc[M];
    #pragma unroll
    for (int r = 0; r < M; r++) acc[r] = 0.f;

    for (int b = lane; b < kb; b += 32) {
        const float sw_v = __uint_as_float((unsigned int)sw_row[b] << 23);
        const unsigned char *bp = w_row + (size_t)b * 24ull;
        uint2 lo0 = *reinterpret_cast<const uint2 *>(bp);
        uint2 lo1 = *reinterpret_cast<const uint2 *>(bp + 8);
        uint2 hi8 = *reinterpret_cast<const uint2 *>(bp + 16);

        float wf[32];
        unpack8_e3m2_f32(lo0.x, hi8.x & 0xFFFFu, wf);
        unpack8_e3m2_f32(lo0.y, hi8.x >> 16, wf + 8);
        unpack8_e3m2_f32(lo1.x, hi8.y & 0xFFFFu, wf + 16);
        unpack8_e3m2_f32(lo1.y, hi8.y >> 16, wf + 24);

        #pragma unroll
        for (int r = 0; r < M; r++) {
            const uint4 *xp = reinterpret_cast<const uint4 *>(x + (size_t)r * (size_t)K + (size_t)b * 32ull);
            uint4 xv[4] = {xp[0], xp[1], xp[2], xp[3]};
            const syn_io_t *xh = reinterpret_cast<const syn_io_t *>(xv);
            float dot = 0.f;
            #pragma unroll
            for (int i = 0; i < 32; i++) {
                dot += wf[i] * syn_in_to_f32(xh[i]);
            }
            acc[r] += sw_v * dot;
        }
    }

    #pragma unroll
    for (int r = 0; r < M; r++) {
        float a = acc[r];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            a += __shfl_down_sync(0xffffffffu, a, o);
        }
        if (lane == 0) {
            out[(size_t)r * (size_t)N + row] = syn_f32_to_out(a);
        }
    }
}

#define GEMV_MXFP6_A16(NAME, M)                                                            \
extern "C" __global__ void NAME(                                                           \
    const unsigned char *__restrict__ w,                                                   \
    const unsigned char *__restrict__ sw,                                                  \
    const syn_io_t *__restrict__ x,                                                        \
    syn_io_t *__restrict__ out,                                                            \
    int N, int K) {                                                                        \
    gemv_mxfp6_a16_impl<M>(w, sw, x, out, N, K);                                           \
}

GEMV_MXFP6_A16(gemv_mxfp6_a16_m1, 1)
GEMV_MXFP6_A16(gemv_mxfp6_a16_m2, 2)
GEMV_MXFP6_A16(gemv_mxfp6_a16_m3, 3)
GEMV_MXFP6_A16(gemv_mxfp6_a16_m4, 4)
