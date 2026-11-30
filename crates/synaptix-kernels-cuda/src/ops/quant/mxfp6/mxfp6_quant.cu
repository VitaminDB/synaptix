#include <cuda_fp16.h>
#include <cuda_bf16.h>

__device__ __forceinline__ unsigned char f32_to_e3m2(float v) {
    unsigned int bits = __float_as_uint(v);
    unsigned int sign = (bits >> 26) & 0x20u;
    float a = fabsf(v);
    if (a >= 28.0f) return (unsigned char)(sign | 0x1Fu);
    if (a < 0.25f) {
        int q = __float2int_rn(a * 16.0f);
        if (q >= 4) return (unsigned char)(sign | 0x04u);
        return (unsigned char)(sign | (unsigned int)q);
    }
    unsigned int ab = __float_as_uint(a);
    int exp_u = (int)((ab >> 23) & 0xFFu) - 127 + 3;
    unsigned int mant = ab & 0x7FFFFFu;
    unsigned int m2 = mant >> 21;
    unsigned int rem = mant & 0x1FFFFFu;
    if (rem > 0x100000u || (rem == 0x100000u && (m2 & 1u))) {
        m2 += 1u;
        if (m2 == 4u) {
            m2 = 0u;
            exp_u += 1;
        }
    }
    if (exp_u > 7) return (unsigned char)(sign | 0x1Fu);
    return (unsigned char)(sign | ((unsigned int)exp_u << 2) | m2);
}

__device__ __forceinline__ float e3m2_to_f32(unsigned char q) {
    float sign = (q & 0x20u) ? -1.0f : 1.0f;
    unsigned int e = (q >> 2) & 0x7u;
    unsigned int m = q & 0x3u;
    float mag;
    if (e == 0u) {
        mag = (float)m * 0.0625f;
    } else {
        mag = ldexpf(1.0f + (float)m * 0.25f, (int)e - 3);
    }
    return sign * mag;
}

__device__ __forceinline__ float ue8m0_to_f32(unsigned char s) {
    unsigned int bits = ((unsigned int)s) << 23;
    return __uint_as_float(bits);
}

__device__ __forceinline__ unsigned char compute_mxfp6_scale(float max_abs) {
    if (max_abs <= 0.0f) return 127u;
    float ratio = max_abs * (1.0f / 28.0f);
    unsigned int bits = __float_as_uint(ratio);
    int exp_unbiased = (int)((bits >> 23) & 0xFFu) - 127;
    if ((bits & 0x7FFFFFu) != 0u) exp_unbiased += 1;
    int biased = exp_unbiased + 127;
    if (biased < 1) biased = 1;
    if (biased > 254) biased = 254;
    return (unsigned char)biased;
}

template <typename T>
__device__ __forceinline__ float to_f32(T v);
template <> __device__ __forceinline__ float to_f32<__half>(__half v) { return __half2float(v); }
template <> __device__ __forceinline__ float to_f32<__nv_bfloat16>(__nv_bfloat16 v) { return __bfloat162float(v); }

template <typename T>
__device__ __forceinline__ T from_f32(float v);
template <> __device__ __forceinline__ __half from_f32<__half>(float v) { return __float2half(v); }
template <> __device__ __forceinline__ __nv_bfloat16 from_f32<__nv_bfloat16>(float v) { return __float2bfloat16(v); }

template <typename T>
__device__ __forceinline__ void quantize_mxfp6_impl(
    const T* __restrict__ src,
    unsigned char* __restrict__ packed,
    unsigned char* __restrict__ scales,
    unsigned int n_blocks) {
    unsigned int blk = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    unsigned int lane = threadIdx.x & 31u;
    if (blk >= n_blocks) return;

    float v = to_f32(src[(size_t)blk * 32ull + lane]);
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }

    unsigned char s = compute_mxfp6_scale(amax);
    float inv_s = 1.0f / ue8m0_to_f32(s);
    unsigned char q = f32_to_e3m2(v * inv_s);

    unsigned int lo = (unsigned int)(q & 0xFu);
    unsigned int hi = (unsigned int)((q >> 4) & 0x3u);

    unsigned int lo_peer = __shfl_xor_sync(0xFFFFFFFFu, lo, 1);
    unsigned int hi_1 = __shfl_down_sync(0xFFFFFFFFu, hi, 1);
    unsigned int hi_2 = __shfl_down_sync(0xFFFFFFFFu, hi, 2);
    unsigned int hi_3 = __shfl_down_sync(0xFFFFFFFFu, hi, 3);

    unsigned char* dst = packed + (size_t)blk * 24ull;
    if ((lane & 1u) == 0u) {
        dst[lane >> 1] = (unsigned char)(lo | (lo_peer << 4));
    }
    if ((lane & 3u) == 0u) {
        dst[16u + (lane >> 2)] = (unsigned char)(hi | (hi_1 << 2) | (hi_2 << 4) | (hi_3 << 6));
    }
    if (lane == 0u) {
        scales[blk] = s;
    }
}

template <typename T>
__device__ __forceinline__ void dequant_mxfp6_impl(
    const unsigned char* __restrict__ packed,
    const unsigned char* __restrict__ scales,
    T* __restrict__ dst,
    unsigned int n_blocks) {
    unsigned int blk = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    unsigned int lane = threadIdx.x & 31u;
    if (blk >= n_blocks) return;

    const unsigned char* src = packed + (size_t)blk * 24ull;
    unsigned char lo_b = src[lane >> 1];
    unsigned int lo = (lane & 1u) ? (lo_b >> 4) : (lo_b & 0xFu);
    unsigned char hi_b = src[16u + (lane >> 2)];
    unsigned int hi = (hi_b >> ((lane & 3u) * 2u)) & 0x3u;
    unsigned char q = (unsigned char)(lo | (hi << 4));

    float scale = ue8m0_to_f32(scales[blk]);
    float val = e3m2_to_f32(q) * scale;
    dst[(size_t)blk * 32ull + lane] = from_f32<T>(val);
}

extern "C" {

__global__ void quantize_f16_to_mxfp6(
    const __half* __restrict__ src,
    unsigned char* __restrict__ packed,
    unsigned char* __restrict__ scales,
    unsigned int n_blocks) {
    quantize_mxfp6_impl<__half>(src, packed, scales, n_blocks);
}

__global__ void quantize_bf16_to_mxfp6(
    const __nv_bfloat16* __restrict__ src,
    unsigned char* __restrict__ packed,
    unsigned char* __restrict__ scales,
    unsigned int n_blocks) {
    quantize_mxfp6_impl<__nv_bfloat16>(src, packed, scales, n_blocks);
}

__global__ void mxfp6_dequant_f16(
    const unsigned char* __restrict__ packed,
    const unsigned char* __restrict__ scales,
    __half* __restrict__ dst,
    unsigned int n_blocks) {
    dequant_mxfp6_impl<__half>(packed, scales, dst, n_blocks);
}

__global__ void mxfp6_dequant_bf16(
    const unsigned char* __restrict__ packed,
    const unsigned char* __restrict__ scales,
    __nv_bfloat16* __restrict__ dst,
    unsigned int n_blocks) {
    dequant_mxfp6_impl<__nv_bfloat16>(packed, scales, dst, n_blocks);
}

}
