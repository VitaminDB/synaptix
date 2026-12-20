#include <cuda_fp16.h>

#ifdef SYN_IN_BF16
#include <cuda_bf16.h>
typedef __nv_bfloat16 syn_in_t;
typedef __nv_bfloat162 syn_in2_t;
#define SYN_IN_TO_F(v) __bfloat162float(v)
#define SYN_IN2_TO_F2(v) __bfloat1622float2(v)
#define SYN_F_TO_IN(v) __float2bfloat16(v)
#else
typedef __half syn_in_t;
typedef __half2 syn_in2_t;
#define SYN_IN_TO_F(v) __half2float(v)
#define SYN_IN2_TO_F2(v) __half22float2(v)
#define SYN_F_TO_IN(v) __float2half(v)
#endif

extern "C" {

__device__ __forceinline__ float decode_e4m3(unsigned char byte) {
    bool sign = (byte & 0x80) != 0;
    int exp_bits = (byte >> 3) & 0x0F;
    int mantissa = byte & 0x07;
    if (exp_bits == 15 && mantissa == 7) {
        return __int_as_float(0x7FC00000);
    }
    float val;
    if (exp_bits == 0) {
        val = mantissa * 0.001953125f;
    } else {
        int exp_raw = exp_bits - 7;
        float frac = 1.0f + mantissa * 0.125f;
        val = frac * exp2f((float)exp_raw);
    }
    return sign ? -val : val;
}

__device__ __forceinline__ unsigned char encode_e4m3(float x) {
    if (isnan(x)) return 0x7F;
    float v = fminf(fmaxf(x, -448.0f), 448.0f);
    unsigned int sign = signbit(v) ? 1 : 0;
    float abs_v = fabsf(v);
    if (abs_v == 0.0f) return (unsigned char)(sign << 7);
    int exp_raw = (int)floorf(log2f(abs_v));
    int exp_biased = exp_raw + 7;
    unsigned int mantissa;
    if (exp_biased < 1) {
        int m = (int)nearbyintf(abs_v * 512.0f);
        m = max(0, min(7, m));
        return (unsigned char)((sign << 7) | (unsigned int)m);
    }
    if (exp_biased > 15) {
        return (unsigned char)((sign << 7) | 0x7E);
    }
    float pow2 = exp2f((float)exp_raw);
    int m = (int)nearbyintf(((abs_v / pow2) - 1.0f) * 8.0f);
    if (m == 8) {
        m = 0;
        exp_biased += 1;
        if (exp_biased > 15) return (unsigned char)((sign << 7) | 0x7E);
    }
    if (exp_biased == 15 && m == 7) m = 6;
    mantissa = (unsigned int)(m & 0x07);
    return (unsigned char)((sign << 7) | ((unsigned int)exp_biased << 3) | mantissa);
}

__device__ __forceinline__ float decode_e2m1(unsigned char nib) {
    unsigned int idx = nib & 0x07u;
    bool sign = (nib & 0x08u) != 0u;
    float mag;
    switch (idx) {
        case 0: mag = 0.0f; break;
        case 1: mag = 0.5f; break;
        case 2: mag = 1.0f; break;
        case 3: mag = 1.5f; break;
        case 4: mag = 2.0f; break;
        case 5: mag = 3.0f; break;
        case 6: mag = 4.0f; break;
        default: mag = 6.0f; break;
    }
    return sign ? -mag : mag;
}

__device__ __forceinline__ unsigned char encode_e2m1_rtne(float x) {
    unsigned int sign = signbit(x) ? 0x08 : 0x00;
    float abs_x = fabsf(x);
    unsigned int idx;
    if (abs_x >= 5.0f) idx = 7;
    else if (abs_x >= 3.5f) idx = 6;
    else if (abs_x >= 2.5f) idx = 5;
    else if (abs_x >= 1.75f) idx = 4;
    else if (abs_x >= 1.25f) idx = 3;
    else if (abs_x >= 0.75f) idx = 2;
    else if (abs_x >= 0.25f) idx = 1;
    else idx = 0;
    return (unsigned char)(sign | idx);
}

__device__ __forceinline__ unsigned int tile_scale_offset(
    unsigned int outer,
    unsigned int block_col,
    unsigned int sf_inner_dim
) {
    unsigned int tile_row = outer >> 7;
    unsigned int tile_col = block_col >> 2;
    unsigned int local_outer = outer & 127u;
    unsigned int local_inner = block_col & 3u;
    unsigned int tile_base = (tile_col * 4u + tile_row * sf_inner_dim) * 128u;
    unsigned int off_in_tile = (local_outer & 31u) * 16u
                             + (local_outer >> 5) * 4u
                             + local_inner;
    return tile_base + off_in_tile;
}

__global__ void quantize_f16_to_nvfp4(
    const syn_in_t* __restrict__ x,
    unsigned char* __restrict__ packed,
    unsigned char* __restrict__ scales_e4m3,
    unsigned int outer_dim,
    unsigned int inner_dim,
    unsigned int sf_inner_dim,
    unsigned int outer_offset
) {
    extern __shared__ unsigned char shm[];
    float* amax_sm = (float*)shm;
    unsigned char* nib_sm = shm + 16 * 4;

    unsigned int block_col = blockIdx.x;
    unsigned int outer = blockIdx.y + outer_offset;
    unsigned int tid = threadIdx.x;

    unsigned int inner = block_col * 16u + tid;
    unsigned int data_idx = outer * inner_dim + inner;

    float val = 0.0f;
    if (outer < outer_dim && inner < inner_dim) {
        val = SYN_IN_TO_F(x[data_idx]);
    }
    amax_sm[tid] = fabsf(val);
    __syncthreads();
    for (unsigned int s = 8u; s > 0u; s >>= 1) {
        if (tid < s) {
            float a = amax_sm[tid];
            float b = amax_sm[tid + s];
            amax_sm[tid] = a > b ? a : b;
        }
        __syncthreads();
    }
    float amax = amax_sm[0];

    float scale_raw = (amax > 0.0f) ? (amax / 6.0f) : 1e-9f;
    unsigned char scale_byte = encode_e4m3(scale_raw);
    float scale_q = decode_e4m3(scale_byte);
    if (scale_q == 0.0f) scale_q = 1e-9f;

    if (tid == 0) {
        unsigned int off = tile_scale_offset(outer, block_col, sf_inner_dim);
        scales_e4m3[off] = scale_byte;
    }

#ifdef SYN_E2M1_THRESHOLD
    unsigned char nibble;
    {
        float av = fabsf(val);
        unsigned int idx = (unsigned int)(av >= 0.25f * scale_q) + (av >= 0.75f * scale_q)
                         + (av >= 1.25f * scale_q) + (av >= 1.75f * scale_q)
                         + (av >= 2.5f * scale_q) + (av >= 3.5f * scale_q)
                         + (av >= 5.0f * scale_q);
        nibble = (unsigned char)((signbit(val) ? 8u : 0u) | idx);
    }
#else
    unsigned char nibble = encode_e2m1_rtne(val / scale_q);
#endif
    nib_sm[tid] = nibble;
    __syncthreads();

    if ((tid & 1u) == 0u) {
        unsigned int low_inner = block_col * 16u + tid;
        unsigned int high_inner = low_inner + 1u;
        unsigned char low = (outer < outer_dim && low_inner < inner_dim) ? nib_sm[tid] : 0;
        unsigned char high = (outer < outer_dim && high_inner < inner_dim) ? nib_sm[tid + 1] : 0;
        unsigned int byte_idx = (outer * inner_dim + low_inner) >> 1;
        packed[byte_idx] = (low & 0x0F) | ((high & 0x0F) << 4);
    }
}

__device__ __forceinline__ void quantize_nvfp4_fast_impl(
    const syn_in_t* __restrict__ x,
    unsigned char* __restrict__ packed,
    unsigned char* __restrict__ scales_e4m3,
    unsigned int outer_dim,
    unsigned int inner_dim,
    unsigned int sf_inner_dim,
    unsigned int outer_cov,
    const syn_in_t* __restrict__ pre_inv
) {
    unsigned int groups_per_row = inner_dim >> 4;
    unsigned long long g = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = (unsigned long long)outer_cov * groups_per_row;
    if (g >= total) return;
    unsigned int outer = (unsigned int)(g / groups_per_row);
    unsigned int block_col = (unsigned int)(g % groups_per_row);
    if (outer >= outer_dim) {
        scales_e4m3[tile_scale_offset(outer, block_col, sf_inner_dim)] = 0;
        return;
    }

    const uint4* src = reinterpret_cast<const uint4*>(
        x + (size_t)outer * inner_dim + (size_t)block_col * 16u);
    uint4 p0 = src[0];
    uint4 p1 = src[1];
    syn_in2_t h[8];
    *reinterpret_cast<uint4*>(&h[0]) = p0;
    *reinterpret_cast<uint4*>(&h[4]) = p1;

    float v[16];
    float amax = 0.0f;
    float pre = pre_inv ? SYN_IN_TO_F(*pre_inv) : 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float2 f = SYN_IN2_TO_F2(h[i]);
        if (pre_inv) {

            f.x = SYN_IN_TO_F(SYN_F_TO_IN(f.x * pre));
            f.y = SYN_IN_TO_F(SYN_F_TO_IN(f.y * pre));
        }
        v[2 * i] = f.x;
        v[2 * i + 1] = f.y;
        amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
    }

    float scale_raw = (amax > 0.0f) ? (amax / 6.0f) : 1e-9f;
    unsigned char scale_byte = encode_e4m3(scale_raw);
    float scale_q = decode_e4m3(scale_byte);
    if (scale_q == 0.0f) scale_q = 1e-9f;
    scales_e4m3[tile_scale_offset(outer, block_col, sf_inner_dim)] = scale_byte;

    unsigned long long out8;
    unsigned char* ob = reinterpret_cast<unsigned char*>(&out8);
#ifdef SYN_E2M1_THRESHOLD

    float t1 = 0.25f * scale_q, t2 = 0.75f * scale_q, t3 = 1.25f * scale_q;
    float t4 = 1.75f * scale_q, t5 = 2.5f * scale_q, t6 = 3.5f * scale_q;
    float t7 = 5.0f * scale_q;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float a0 = fabsf(v[2 * i]), a1 = fabsf(v[2 * i + 1]);
        unsigned int lo = (unsigned int)(a0 >= t1) + (a0 >= t2) + (a0 >= t3)
                        + (a0 >= t4) + (a0 >= t5) + (a0 >= t6) + (a0 >= t7);
        unsigned int hi = (unsigned int)(a1 >= t1) + (a1 >= t2) + (a1 >= t3)
                        + (a1 >= t4) + (a1 >= t5) + (a1 >= t6) + (a1 >= t7);
        lo |= signbit(v[2 * i]) ? 8u : 0u;
        hi |= signbit(v[2 * i + 1]) ? 8u : 0u;
        ob[i] = (unsigned char)((lo & 0x0F) | ((hi & 0x0F) << 4));
    }
#else
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        unsigned char lo = encode_e2m1_rtne(v[2 * i] / scale_q);
        unsigned char hi = encode_e2m1_rtne(v[2 * i + 1] / scale_q);
        ob[i] = (unsigned char)((lo & 0x0F) | ((hi & 0x0F) << 4));
    }
#endif
    *reinterpret_cast<unsigned long long*>(
        packed + ((size_t)outer * inner_dim + (size_t)block_col * 16u) / 2) = out8;
}

__global__ void quantize_f16_to_nvfp4_fast(
    const syn_in_t* __restrict__ x, unsigned char* __restrict__ packed, unsigned char* __restrict__ scales_e4m3,
    unsigned int outer_dim, unsigned int inner_dim, unsigned int sf_inner_dim, unsigned int outer_cov) {
    quantize_nvfp4_fast_impl(x, packed, scales_e4m3, outer_dim, inner_dim, sf_inner_dim, outer_cov, nullptr);
}

__global__ void quantize_nvfp4_rowscale(
    const syn_in_t* __restrict__ x,
    unsigned char* __restrict__ packed,
    unsigned char* __restrict__ scales_e4m3,
    float* __restrict__ scale_out,
    unsigned int outer_dim,
    unsigned int inner_dim,
    unsigned int sf_inner_dim,
    float target
) {
    __shared__ float smax[32];
    unsigned int row = blockIdx.x;
    unsigned int tid = threadIdx.x;
    unsigned int groups_per_row = inner_dim >> 4;

    if (row >= outer_dim) {
        for (unsigned int b = tid; b < groups_per_row; b += blockDim.x) {
            scales_e4m3[tile_scale_offset(row, b, sf_inner_dim)] = 0;
        }
        return;
    }

    const syn_in_t* row_ptr = x + (size_t)row * inner_dim;
    const uint4* row_u4 = reinterpret_cast<const uint4*>(row_ptr);
    unsigned int n8 = inner_dim >> 3;
    float local_max = 0.0f;
    for (unsigned int i = tid; i < n8; i += blockDim.x) {
        uint4 p = row_u4[i];
        syn_in2_t h[4];
        *reinterpret_cast<uint4*>(&h[0]) = p;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = SYN_IN2_TO_F2(h[j]);
            local_max = fmaxf(local_max, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
    }
    for (int o = 16; o > 0; o >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, o));
    }
    unsigned int warp = tid >> 5;
    unsigned int nwarps = blockDim.x >> 5;
    if ((tid & 31u) == 0u) smax[warp] = local_max;
    __syncthreads();
    if (warp == 0u) {
        float m = (tid < nwarps) ? smax[tid] : 0.0f;
        for (int o = 16; o > 0; o >>= 1) {
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        }
        if (tid == 0u) {
            float denom = fmaxf(m, 1e-12f);
            smax[0] = target / denom;
            scale_out[row] = denom / target;
        }
    }
    __syncthreads();

    float inv = smax[0];
    for (unsigned int block_col = tid; block_col < groups_per_row; block_col += blockDim.x) {
        const uint4* src = reinterpret_cast<const uint4*>(row_ptr + (size_t)block_col * 16u);
        uint4 p0 = src[0];
        uint4 p1 = src[1];
        syn_in2_t h[8];
        *reinterpret_cast<uint4*>(&h[0]) = p0;
        *reinterpret_cast<uint4*>(&h[4]) = p1;

        float v[16];
        float amax = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float2 f = SYN_IN2_TO_F2(h[i]);
            float vx = f.x * inv;
            float vy = f.y * inv;
            v[2 * i] = vx;
            v[2 * i + 1] = vy;
            amax = fmaxf(amax, fmaxf(fabsf(vx), fabsf(vy)));
        }

        float scale_raw = (amax > 0.0f) ? (amax / 6.0f) : 1e-9f;
        unsigned char scale_byte = encode_e4m3(scale_raw);
        float scale_q = decode_e4m3(scale_byte);
        if (scale_q == 0.0f) scale_q = 1e-9f;
        scales_e4m3[tile_scale_offset(row, block_col, sf_inner_dim)] = scale_byte;

        unsigned long long out8;
        unsigned char* ob = reinterpret_cast<unsigned char*>(&out8);
#ifdef SYN_E2M1_THRESHOLD
        float t1 = 0.25f * scale_q, t2 = 0.75f * scale_q, t3 = 1.25f * scale_q;
        float t4 = 1.75f * scale_q, t5 = 2.5f * scale_q, t6 = 3.5f * scale_q;
        float t7 = 5.0f * scale_q;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float a0 = fabsf(v[2 * i]), a1 = fabsf(v[2 * i + 1]);
            unsigned int lo = (unsigned int)(a0 >= t1) + (unsigned int)(a0 >= t2) + (unsigned int)(a0 >= t3)
                            + (unsigned int)(a0 >= t4) + (unsigned int)(a0 >= t5) + (unsigned int)(a0 >= t6)
                            + (unsigned int)(a0 >= t7);
            unsigned int hi = (unsigned int)(a1 >= t1) + (unsigned int)(a1 >= t2) + (unsigned int)(a1 >= t3)
                            + (unsigned int)(a1 >= t4) + (unsigned int)(a1 >= t5) + (unsigned int)(a1 >= t6)
                            + (unsigned int)(a1 >= t7);
            lo |= signbit(v[2 * i]) ? 8u : 0u;
            hi |= signbit(v[2 * i + 1]) ? 8u : 0u;
            ob[i] = (unsigned char)((lo & 0x0F) | ((hi & 0x0F) << 4));
        }
#else
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            unsigned char lo = encode_e2m1_rtne(v[2 * i] / scale_q);
            unsigned char hi = encode_e2m1_rtne(v[2 * i + 1] / scale_q);
            ob[i] = (unsigned char)((lo & 0x0F) | ((hi & 0x0F) << 4));
        }
#endif
        *reinterpret_cast<unsigned long long*>(
            packed + ((size_t)row * inner_dim + (size_t)block_col * 16u) / 2) = out8;
    }
}

__device__ __forceinline__ void silu_mul_quantize_nvfp4_rowscale_impl(
    const syn_in_t* __restrict__ g_row,
    const syn_in_t* __restrict__ u_row,
    unsigned char* __restrict__ packed,
    unsigned char* __restrict__ scales_e4m3,
    float* __restrict__ scale_out,
    unsigned int row,
    unsigned int outer_dim,
    unsigned int inner_dim,
    unsigned int sf_inner_dim,
    float target,
    unsigned int act
) {
    __shared__ float smax[32];
    unsigned int tid = threadIdx.x;
    unsigned int groups_per_row = inner_dim >> 4;

    if (row >= outer_dim) {
        for (unsigned int b = tid; b < groups_per_row; b += blockDim.x) {
            scales_e4m3[tile_scale_offset(row, b, sf_inner_dim)] = 0;
        }
        return;
    }

    const uint4* g_u4 = reinterpret_cast<const uint4*>(g_row);
    const uint4* u_u4 = reinterpret_cast<const uint4*>(u_row);
    unsigned int n8 = inner_dim >> 3;
    float local_max = 0.0f;
    for (unsigned int i = tid; i < n8; i += blockDim.x) {
        uint4 gp = g_u4[i], up = u_u4[i];
        syn_in2_t hg[4], hu[4];
        *reinterpret_cast<uint4*>(&hg[0]) = gp;
        *reinterpret_cast<uint4*>(&hu[0]) = up;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fg = SYN_IN2_TO_F2(hg[j]);
            float2 fu = SYN_IN2_TO_F2(hu[j]);
            float a0, a1;
            if (act == 1u) {
                float c0 = fg.x * fg.x * fg.x;
                float c1 = fg.y * fg.y * fg.y;
                a0 = 0.5f * fg.x * (1.0f + tanhf(0.7978845608028654f * (fg.x + 0.044715f * c0))) * fu.x;
                a1 = 0.5f * fg.y * (1.0f + tanhf(0.7978845608028654f * (fg.y + 0.044715f * c1))) * fu.y;
            } else {
                float e0 = __expf(-fabsf(fg.x));
                float e1 = __expf(-fabsf(fg.y));
                float s0 = (fg.x >= 0.0f) ? (1.0f / (1.0f + e0)) : (e0 / (1.0f + e0));
                float s1 = (fg.y >= 0.0f) ? (1.0f / (1.0f + e1)) : (e1 / (1.0f + e1));
                a0 = fg.x * s0 * fu.x;
                a1 = fg.y * s1 * fu.y;
            }
            local_max = fmaxf(local_max, fmaxf(fabsf(a0), fabsf(a1)));
        }
    }
    for (int o = 16; o > 0; o >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, o));
    }
    unsigned int warp = tid >> 5;
    unsigned int nwarps = blockDim.x >> 5;
    if ((tid & 31u) == 0u) smax[warp] = local_max;
    __syncthreads();
    if (warp == 0u) {
        float m = (tid < nwarps) ? smax[tid] : 0.0f;
        for (int o = 16; o > 0; o >>= 1) {
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        }
        if (tid == 0u) {
            float denom = fmaxf(m, 1e-12f);
            smax[0] = target / denom;
            scale_out[row] = denom / target;
        }
    }
    __syncthreads();

    float inv = smax[0];
    for (unsigned int block_col = tid; block_col < groups_per_row; block_col += blockDim.x) {
        const uint4* src_g = reinterpret_cast<const uint4*>(g_row + (size_t)block_col * 16u);
        const uint4* src_u = reinterpret_cast<const uint4*>(u_row + (size_t)block_col * 16u);
        uint4 g0 = src_g[0], g1 = src_g[1];
        uint4 u0 = src_u[0], u1 = src_u[1];
        syn_in2_t hg[8], hu[8];
        *reinterpret_cast<uint4*>(&hg[0]) = g0;
        *reinterpret_cast<uint4*>(&hg[4]) = g1;
        *reinterpret_cast<uint4*>(&hu[0]) = u0;
        *reinterpret_cast<uint4*>(&hu[4]) = u1;

        float v[16];
        float amax = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float2 fg = SYN_IN2_TO_F2(hg[i]);
            float2 fu = SYN_IN2_TO_F2(hu[i]);
            float a0, a1;
            if (act == 1u) {
                float c0 = fg.x * fg.x * fg.x;
                float c1 = fg.y * fg.y * fg.y;
                a0 = 0.5f * fg.x * (1.0f + tanhf(0.7978845608028654f * (fg.x + 0.044715f * c0))) * fu.x * inv;
                a1 = 0.5f * fg.y * (1.0f + tanhf(0.7978845608028654f * (fg.y + 0.044715f * c1))) * fu.y * inv;
            } else {
                float e0 = __expf(-fabsf(fg.x));
                float e1 = __expf(-fabsf(fg.y));
                float s0 = (fg.x >= 0.0f) ? (1.0f / (1.0f + e0)) : (e0 / (1.0f + e0));
                float s1 = (fg.y >= 0.0f) ? (1.0f / (1.0f + e1)) : (e1 / (1.0f + e1));
                a0 = fg.x * s0 * fu.x * inv;
                a1 = fg.y * s1 * fu.y * inv;
            }
            v[2 * i] = a0;
            v[2 * i + 1] = a1;
            amax = fmaxf(amax, fmaxf(fabsf(a0), fabsf(a1)));
        }

        float scale_raw = (amax > 0.0f) ? (amax / 6.0f) : 1e-9f;
        unsigned char scale_byte = encode_e4m3(scale_raw);
        float scale_q = decode_e4m3(scale_byte);
        if (scale_q == 0.0f) scale_q = 1e-9f;
        scales_e4m3[tile_scale_offset(row, block_col, sf_inner_dim)] = scale_byte;

        unsigned long long out8;
        unsigned char* ob = reinterpret_cast<unsigned char*>(&out8);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            unsigned char lo = encode_e2m1_rtne(v[2 * i] / scale_q);
            unsigned char hi = encode_e2m1_rtne(v[2 * i + 1] / scale_q);
            ob[i] = (unsigned char)((lo & 0x0F) | ((hi & 0x0F) << 4));
        }
        *reinterpret_cast<unsigned long long*>(
            packed + ((size_t)row * inner_dim + (size_t)block_col * 16u) / 2) = out8;
    }
}

__global__ void silu_mul_quantize_nvfp4_rowscale(
    const syn_in_t* __restrict__ x,
    unsigned char* __restrict__ packed,
    unsigned char* __restrict__ scales_e4m3,
    float* __restrict__ scale_out,
    unsigned int outer_dim,
    unsigned int inner_dim,
    unsigned int sf_inner_dim,
    float target,
    unsigned int act
) {
    unsigned int row = blockIdx.x;
    size_t row_base = (size_t)row * ((size_t)inner_dim * 2u);
    silu_mul_quantize_nvfp4_rowscale_impl(
        x + row_base, x + row_base + inner_dim,
        packed, scales_e4m3, scale_out,
        row, outer_dim, inner_dim, sf_inner_dim, target, act);
}

__global__ void silu_mul_quantize_nvfp4_rowscale_split(
    const syn_in_t* __restrict__ gate,
    const syn_in_t* __restrict__ up,
    unsigned char* __restrict__ packed,
    unsigned char* __restrict__ scales_e4m3,
    float* __restrict__ scale_out,
    unsigned int outer_dim,
    unsigned int inner_dim,
    unsigned int sf_inner_dim,
    float target,
    unsigned int act
) {
    unsigned int row = blockIdx.x;
    size_t row_base = (size_t)row * (size_t)inner_dim;
    silu_mul_quantize_nvfp4_rowscale_impl(
        gate + row_base, up + row_base,
        packed, scales_e4m3, scale_out,
        row, outer_dim, inner_dim, sf_inner_dim, target, act);
}

__global__ void silu_mul_quantize_nvfp4_fast(
    const syn_in_t* __restrict__ x,
    unsigned char* __restrict__ packed,
    unsigned char* __restrict__ scales_e4m3,
    unsigned int outer_dim,
    unsigned int inner_dim,
    unsigned int sf_inner_dim,
    unsigned int outer_cov,
    float inv_pre,
    unsigned int act
) {
    unsigned int groups_per_row = inner_dim >> 4;
    unsigned long long g = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = (unsigned long long)outer_cov * groups_per_row;
    if (g >= total) return;
    unsigned int outer = (unsigned int)(g / groups_per_row);
    unsigned int block_col = (unsigned int)(g % groups_per_row);
    if (outer >= outer_dim) {
        scales_e4m3[tile_scale_offset(outer, block_col, sf_inner_dim)] = 0;
        return;
    }

    size_t row_base = (size_t)outer * ((size_t)inner_dim * 2u);
    const uint4* src_g = reinterpret_cast<const uint4*>(x + row_base + (size_t)block_col * 16u);
    const uint4* src_u = reinterpret_cast<const uint4*>(x + row_base + inner_dim + (size_t)block_col * 16u);
    uint4 g0 = src_g[0];
    uint4 g1 = src_g[1];
    uint4 u0 = src_u[0];
    uint4 u1 = src_u[1];
    syn_in2_t hg[8];
    syn_in2_t hu[8];
    *reinterpret_cast<uint4*>(&hg[0]) = g0;
    *reinterpret_cast<uint4*>(&hg[4]) = g1;
    *reinterpret_cast<uint4*>(&hu[0]) = u0;
    *reinterpret_cast<uint4*>(&hu[4]) = u1;

    float v[16];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float2 fg = SYN_IN2_TO_F2(hg[i]);
        float2 fu = SYN_IN2_TO_F2(hu[i]);
        float g0 = fminf(fmaxf(fg.x, -65504.0f), 65504.0f);
        float g1 = fminf(fmaxf(fg.y, -65504.0f), 65504.0f);
        float u0 = fminf(fmaxf(fu.x, -65504.0f), 65504.0f);
        float u1 = fminf(fmaxf(fu.y, -65504.0f), 65504.0f);
        float a0, a1;
        if (act == 1u) {
            float c0 = g0 * g0 * g0;
            float c1 = g1 * g1 * g1;
            float t0 = 0.5f * g0 * (1.0f + tanhf(0.7978845608028654f * (g0 + 0.044715f * c0)));
            float t1 = 0.5f * g1 * (1.0f + tanhf(0.7978845608028654f * (g1 + 0.044715f * c1)));
            a0 = t0 * u0 * inv_pre;
            a1 = t1 * u1 * inv_pre;
        } else {
            float e0 = __expf(-fabsf(g0));
            float e1 = __expf(-fabsf(g1));
            float s0 = (g0 >= 0.0f) ? (1.0f / (1.0f + e0)) : (e0 / (1.0f + e0));
            float s1 = (g1 >= 0.0f) ? (1.0f / (1.0f + e1)) : (e1 / (1.0f + e1));
            a0 = g0 * s0 * u0 * inv_pre;
            a1 = g1 * s1 * u1 * inv_pre;
        }
        v[2 * i] = a0;
        v[2 * i + 1] = a1;
        amax = fmaxf(amax, fmaxf(fabsf(a0), fabsf(a1)));
    }

    float scale_raw = (amax > 0.0f) ? (amax / 6.0f) : 1e-9f;
    unsigned char scale_byte = encode_e4m3(scale_raw);
    float scale_q = decode_e4m3(scale_byte);
    if (scale_q == 0.0f) scale_q = 1e-9f;
    scales_e4m3[tile_scale_offset(outer, block_col, sf_inner_dim)] = scale_byte;

    unsigned long long out8;
    unsigned char* ob = reinterpret_cast<unsigned char*>(&out8);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        unsigned char lo = encode_e2m1_rtne(v[2 * i] / scale_q);
        unsigned char hi = encode_e2m1_rtne(v[2 * i + 1] / scale_q);
        ob[i] = (unsigned char)((lo & 0x0F) | ((hi & 0x0F) << 4));
    }
    *reinterpret_cast<unsigned long long*>(
        packed + ((size_t)outer * inner_dim + (size_t)block_col * 16u) / 2) = out8;
}

__global__ void nvfp4_dequant_f16(
    const unsigned char* __restrict__ packed,
    const unsigned char* __restrict__ scales_e4m3,
    __half* __restrict__ out,
    unsigned int outer_dim,
    unsigned int inner_dim,
    unsigned int sf_inner_dim,
    unsigned int outer_offset
) {
    unsigned int block_col = blockIdx.x;
    unsigned int outer = blockIdx.y + outer_offset;
    unsigned int tid = threadIdx.x;

    if (outer >= outer_dim) return;
    unsigned int inner = block_col * 16u + tid;
    if (inner >= inner_dim) return;

    unsigned int scale_off = tile_scale_offset(outer, block_col, sf_inner_dim);
    float scale_q = decode_e4m3(scales_e4m3[scale_off]);

    unsigned int byte_idx = (outer * inner_dim + inner) >> 1;
    unsigned char byte = packed[byte_idx];
    unsigned char nib = (inner & 1u) ? (byte >> 4) : (byte & 0x0F);
    float v = decode_e2m1(nib) * scale_q;

    out[outer * inner_dim + inner] = __float2half(v);
}

}
