#include <cuda_fp16.h>
#include <cuda_bf16.h>

__device__ __forceinline__ float nvkv_to_f(__nv_bfloat16 x) { return __bfloat162float(x); }
__device__ __forceinline__ float nvkv_to_f(__half x) { return __half2float(*(&x)); }

__device__ __forceinline__ float nvkv_decode_e4m3(unsigned char byte) {
    unsigned short hb = (unsigned short)(((byte & 0x80u) << 8) | ((byte & 0x7Fu) << 7));
    return __half2float(__ushort_as_half(hb)) * 256.0f;
}

__device__ __forceinline__ unsigned char nvkv_encode_e4m3(float x) {
    if (isnan(x)) return 0x7F;
    float v = fminf(fmaxf(x, -448.0f), 448.0f);
    unsigned int sign = signbit(v) ? 1u : 0u;
    float abs_v = fabsf(v);
    if (abs_v == 0.0f) return (unsigned char)(sign << 7);
    int exp_raw = (int)((__float_as_uint(abs_v) >> 23) & 0xFFu) - 127;
    int exp_biased = exp_raw + 7;
    if (exp_biased < 1) {
        int m = (int)nearbyintf(abs_v * 512.0f);
        m = max(0, min(7, m));
        return (unsigned char)((sign << 7) | (unsigned int)m);
    }
    if (exp_biased > 15) return (unsigned char)((sign << 7) | 0x7E);
    float pow2 = __uint_as_float((unsigned int)(exp_raw + 127) << 23);
    int m = (int)nearbyintf(((abs_v / pow2) - 1.0f) * 8.0f);
    if (m == 8) {
        m = 0;
        exp_biased += 1;
        if (exp_biased > 15) return (unsigned char)((sign << 7) | 0x7E);
    }
    if (exp_biased == 15 && m == 7) m = 6;
    return (unsigned char)((sign << 7) | ((unsigned int)exp_biased << 3) | (unsigned int)(m & 0x07));
}

__device__ __forceinline__ unsigned char nvkv_encode_e2m1_rtne(float x) {
    unsigned int sign = signbit(x) ? 0x08u : 0x00u;
    float abs_x = fabsf(x);
    unsigned int idx;
    if (abs_x >= 5.0f) idx = 7u;
    else if (abs_x >= 3.5f) idx = 6u;
    else if (abs_x >= 2.5f) idx = 5u;
    else if (abs_x >= 1.75f) idx = 4u;
    else if (abs_x >= 1.25f) idx = 3u;
    else if (abs_x >= 0.75f) idx = 2u;
    else if (abs_x >= 0.25f) idx = 1u;
    else idx = 0u;
    return (unsigned char)(sign | idx);
}

template <typename T>
__device__ __forceinline__ void nvkv_append_row(
    const T* __restrict__ src,
    unsigned char* __restrict__ dst,
    unsigned char* __restrict__ scale_dst,
    unsigned int b,
    unsigned int kv,
    unsigned int t,
    unsigned int nkv,
    unsigned int T_new,
    unsigned int hd,
    unsigned int max_seq,
    unsigned int pos,
    int tid,
    int bs)
{
    size_t src_base = (((size_t)b * nkv + kv) * T_new + t) * hd;
    size_t dst_base = (((size_t)b * nkv + kv) * max_seq + pos) * (hd >> 1);
    size_t sc_base = (((size_t)b * nkv + kv) * max_seq + pos) * (hd >> 4);
    for (unsigned int e = (unsigned int)tid; e < hd; e += (unsigned int)bs) {
        float x = nvkv_to_f(src[src_base + e]);
        float amax = fabsf(x);
        #pragma unroll
        for (int o = 8; o > 0; o >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        }
        unsigned char sbyte = nvkv_encode_e4m3((amax > 0.0f) ? (amax / 6.0f) : 1e-9f);
        float sv = nvkv_decode_e4m3(sbyte);
        if (sv == 0.0f) sv = 1e-9f;
        unsigned char nib = nvkv_encode_e2m1_rtne(x / sv);
        unsigned char hi = (unsigned char)__shfl_xor_sync(0xffffffffu, (unsigned int)nib, 1);
        if ((e & 1u) == 0u) {
            dst[dst_base + (e >> 1)] = (unsigned char)((nib & 0x0Fu) | ((hi & 0x0Fu) << 4));
        }
        if ((e & 15u) == 0u) {
            scale_dst[sc_base + (e >> 4)] = sbyte;
        }
    }
}

template <typename T>
__device__ __forceinline__ void nvkv_append_impl(
    const T* __restrict__ src,
    unsigned char* __restrict__ dst,
    unsigned char* __restrict__ scale_dst,
    unsigned int B, unsigned int nkv, unsigned int T_new, unsigned int hd,
    unsigned int max_seq, unsigned int seq_pos)
{
    unsigned int row = blockIdx.x;
    unsigned int t = row % T_new;
    unsigned int kv = (row / T_new) % nkv;
    unsigned int b = row / (unsigned int)((size_t)T_new * nkv);
    if (b >= B || seq_pos + t >= max_seq) return;
    nvkv_append_row<T>(src, dst, scale_dst, b, kv, t, nkv, T_new, hd, max_seq, seq_pos + t, threadIdx.x, blockDim.x);
}

template <typename T>
__device__ __forceinline__ void nvkv_append_impl_dev(
    const T* __restrict__ src,
    unsigned char* __restrict__ dst,
    unsigned char* __restrict__ scale_dst,
    unsigned int B, unsigned int nkv, unsigned int T_new, unsigned int hd,
    unsigned int max_seq, const unsigned int* __restrict__ seq_pos_ptr)
{
    __shared__ unsigned int seq_pos;
    if (threadIdx.x == 0) seq_pos = *seq_pos_ptr;
    __syncthreads();
    unsigned int row = blockIdx.x;
    unsigned int t = row % T_new;
    unsigned int kv = (row / T_new) % nkv;
    unsigned int b = row / (unsigned int)((size_t)T_new * nkv);
    if (b >= B || seq_pos + t >= max_seq) return;
    nvkv_append_row<T>(src, dst, scale_dst, b, kv, t, nkv, T_new, hd, max_seq, seq_pos + t, threadIdx.x, blockDim.x);
}

extern "C" {

__global__ void kv_quant_append_nvfp4_bf16(
    const __nv_bfloat16* __restrict__ src, unsigned char* __restrict__ dst,
    unsigned char* __restrict__ scale_dst,
    unsigned int B, unsigned int nkv, unsigned int T_new, unsigned int hd,
    unsigned int max_seq, unsigned int seq_pos)
{
    nvkv_append_impl<__nv_bfloat16>(src, dst, scale_dst, B, nkv, T_new, hd, max_seq, seq_pos);
}

__global__ void kv_quant_append_nvfp4_f16(
    const __half* __restrict__ src, unsigned char* __restrict__ dst,
    unsigned char* __restrict__ scale_dst,
    unsigned int B, unsigned int nkv, unsigned int T_new, unsigned int hd,
    unsigned int max_seq, unsigned int seq_pos)
{
    nvkv_append_impl<__half>(src, dst, scale_dst, B, nkv, T_new, hd, max_seq, seq_pos);
}

__global__ void kv_quant_append_nvfp4_bf16_dev(
    const __nv_bfloat16* __restrict__ src, unsigned char* __restrict__ dst,
    unsigned char* __restrict__ scale_dst,
    unsigned int B, unsigned int nkv, unsigned int T_new, unsigned int hd,
    unsigned int max_seq, const unsigned int* __restrict__ seq_pos_ptr)
{
    nvkv_append_impl_dev<__nv_bfloat16>(src, dst, scale_dst, B, nkv, T_new, hd, max_seq, seq_pos_ptr);
}

__global__ void kv_quant_append_nvfp4_f16_dev(
    const __half* __restrict__ src, unsigned char* __restrict__ dst,
    unsigned char* __restrict__ scale_dst,
    unsigned int B, unsigned int nkv, unsigned int T_new, unsigned int hd,
    unsigned int max_seq, const unsigned int* __restrict__ seq_pos_ptr)
{
    nvkv_append_impl_dev<__half>(src, dst, scale_dst, B, nkv, T_new, hd, max_seq, seq_pos_ptr);
}

}
