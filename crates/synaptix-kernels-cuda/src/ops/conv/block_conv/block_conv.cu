#include <cuda_fp16.h>
#include <cuda_bf16.h>

__device__ __forceinline__ float bc_ld(const __nv_bfloat16* p) { return __bfloat162float(*p); }
__device__ __forceinline__ float bc_ld(const __half* p) { return __half2float(*p); }
__device__ __forceinline__ float bc_ld(const float* p) { return *p; }

__device__ __forceinline__ void bc_st(__nv_bfloat16* p, float v) { *p = __float2bfloat16(v); }
__device__ __forceinline__ void bc_st(__half* p, float v) { *p = __float2half(v); }
__device__ __forceinline__ void bc_st(float* p, float v) { *p = v; }

template <typename T>
__device__ __forceinline__ void dflash_block_conv_impl(
    const T* __restrict__ x,
    const T* __restrict__ delta,
    const T* __restrict__ base,
    T* __restrict__ out,
    int bs,
    int h,
    int taps,
    int groups,
    int group,
    int side)
{
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int total = bs * h;
    if (idx >= total) return;
    int pos = idx / h;
    int col = idx % h;
    int g = col / group;
    int lim = (taps <= pos + 1) ? taps : (pos + 1);
    float acc = 0.0f;
    size_t base_side = (size_t)side * (size_t)taps * (size_t)h + (size_t)col;
    size_t delta_pos = ((size_t)pos * 2u + (size_t)side) * (size_t)taps * (size_t)groups + (size_t)g;
    for (int t = 0; t < lim; ++t) {
        float bv = bc_ld(base + base_side + (size_t)t * (size_t)h);
        float dv = bc_ld(delta + delta_pos + (size_t)t * (size_t)groups);
        float xv = bc_ld(x + (size_t)(pos - t) * (size_t)h + (size_t)col);
        acc += (bv + dv) * xv;
    }
    bc_st(out + (size_t)idx, acc);
}

extern "C" {

__global__ void dflash_block_conv_bf16(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ delta,
    const __nv_bfloat16* __restrict__ base,
    __nv_bfloat16* __restrict__ out,
    int bs, int h, int taps, int groups, int group, int side)
{
    dflash_block_conv_impl<__nv_bfloat16>(x, delta, base, out, bs, h, taps, groups, group, side);
}

__global__ void dflash_block_conv_f16(
    const __half* __restrict__ x,
    const __half* __restrict__ delta,
    const __half* __restrict__ base,
    __half* __restrict__ out,
    int bs, int h, int taps, int groups, int group, int side)
{
    dflash_block_conv_impl<__half>(x, delta, base, out, bs, h, taps, groups, group, side);
}

__global__ void dflash_block_conv_f32(
    const float* __restrict__ x,
    const float* __restrict__ delta,
    const float* __restrict__ base,
    float* __restrict__ out,
    int bs, int h, int taps, int groups, int group, int side)
{
    dflash_block_conv_impl<float>(x, delta, base, out, bs, h, taps, groups, group, side);
}

}
