#include <cuda_fp16.h>
#include <cuda_bf16.h>

__device__ __forceinline__ float gemv_warp_sum(float acc) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
    }
    return acc;
}

__device__ __forceinline__ float gemv_block_sum(float acc) {
    acc = gemv_warp_sum(acc);
    if (blockDim.x <= 32u) return acc;
    __shared__ float part[32];
    unsigned int warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    if (lane == 0u) part[warp] = acc;
    __syncthreads();
    float total = 0.f;
    if (threadIdx.x == 0u) {
        for (unsigned int w = 0; w < (blockDim.x >> 5); ++w) total += part[w];
    }
    return total;
}

__device__ __forceinline__ float dot_f16_vec(
    const __half* __restrict__ w_row,
    const __half* __restrict__ x,
    unsigned int K,
    unsigned int lane,
    unsigned int stride)
{
    float acc = 0.f;
    if ((K & 7u) == 0u && (((unsigned long long)w_row | (unsigned long long)x) & 15u) == 0u) {
        unsigned int K8 = K >> 3;
        const uint4* w8 = reinterpret_cast<const uint4*>(w_row);
        const uint4* x8 = reinterpret_cast<const uint4*>(x);
        for (unsigned int k = lane; k < K8; k += stride) {
            uint4 wv = w8[k];
            uint4 xv = x8[k];
            const __half2* wh = reinterpret_cast<const __half2*>(&wv);
            const __half2* xh = reinterpret_cast<const __half2*>(&xv);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 wf = __half22float2(wh[i]);
                float2 xf = __half22float2(xh[i]);
                acc = fmaf(wf.x, xf.x, acc);
                acc = fmaf(wf.y, xf.y, acc);
            }
        }
    } else {
        unsigned int K2 = K >> 1;
        const __half2* w2 = reinterpret_cast<const __half2*>(w_row);
        const __half2* x2 = reinterpret_cast<const __half2*>(x);
        for (unsigned int k = lane; k < K2; k += stride) {
            float2 wf = __half22float2(w2[k]);
            float2 xf = __half22float2(x2[k]);
            acc = fmaf(wf.x, xf.x, acc);
            acc = fmaf(wf.y, xf.y, acc);
        }
    }
    return acc;
}

__device__ __forceinline__ float dot_bf16_vec(
    const __nv_bfloat16* __restrict__ w_row,
    const __nv_bfloat16* __restrict__ x,
    unsigned int K,
    unsigned int lane,
    unsigned int stride)
{
    float acc = 0.f;
    if ((K & 7u) == 0u && (((unsigned long long)w_row | (unsigned long long)x) & 15u) == 0u) {
        unsigned int K8 = K >> 3;
        const uint4* w8 = reinterpret_cast<const uint4*>(w_row);
        const uint4* x8 = reinterpret_cast<const uint4*>(x);
        for (unsigned int k = lane; k < K8; k += stride) {
            uint4 wv = w8[k];
            uint4 xv = x8[k];
            const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
            const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 wf = __bfloat1622float2(wb[i]);
                float2 xf = __bfloat1622float2(xb[i]);
                acc = fmaf(wf.x, xf.x, acc);
                acc = fmaf(wf.y, xf.y, acc);
            }
        }
    } else {
        unsigned int K2 = K >> 1;
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(w_row);
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(x);
        for (unsigned int k = lane; k < K2; k += stride) {
            float2 wf = __bfloat1622float2(w2[k]);
            float2 xf = __bfloat1622float2(x2[k]);
            acc = fmaf(wf.x, xf.x, acc);
            acc = fmaf(wf.y, xf.y, acc);
        }
    }
    return acc;
}

extern "C" __global__ void mma_gemv_f16(
    const __half* __restrict__ W,
    const __half* __restrict__ x,
    __half*       __restrict__ y,
    unsigned int N,
    unsigned int K)
{
    unsigned int row = blockIdx.x;
    if (row >= N) return;
    float acc = dot_f16_vec(W + (size_t)row * K, x, K, threadIdx.x, blockDim.x);
    acc = gemv_block_sum(acc);
    if (threadIdx.x == 0u) y[row] = __float2half(acc);
}

extern "C" __global__ void mma_gemv_f16_w4(
    const __half* __restrict__ W,
    const __half* __restrict__ x,
    __half*       __restrict__ y,
    unsigned int N,
    unsigned int K)
{
    unsigned int row = blockIdx.x * 4u + (threadIdx.x >> 5);
    if (row >= N) return;
    unsigned int lane = threadIdx.x & 31u;
    float acc = dot_f16_vec(W + (size_t)row * K, x, K, lane, 32u);
    acc = gemv_warp_sum(acc);
    if (lane == 0u) y[row] = __float2half(acc);
}

extern "C" __global__ void mma_gemv_bf16(
    const __nv_bfloat16* __restrict__ W,
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16*       __restrict__ y,
    unsigned int N,
    unsigned int K)
{
    unsigned int row = blockIdx.x;
    if (row >= N) return;
    float acc = dot_bf16_vec(W + (size_t)row * K, x, K, threadIdx.x, blockDim.x);
    acc = gemv_block_sum(acc);
    if (threadIdx.x == 0u) y[row] = __float2bfloat16(acc);
}

extern "C" __global__ void mma_gemv_bf16_w4(
    const __nv_bfloat16* __restrict__ W,
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16*       __restrict__ y,
    unsigned int N,
    unsigned int K)
{
    unsigned int row = blockIdx.x * 4u + (threadIdx.x >> 5);
    if (row >= N) return;
    unsigned int lane = threadIdx.x & 31u;
    float acc = dot_bf16_vec(W + (size_t)row * K, x, K, lane, 32u);
    acc = gemv_warp_sum(acc);
    if (lane == 0u) y[row] = __float2bfloat16(acc);
}

extern "C" __global__ void mma_gemv_bf16_f32out(
    const __nv_bfloat16* __restrict__ W,
    const __nv_bfloat16* __restrict__ x,
    float*               __restrict__ y,
    unsigned int N,
    unsigned int K)
{
    unsigned int row = blockIdx.x;
    if (row >= N) return;
    float acc = dot_bf16_vec(W + (size_t)row * K, x, K, threadIdx.x, blockDim.x);
    acc = gemv_block_sum(acc);
    if (threadIdx.x == 0u) y[row] = acc;
}

extern "C" __global__ void mma_gemv_bf16_f32out_w4(
    const __nv_bfloat16* __restrict__ W,
    const __nv_bfloat16* __restrict__ x,
    float*               __restrict__ y,
    unsigned int N,
    unsigned int K)
{
    unsigned int row = blockIdx.x * 4u + (threadIdx.x >> 5);
    if (row >= N) return;
    unsigned int lane = threadIdx.x & 31u;
    float acc = dot_bf16_vec(W + (size_t)row * K, x, K, lane, 32u);
    acc = gemv_warp_sum(acc);
    if (lane == 0u) y[row] = acc;
}

extern "C" __global__ void mma_gemv_f32(
    const float* __restrict__ W,
    const float* __restrict__ x,
    float*       __restrict__ y,
    unsigned int N,
    unsigned int K)
{
    unsigned int row = blockIdx.x;
    if (row >= N) return;
    unsigned int lane = threadIdx.x;
    unsigned int nthr = blockDim.x;

    const float* w_row = W + (size_t)row * K;

    float acc = 0.f;

    unsigned int K4 = K >> 2;
    const float4* w4 = reinterpret_cast<const float4*>(w_row);
    const float4* x4 = reinterpret_cast<const float4*>(x);
    for (unsigned int k = lane; k < K4; k += nthr) {
        float4 wv = w4[k];
        float4 xv = x4[k];
        acc = fmaf(wv.x, xv.x, acc);
        acc = fmaf(wv.y, xv.y, acc);
        acc = fmaf(wv.z, xv.z, acc);
        acc = fmaf(wv.w, xv.w, acc);
    }

    unsigned int tail_start = K4 << 2;
    for (unsigned int k = tail_start + lane; k < K; k += nthr) {
        acc = fmaf(w_row[k], x[k], acc);
    }

    acc = gemv_block_sum(acc);
    if (lane == 0u) y[row] = acc;
}
