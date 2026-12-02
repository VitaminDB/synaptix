#include <cuda_fp16.h>
#include <cuda_bf16.h>

__device__ __forceinline__ float load_val_f32(const float *p, int i) { return p[i]; }
__device__ __forceinline__ float load_val_f16(const __half *p, int i) { return __half2float(p[i]); }
__device__ __forceinline__ float load_val_bf16(const __nv_bfloat16 *p, int i) { return __bfloat162float(p[i]); }

__device__ __forceinline__ void store_val_f32(float *p, int i, float v) { p[i] = v; }
__device__ __forceinline__ void store_val_f16(__half *p, int i, float v) { p[i] = __float2half_rn(v); }
__device__ __forceinline__ void store_val_bf16(__nv_bfloat16 *p, int i, float v) { p[i] = __float2bfloat16_rn(v); }

__device__ __forceinline__ float warp_fwht32(float v, int lane) {
#pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
        float o = __shfl_xor_sync(0xffffffffu, v, s);
        v = (lane & s) ? (o - v) : (v + o);
    }
    return v;
}

#define HADAMARD_KERNEL(NAME, T, LOAD, STORE)                                                   \
extern "C" __global__ void NAME(                                                                \
    const T *__restrict__ x,                                                                    \
    const float *__restrict__ signs,                                                            \
    T *__restrict__ out,                                                                        \
    int k,                                                                                      \
    int block_size,                                                                             \
    int inverse                                                                                 \
) {                                                                                             \
    extern __shared__ float smem[];                                                             \
    const int n_blocks_per_row = k / block_size;                                                \
    const int bid = blockIdx.x;                                                                 \
    const int row = bid / n_blocks_per_row;                                                     \
    const int blk = bid % n_blocks_per_row;                                                     \
    const int col_base = blk * block_size;                                                      \
    const int row_base = row * k + col_base;                                                    \
    const int half_b = block_size >> 1;                                                         \
    const int t = threadIdx.x;                                                                  \
                                                                                                \
    float v0 = LOAD(x, row_base + t);                                                           \
    float v1 = LOAD(x, row_base + t + half_b);                                                  \
    if (signs != nullptr && !inverse) {                                                         \
        v0 *= signs[col_base + t];                                                              \
        v1 *= signs[col_base + t + half_b];                                                     \
    }                                                                                           \
    if (block_size == 1024) {                                                                   \
        const int warp = t >> 5;                                                                \
        const int lane = t & 31;                                                                \
        v0 = warp_fwht32(v0, lane);                                                             \
        v1 = warp_fwht32(v1, lane);                                                             \
        smem[lane * 33 + warp] = v0;                                                            \
        smem[lane * 33 + warp + 16] = v1;                                                       \
        __syncthreads();                                                                        \
        float u0 = warp_fwht32(smem[warp * 33 + lane], lane);                                   \
        float u1 = warp_fwht32(smem[(warp + 16) * 33 + lane], lane);                            \
        smem[warp * 33 + lane] = u0;                                                            \
        smem[(warp + 16) * 33 + lane] = u1;                                                     \
        __syncthreads();                                                                        \
        const float inv_sqrt = 0.03125f;                                                        \
        float o0 = smem[lane * 33 + warp] * inv_sqrt;                                           \
        float o1 = smem[lane * 33 + warp + 16] * inv_sqrt;                                      \
        if (signs != nullptr && inverse) {                                                      \
            o0 *= signs[col_base + t];                                                          \
            o1 *= signs[col_base + t + half_b];                                                 \
        }                                                                                       \
        STORE(out, row_base + t, o0);                                                           \
        STORE(out, row_base + t + half_b, o1);                                                  \
        return;                                                                                 \
    }                                                                                           \
    if (block_size >= 64) {                                                                     \
        int lane = t & 31;                                                                      \
        v0 = warp_fwht32(v0, lane);                                                             \
        v1 = warp_fwht32(v1, lane);                                                             \
    }                                                                                           \
    smem[t] = v0;                                                                               \
    smem[t + half_b] = v1;                                                                      \
    __syncthreads();                                                                            \
                                                                                                \
    int start_stride = (block_size >= 64) ? 32 : 1;                                             \
    for (int stride = start_stride; stride < block_size; stride <<= 1) {                        \
        int pair = (t / stride) * (stride << 1) + (t & (stride - 1));                           \
        float a = smem[pair];                                                                   \
        float b = smem[pair + stride];                                                          \
        smem[pair] = a + b;                                                                     \
        smem[pair + stride] = a - b;                                                            \
        __syncthreads();                                                                        \
    }                                                                                           \
                                                                                                \
    float inv_sqrt = rsqrtf((float)block_size);                                                 \
    float o0 = smem[t] * inv_sqrt;                                                              \
    float o1 = smem[t + half_b] * inv_sqrt;                                                     \
    if (signs != nullptr && inverse) {                                                          \
        o0 *= signs[col_base + t];                                                              \
        o1 *= signs[col_base + t + half_b];                                                     \
    }                                                                                           \
    STORE(out, row_base + t, o0);                                                               \
    STORE(out, row_base + t + half_b, o1);                                                      \
}

HADAMARD_KERNEL(hadamard_block_f32, float, load_val_f32, store_val_f32)
HADAMARD_KERNEL(hadamard_block_f16, __half, load_val_f16, store_val_f16)
HADAMARD_KERNEL(hadamard_block_bf16, __nv_bfloat16, load_val_bf16, store_val_bf16)
