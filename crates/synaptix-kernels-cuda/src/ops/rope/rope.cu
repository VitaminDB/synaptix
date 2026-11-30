#include <cuda_fp16.h>
#include <cuda_bf16.h>

__device__ __forceinline__ float load_x(const __half* p) { return __half2float(*p); }
__device__ __forceinline__ float load_x(const __nv_bfloat16* p) { return __bfloat162float(*p); }
__device__ __forceinline__ float load_x(const float* p) { return *p; }

__device__ __forceinline__ void store_x(__half* p, float v) { *p = __float2half(v); }
__device__ __forceinline__ void store_x(__nv_bfloat16* p, float v) { *p = __float2bfloat16(v); }
__device__ __forceinline__ void store_x(float* p, float v) { *p = v; }

template <typename T>
__device__ __forceinline__ void rope_apply_impl(
    const T* __restrict__ x,
    T*       __restrict__ out,
    const T* __restrict__ cos_table,
    const T* __restrict__ sin_table,
    const unsigned int* __restrict__ start_pos_ptr,
    unsigned int B,
    unsigned int H,
    unsigned int T_seq,
    unsigned int head_dim,
    unsigned int rotary_dim,
    unsigned int pos_count
) {
    unsigned int row = blockIdx.x;
    unsigned int d   = threadIdx.x;
    if (d >= head_dim) return;
    unsigned int t = row % T_seq;

    unsigned int b = row / (H * T_seq);
    unsigned int pos = start_pos_ptr[b < pos_count ? b : 0] + t;

    size_t base = (size_t)row * head_dim;

    if (d >= rotary_dim) {
        out[base + d] = x[base + d];
        return;
    }

    unsigned int half = rotary_dim >> 1;
    bool low = d < half;
    unsigned int partner = low ? (d + half) : (d - half);

    float c = load_x(cos_table + (size_t)pos * rotary_dim + d);
    float s = load_x(sin_table + (size_t)pos * rotary_dim + d);
    float x_val = load_x(x + base + d);
    float x_partner = load_x(x + base + partner);

    float rotated = low ? -x_partner : x_partner;
    float result = x_val * c + rotated * s;
    store_x(out + base + d, result);
}

extern "C" __global__ void rope_apply_partial_f16(
    const __half* __restrict__ x,
    __half* __restrict__       out,
    const __half* __restrict__ cos_table,
    const __half* __restrict__ sin_table,
    const unsigned int* __restrict__ start_pos_ptr,
    unsigned int B,
    unsigned int H,
    unsigned int T_seq,
    unsigned int head_dim,
    unsigned int rotary_dim,
    unsigned int pos_count
) {
    rope_apply_impl<__half>(x, out, cos_table, sin_table, start_pos_ptr,
                            B, H, T_seq, head_dim, rotary_dim, pos_count);
}

extern "C" __global__ void rope_apply_partial_bf16(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__       out,
    const __nv_bfloat16* __restrict__ cos_table,
    const __nv_bfloat16* __restrict__ sin_table,
    const unsigned int* __restrict__ start_pos_ptr,
    unsigned int B,
    unsigned int H,
    unsigned int T_seq,
    unsigned int head_dim,
    unsigned int rotary_dim,
    unsigned int pos_count
) {
    rope_apply_impl<__nv_bfloat16>(x, out, cos_table, sin_table, start_pos_ptr,
                                   B, H, T_seq, head_dim, rotary_dim, pos_count);
}

extern "C" __global__ void rope_apply_partial_f32(
    const float* __restrict__ x,
    float* __restrict__       out,
    const float* __restrict__ cos_table,
    const float* __restrict__ sin_table,
    const unsigned int* __restrict__ start_pos_ptr,
    unsigned int B,
    unsigned int H,
    unsigned int T_seq,
    unsigned int head_dim,
    unsigned int rotary_dim,
    unsigned int pos_count
) {
    rope_apply_impl<float>(x, out, cos_table, sin_table, start_pos_ptr,
                           B, H, T_seq, head_dim, rotary_dim, pos_count);
}

template <typename T>
__device__ __forceinline__ void rope_split_impl(
    const T* __restrict__ x,
    T*       __restrict__ out,
    const float* __restrict__ cos,
    const float* __restrict__ sin,
    unsigned int S,
    unsigned int D
) {
    unsigned int row = blockIdx.x;
    unsigned int d   = threadIdx.x;
    if (d >= D) return;
    unsigned int s    = row % S;
    unsigned int half = D >> 1;
    size_t base = (size_t)row * D;
    unsigned int idx = (d < half) ? d : (d - half);
    float c  = cos[(size_t)s * half + idx];
    float sn = sin[(size_t)s * half + idx];
    float xv = load_x(x + base + d);
    float result;
    if (d < half) {
        float xp = load_x(x + base + d + half);
        result = xv * c - xp * sn;
    } else {
        float xp = load_x(x + base + d - half);
        result = xv * c + xp * sn;
    }
    store_x(out + base + d, result);
}

extern "C" __global__ void rope_split_f16(
    const __half* __restrict__ x, __half* __restrict__ out,
    const float* __restrict__ cos, const float* __restrict__ sin,
    unsigned int S, unsigned int D
) { rope_split_impl<__half>(x, out, cos, sin, S, D); }

extern "C" __global__ void rope_split_bf16(
    const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out,
    const float* __restrict__ cos, const float* __restrict__ sin,
    unsigned int S, unsigned int D
) { rope_split_impl<__nv_bfloat16>(x, out, cos, sin, S, D); }

extern "C" __global__ void rope_split_f32(
    const float* __restrict__ x, float* __restrict__ out,
    const float* __restrict__ cos, const float* __restrict__ sin,
    unsigned int S, unsigned int D
) { rope_split_impl<float>(x, out, cos, sin, S, D); }

template <typename T>
__device__ __forceinline__ void rope_split_partial_impl(
    const T* __restrict__ x,
    T*       __restrict__ out,
    const float* __restrict__ cos,
    const float* __restrict__ sin,
    unsigned int S,
    unsigned int D,
    unsigned int rot_dim,
    unsigned int pos_div
) {
    unsigned int row = blockIdx.x;
    unsigned int d   = threadIdx.x;
    if (d >= D) return;
    size_t base = (size_t)row * D;
    if (d >= rot_dim) {
        out[base + d] = x[base + d];
        return;
    }
    unsigned int s    = (row / pos_div) % S;
    unsigned int half = rot_dim >> 1;
    unsigned int idx  = (d < half) ? d : (d - half);
    float c  = cos[(size_t)s * half + idx];
    float sn = sin[(size_t)s * half + idx];
    float xv = load_x(x + base + d);
    float result;
    if (d < half) {
        float xp = load_x(x + base + d + half);
        result = xv * c - xp * sn;
    } else {
        float xp = load_x(x + base + d - half);
        result = xv * c + xp * sn;
    }
    store_x(out + base + d, result);
}

extern "C" __global__ void rope_split_partial_f16(
    const __half* __restrict__ x, __half* __restrict__ out,
    const float* __restrict__ cos, const float* __restrict__ sin,
    unsigned int S, unsigned int D, unsigned int rot_dim, unsigned int pos_div
) { rope_split_partial_impl<__half>(x, out, cos, sin, S, D, rot_dim, pos_div); }

extern "C" __global__ void rope_split_partial_bf16(
    const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out,
    const float* __restrict__ cos, const float* __restrict__ sin,
    unsigned int S, unsigned int D, unsigned int rot_dim, unsigned int pos_div
) { rope_split_partial_impl<__nv_bfloat16>(x, out, cos, sin, S, D, rot_dim, pos_div); }

extern "C" __global__ void rope_split_partial_f32(
    const float* __restrict__ x, float* __restrict__ out,
    const float* __restrict__ cos, const float* __restrict__ sin,
    unsigned int S, unsigned int D, unsigned int rot_dim, unsigned int pos_div
) { rope_split_partial_impl<float>(x, out, cos, sin, S, D, rot_dim, pos_div); }

template <typename T>
__device__ __forceinline__ void rope_interleaved_impl(
    const T* __restrict__ x,
    T*       __restrict__ out,
    const float* __restrict__ cos,
    const float* __restrict__ sin,
    unsigned int H,
    unsigned int S,
    unsigned int D
) {
    unsigned int row = blockIdx.x;
    unsigned int d   = threadIdx.x;
    if (d >= D) return;
    unsigned int s = (row / H) % S;
    size_t base = (size_t)row * D;
    float c  = cos[(size_t)s * D + d];
    float sn = sin[(size_t)s * D + d];
    float xv = load_x(x + base + d);
    float xp = load_x(x + base + (d ^ 1u));
    float result = (d & 1u) ? (xv * c + xp * sn) : (xv * c - xp * sn);
    store_x(out + base + d, result);
}

extern "C" __global__ void rope_interleaved_f16(
    const __half* __restrict__ x, __half* __restrict__ out,
    const float* __restrict__ cos, const float* __restrict__ sin,
    unsigned int H, unsigned int S, unsigned int D
) { rope_interleaved_impl<__half>(x, out, cos, sin, H, S, D); }

extern "C" __global__ void rope_interleaved_bf16(
    const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out,
    const float* __restrict__ cos, const float* __restrict__ sin,
    unsigned int H, unsigned int S, unsigned int D
) { rope_interleaved_impl<__nv_bfloat16>(x, out, cos, sin, H, S, D); }

extern "C" __global__ void rope_interleaved_f32(
    const float* __restrict__ x, float* __restrict__ out,
    const float* __restrict__ cos, const float* __restrict__ sin,
    unsigned int H, unsigned int S, unsigned int D
) { rope_interleaved_impl<float>(x, out, cos, sin, H, S, D); }
