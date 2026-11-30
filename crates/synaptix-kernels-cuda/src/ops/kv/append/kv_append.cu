#include <cuda_fp16.h>
#include <cuda_bf16.h>

extern "C" {

__global__ void kv_append_slice_bf16(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    unsigned int B, unsigned int kv, unsigned int T_new, unsigned int hd,
    unsigned int max_seq_len, unsigned int seq_pos
) {
    unsigned int n_h2 = (B * kv * T_new * hd) >> 1;
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= n_h2) return;
    unsigned int hd_h2 = hd >> 1;
    unsigned int d_h2 = gid % hd_h2;
    unsigned int t = (gid / hd_h2) % T_new;
    unsigned int k_idx = (gid / (hd_h2 * T_new)) % kv;
    unsigned int b = gid / (hd_h2 * T_new * kv);
    unsigned int d = d_h2 << 1;
    size_t src_off = (((size_t)b * kv + k_idx) * T_new + t) * hd + d;
    size_t dst_off = (((size_t)b * kv + k_idx) * max_seq_len + (seq_pos + t)) * hd + d;
    unsigned int v = *reinterpret_cast<const unsigned int*>(src + src_off);
    *reinterpret_cast<unsigned int*>(dst + dst_off) = v;
}

__global__ void kv_append_slice_bf16_dev(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    unsigned int B, unsigned int kv, unsigned int T_new, unsigned int hd,
    unsigned int max_seq_len,
    const unsigned int* __restrict__ seq_pos_ptr
) {

    unsigned int n_h2 = (B * kv * T_new * hd) >> 1;
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= n_h2) return;
    unsigned int hd_h2 = hd >> 1;
    unsigned int d_h2 = gid % hd_h2;
    unsigned int t = (gid / hd_h2) % T_new;
    unsigned int k_idx = (gid / (hd_h2 * T_new)) % kv;
    unsigned int b = gid / (hd_h2 * T_new * kv);
    unsigned int seq_pos = seq_pos_ptr[b];
    unsigned int d = d_h2 << 1;
    if (seq_pos + t >= max_seq_len) return;
    size_t src_off = (((size_t)b * kv + k_idx) * T_new + t) * hd + d;
    size_t dst_off = (((size_t)b * kv + k_idx) * max_seq_len + (seq_pos + t)) * hd + d;
    unsigned int v = *reinterpret_cast<const unsigned int*>(src + src_off);
    *reinterpret_cast<unsigned int*>(dst + dst_off) = v;
}

__global__ void kv_append_slice_f16(
    const __half* __restrict__ src,
    __half* __restrict__ dst,
    unsigned int B,
    unsigned int kv,
    unsigned int T_new,
    unsigned int hd,
    unsigned int max_seq_len,
    unsigned int seq_pos
) {
    unsigned int n_h2 = (B * kv * T_new * hd) >> 1;
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= n_h2) return;

    unsigned int hd_h2 = hd >> 1;
    unsigned int d_h2  = gid % hd_h2;
    unsigned int t     = (gid / hd_h2) % T_new;
    unsigned int k_idx = (gid / (hd_h2 * T_new)) % kv;
    unsigned int b     = gid / (hd_h2 * T_new * kv);

    unsigned int d = d_h2 << 1;

    size_t src_off = (((size_t)b * kv + k_idx) * T_new + t) * hd + d;

    size_t dst_off = (((size_t)b * kv + k_idx) * max_seq_len + (seq_pos + t)) * hd + d;

    __half2 v = *reinterpret_cast<const __half2*>(src + src_off);
    *reinterpret_cast<__half2*>(dst + dst_off) = v;
}

__global__ void kv_append_slice_u16(
    const unsigned short* __restrict__ src,
    unsigned short* __restrict__ dst,
    unsigned int B,
    unsigned int kv,
    unsigned int T_new,
    unsigned int hd,
    unsigned int max_seq_len,
    unsigned int seq_pos
) {
    unsigned int n_h2 = (B * kv * T_new * hd) >> 1;
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= n_h2) return;

    unsigned int hd_h2 = hd >> 1;
    unsigned int d_h2  = gid % hd_h2;
    unsigned int t     = (gid / hd_h2) % T_new;
    unsigned int k_idx = (gid / (hd_h2 * T_new)) % kv;
    unsigned int b     = gid / (hd_h2 * T_new * kv);

    unsigned int d = d_h2 << 1;

    size_t src_off = (((size_t)b * kv + k_idx) * T_new + t) * hd + d;
    size_t dst_off = (((size_t)b * kv + k_idx) * max_seq_len + (seq_pos + t)) * hd + d;

    unsigned int v = *reinterpret_cast<const unsigned int*>(src + src_off);
    *reinterpret_cast<unsigned int*>(dst + dst_off) = v;
}

__global__ void kv_append_slice_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    unsigned int B,
    unsigned int kv,
    unsigned int T_new,
    unsigned int hd,
    unsigned int max_seq_len,
    unsigned int seq_pos
) {
    unsigned int n = B * kv * T_new * hd;
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= n) return;

    unsigned int d     = gid % hd;
    unsigned int t     = (gid / hd) % T_new;
    unsigned int k_idx = (gid / (hd * T_new)) % kv;
    unsigned int b     = gid / (hd * T_new * kv);

    size_t src_off = (((size_t)b * kv + k_idx) * T_new + t) * hd + d;
    size_t dst_off = (((size_t)b * kv + k_idx) * max_seq_len + (seq_pos + t)) * hd + d;

    dst[dst_off] = src[src_off];
}

__global__ void kv_append_slice_f16_dev(
    const __half* __restrict__ src,
    __half* __restrict__ dst,
    unsigned int B,
    unsigned int kv,
    unsigned int T_new,
    unsigned int hd,
    unsigned int max_seq_len,
    const unsigned int* __restrict__ seq_pos_ptr
) {
    __shared__ unsigned int seq_pos;
    if (threadIdx.x == 0) seq_pos = *seq_pos_ptr;
    __syncthreads();

    unsigned int n_h2 = (B * kv * T_new * hd) >> 1;
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= n_h2) return;

    unsigned int hd_h2 = hd >> 1;
    unsigned int d_h2  = gid % hd_h2;
    unsigned int t     = (gid / hd_h2) % T_new;
    unsigned int k_idx = (gid / (hd_h2 * T_new)) % kv;
    unsigned int b     = gid / (hd_h2 * T_new * kv);

    unsigned int d = d_h2 << 1;

    if (seq_pos + t >= max_seq_len) return;

    size_t src_off = (((size_t)b * kv + k_idx) * T_new + t) * hd + d;
    size_t dst_off = (((size_t)b * kv + k_idx) * max_seq_len + (seq_pos + t)) * hd + d;

    __half2 v = *reinterpret_cast<const __half2*>(src + src_off);
    *reinterpret_cast<__half2*>(dst + dst_off) = v;
}

__global__ void kv_append_slice_u16_dev(
    const unsigned short* __restrict__ src,
    unsigned short* __restrict__ dst,
    unsigned int B,
    unsigned int kv,
    unsigned int T_new,
    unsigned int hd,
    unsigned int max_seq_len,
    const unsigned int* __restrict__ seq_pos_ptr
) {
    __shared__ unsigned int seq_pos;
    if (threadIdx.x == 0) seq_pos = *seq_pos_ptr;
    __syncthreads();

    unsigned int n_h2 = (B * kv * T_new * hd) >> 1;
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= n_h2) return;

    unsigned int hd_h2 = hd >> 1;
    unsigned int d_h2  = gid % hd_h2;
    unsigned int t     = (gid / hd_h2) % T_new;
    unsigned int k_idx = (gid / (hd_h2 * T_new)) % kv;
    unsigned int b     = gid / (hd_h2 * T_new * kv);

    unsigned int d = d_h2 << 1;

    if (seq_pos + t >= max_seq_len) return;

    size_t src_off = (((size_t)b * kv + k_idx) * T_new + t) * hd + d;
    size_t dst_off = (((size_t)b * kv + k_idx) * max_seq_len + (seq_pos + t)) * hd + d;

    unsigned int v = *reinterpret_cast<const unsigned int*>(src + src_off);
    *reinterpret_cast<unsigned int*>(dst + dst_off) = v;
}

__global__ void kv_append_slice_f32_dev(
    const float* __restrict__ src,
    float* __restrict__ dst,
    unsigned int B,
    unsigned int kv,
    unsigned int T_new,
    unsigned int hd,
    unsigned int max_seq_len,
    const unsigned int* __restrict__ seq_pos_ptr
) {
    __shared__ unsigned int seq_pos;
    if (threadIdx.x == 0) seq_pos = *seq_pos_ptr;
    __syncthreads();

    unsigned int n = B * kv * T_new * hd;
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= n) return;

    unsigned int d     = gid % hd;
    unsigned int t     = (gid / hd) % T_new;
    unsigned int k_idx = (gid / (hd * T_new)) % kv;
    unsigned int b     = gid / (hd * T_new * kv);

    if (seq_pos + t >= max_seq_len) return;

    size_t src_off = (((size_t)b * kv + k_idx) * T_new + t) * hd + d;
    size_t dst_off = (((size_t)b * kv + k_idx) * max_seq_len + (seq_pos + t)) * hd + d;

    dst[dst_off] = src[src_off];
}

}
