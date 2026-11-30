#include <cuda_fp16.h>

#define WARP 32u

extern "C" __global__ void softplus_neg_exp_g(
    const __half* __restrict__ a_f16,
    const float*  __restrict__ dt_bias_f32,
    const float*  __restrict__ a_log_f32,
    float*        __restrict__ g_out_f32,
    unsigned int num_v
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_v) return;
    float a   = __half2float(a_f16[i]);
    float dtb = dt_bias_f32[i];
    float al  = a_log_f32[i];
    float dt  = a + dtb;
    float softplus_dt = __logf(1.0f + __expf(dt));
    float a_log_neg_exp = -__expf(al);
    g_out_f32[i] = softplus_dt * a_log_neg_exp;
}

extern "C" __global__ void sigmoid_f16_to_f32(
    const __half* __restrict__ in_f16,
    float*        __restrict__ out_f32,
    unsigned int n
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = __half2float(in_f16[i]);
    out_f32[i] = 1.0f / (1.0f + __expf(-v));
}

extern "C" __global__ void repeat_interleave_cast_f16_to_f32(
    const __half* __restrict__ in_f16,
    unsigned int in_offset,
    float*        __restrict__ out_f32,
    unsigned int n_rep,
    unsigned int dim
) {
    unsigned int h_out = blockIdx.x;
    unsigned int d = blockIdx.y * blockDim.x + threadIdx.x;
    if (d >= dim) return;
    unsigned int h_in = h_out / n_rep;
    out_f32[h_out * dim + d] = __half2float(in_f16[in_offset + h_in * dim + d]);
}

extern "C" __global__ void rms_norm_gated_f32_in_f16_out(
    const float*  __restrict__ x_f32,
    const __half* __restrict__ gate_f16,
    const __half* __restrict__ weight_f16,
    __half*       __restrict__ out_f16,
    float eps,
    unsigned int dim
) {
    unsigned int row = blockIdx.x;
    unsigned int tid = threadIdx.x;
    unsigned int base = row * dim;

    float xv = (tid < dim) ? x_f32[base + tid] : 0.0f;
    float local_sq = xv * xv;

    for (int offset = 16; offset > 0; offset >>= 1) {
        local_sq += __shfl_down_sync(0xffffffffu, local_sq, offset);
    }
    unsigned int lane = tid & 31u;
    unsigned int warp = tid >> 5;
    __shared__ float sm[32];
    if (lane == 0) sm[warp] = local_sq;
    __syncthreads();

    unsigned int n_warps = (blockDim.x + WARP - 1) / WARP;
    float total = 0.0f;
    if (warp == 0) {
        total = (lane < n_warps) ? sm[lane] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            total += __shfl_down_sync(0xffffffffu, total, offset);
        }
        if (lane == 0) sm[0] = total;
    }
    __syncthreads();
    total = sm[0];

    float mean_sq = total / (float)dim;
    float inv = rsqrtf(mean_sq + eps);

    if (tid >= dim) return;
    float w = __half2float(weight_f16[tid]);
    float g = __half2float(gate_f16[base + tid]);
    float sig = 1.0f / (1.0f + __expf(-g));
    float silu = g * sig;
    float result = w * xv * inv * silu;
    out_f16[base + tid] = __float2half(result);
}

extern "C" __global__ void linear_attn_prep_fused_f16(
    const __half* __restrict__ b_f16,
    const __half* __restrict__ a_f16,
    const float*  __restrict__ dt_bias_f32,
    const float*  __restrict__ a_log_f32,
    float*        __restrict__ beta_f32,
    float*        __restrict__ g_out_f32,
    const __half* __restrict__ post_conv_f16,
    float*        __restrict__ q_out_f32,
    float*        __restrict__ k_out_f32,
    float*        __restrict__ v_out_f32,
    unsigned int num_v,
    unsigned int n_rep,
    unsigned int hk,
    unsigned int hv,
    unsigned int key_dim
) {
    unsigned int region = blockIdx.z;
    unsigned int h_idx  = blockIdx.x;
    unsigned int d      = threadIdx.x;

    if (region == 0u) {
        if (h_idx != 0u) return;
        if (d >= num_v) return;
        float bv = __half2float(b_f16[d]);
        beta_f32[d] = 1.0f / (1.0f + __expf(-bv));
        float av  = __half2float(a_f16[d]);
        float dtb = dt_bias_f32[d];
        float al  = a_log_f32[d];
        float dt  = av + dtb;
        float softplus_dt   = __logf(1.0f + __expf(dt));
        float a_log_neg_exp = -__expf(al);
        g_out_f32[d] = softplus_dt * a_log_neg_exp;
        return;
    }

    if (h_idx >= num_v) return;

    if (region == 1u) {
        if (d >= hk) return;
        unsigned int h_in = h_idx / n_rep;
        q_out_f32[h_idx * hk + d] = __half2float(post_conv_f16[h_in * hk + d]);
        return;
    }
    if (region == 2u) {
        if (d >= hk) return;
        unsigned int h_in = h_idx / n_rep;
        k_out_f32[h_idx * hk + d] = __half2float(post_conv_f16[key_dim + h_in * hk + d]);
        return;
    }

    if (d >= hv) return;
    v_out_f32[h_idx * hv + d] =
        __half2float(post_conv_f16[2u * key_dim + h_idx * hv + d]);
}
