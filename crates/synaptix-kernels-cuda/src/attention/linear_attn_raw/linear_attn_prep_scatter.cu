#include <cuda_fp16.h>
#include <cuda_bf16.h>

__device__ __forceinline__ float ps_ld(const float* p) { return *p; }
__device__ __forceinline__ float ps_ld(const __half* p) { return __half2float(*p); }
__device__ __forceinline__ float ps_ld(const __nv_bfloat16* p) { return __bfloat162float(*p); }

template <typename T>
__device__ __forceinline__ void prep_scatter_impl(
    const __half* __restrict__ b_f16,
    const __half* __restrict__ a_f16,
    const float*  __restrict__ dt_bias_f32,
    const float*  __restrict__ a_log_f32,
    float*        __restrict__ beta_f32,
    float*        __restrict__ g_f32,
    const T*      __restrict__ conv_out,
    float*        __restrict__ q_f32,
    float*        __restrict__ k_f32,
    float*        __restrict__ v_f32,
    unsigned int T_in,
    unsigned int T_out,
    unsigned int num_v,
    unsigned int n_rep,
    unsigned int hk,
    unsigned int hv,
    unsigned int key_dim
) {
    unsigned int region = blockIdx.z;
    unsigned int t = blockIdx.y;
    if (t >= T_in) return;
    unsigned int conv_dim = 2u * key_dim + num_v * hv;

    if (region == 0u) {
        if (blockIdx.x != 0u) return;
        unsigned int hi = threadIdx.x;
        if (hi >= num_v) return;
        float bv = __half2float(b_f16[t * num_v + hi]);
        beta_f32[hi * T_out + t] = 1.0f / (1.0f + __expf(-bv));
        float av  = __half2float(a_f16[t * num_v + hi]);
        float dt  = av + dt_bias_f32[hi];
        float softplus_dt   = __logf(1.0f + __expf(dt));
        float a_log_neg_exp = -__expf(a_log_f32[hi]);
        g_f32[hi * T_out + t] = softplus_dt * a_log_neg_exp;
        return;
    }

    unsigned int hi = blockIdx.x;
    if (hi >= num_v) return;
    unsigned int d = threadIdx.x;
    unsigned long row_base = (unsigned long)t * conv_dim;

    if (region == 1u) {
        if (d >= hk) return;
        unsigned int h_in = hi / n_rep;
        q_f32[((unsigned long)hi * T_out + t) * hk + d] =
            ps_ld(conv_out + row_base + (unsigned long)h_in * hk + d);
        return;
    }
    if (region == 2u) {
        if (d >= hk) return;
        unsigned int h_in = hi / n_rep;
        k_f32[((unsigned long)hi * T_out + t) * hk + d] =
            ps_ld(conv_out + row_base + (unsigned long)key_dim + (unsigned long)h_in * hk + d);
        return;
    }

    if (d >= hv) return;
    v_f32[((unsigned long)hi * T_out + t) * hv + d] =
        ps_ld(conv_out + row_base + (unsigned long)(2u * key_dim) + (unsigned long)hi * hv + d);
}

extern "C" __global__ void linear_attn_prep_scatter_f16(
    const __half* b_f16, const __half* a_f16,
    const float* dt_bias_f32, const float* a_log_f32,
    float* beta_f32, float* g_f32,
    const __half* conv_out_f16,
    float* q_f32, float* k_f32, float* v_f32,
    unsigned int T_in, unsigned int T_out, unsigned int num_v, unsigned int n_rep,
    unsigned int hk, unsigned int hv, unsigned int key_dim) {
    prep_scatter_impl<__half>(
        b_f16, a_f16, dt_bias_f32, a_log_f32, beta_f32, g_f32, conv_out_f16,
        q_f32, k_f32, v_f32, T_in, T_out, num_v, n_rep, hk, hv, key_dim
    );
}

extern "C" __global__ void linear_attn_prep_scatter_bf16(
    const __half* b_f16, const __half* a_f16,
    const float* dt_bias_f32, const float* a_log_f32,
    float* beta_f32, float* g_f32,
    const __nv_bfloat16* conv_out_bf16,
    float* q_f32, float* k_f32, float* v_f32,
    unsigned int T_in, unsigned int T_out, unsigned int num_v, unsigned int n_rep,
    unsigned int hk, unsigned int hv, unsigned int key_dim) {
    prep_scatter_impl<__nv_bfloat16>(
        b_f16, a_f16, dt_bias_f32, a_log_f32, beta_f32, g_f32, conv_out_bf16,
        q_f32, k_f32, v_f32, T_in, T_out, num_v, n_rep, hk, hv, key_dim
    );
}

extern "C" __global__ void linear_attn_prep_scatter_f32(
    const __half* b_f16, const __half* a_f16,
    const float* dt_bias_f32, const float* a_log_f32,
    float* beta_f32, float* g_f32,
    const float* conv_out_f32,
    float* q_f32, float* k_f32, float* v_f32,
    unsigned int T_in, unsigned int T_out, unsigned int num_v, unsigned int n_rep,
    unsigned int hk, unsigned int hv, unsigned int key_dim) {
    prep_scatter_impl<float>(
        b_f16, a_f16, dt_bias_f32, a_log_f32, beta_f32, g_f32, conv_out_f32,
        q_f32, k_f32, v_f32, T_in, T_out, num_v, n_rep, hk, hv, key_dim
    );
}
