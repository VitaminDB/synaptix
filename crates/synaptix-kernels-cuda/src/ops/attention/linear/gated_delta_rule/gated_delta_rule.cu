#include <cuda_fp16.h>
#include <cuda_bf16.h>

__device__ __forceinline__ float gdn_ld(const __half* p) { return __half2float(*p); }
__device__ __forceinline__ float gdn_ld(const __nv_bfloat16* p) { return __bfloat162float(*p); }
__device__ __forceinline__ __half gdn_st(const __half*, float v) { return __float2half(v); }
__device__ __forceinline__ __nv_bfloat16 gdn_st(const __nv_bfloat16*, float v) { return __float2bfloat16(v); }
__device__ __forceinline__ float gdn_rnd(const __half*, float v) { return __half2float(__float2half(v)); }
__device__ __forceinline__ float gdn_rnd(const __nv_bfloat16*, float v) { return __bfloat162float(__float2bfloat16(v)); }

extern "C" __global__ void gated_delta_rule_step_f32(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ g,
    const float* __restrict__ beta,
    float* __restrict__ state,
    float* __restrict__ out,
    float q_scale,
    unsigned int B,
    unsigned int H,
    unsigned int hk,
    unsigned int hv
) {
    unsigned int bi = blockIdx.x;
    unsigned int hi = blockIdx.y;
    if (bi >= B || hi >= H) return;
    unsigned int tid = threadIdx.x;
    if (tid >= hk) return;

    extern __shared__ float shm[];
    float* q_sm      = shm;
    float* k_sm      = shm + hk;
    float* reduce_sm = shm + 2 * hk;
    float* scalars_sm = shm + 3 * hk;

    unsigned long long base_qk = (unsigned long long)bi * H * hk + (unsigned long long)hi * hk;
    unsigned long long base_v = (unsigned long long)bi * H * hv + (unsigned long long)hi * hv;
    unsigned long long base_state = (unsigned long long)bi * H * hk * hv + (unsigned long long)hi * hk * hv;

    float qv = q[base_qk + tid];
    float kv = k[base_qk + tid];

    float q_sq = qv * qv;
    float k_sq = kv * kv;
    reduce_sm[tid] = q_sq;
    __syncthreads();
    for (unsigned int s = hk / 2; s > 0; s >>= 1) {
        if (tid < s) reduce_sm[tid] += reduce_sm[tid + s];
        __syncthreads();
    }
    float sum_q_sq = reduce_sm[0];
    __syncthreads();

    reduce_sm[tid] = k_sq;
    __syncthreads();
    for (unsigned int s = hk / 2; s > 0; s >>= 1) {
        if (tid < s) reduce_sm[tid] += reduce_sm[tid + s];
        __syncthreads();
    }
    float sum_k_sq = reduce_sm[0];
    __syncthreads();

    float inv_l2_q = rsqrtf(sum_q_sq + 1e-6f);
    float inv_l2_k = rsqrtf(sum_k_sq + 1e-6f);
    q_sm[tid] = qv * inv_l2_q * q_scale;
    k_sm[tid] = kv * inv_l2_k;

    if (tid == 0) {
        scalars_sm[0] = __expf(g[bi * H + hi]);
        scalars_sm[1] = beta[bi * H + hi];
    }
    __syncthreads();
    float g_t = scalars_sm[0];
    float beta_t = scalars_sm[1];

    float q_k = q_sm[tid];
    float k_k = k_sm[tid];

    for (unsigned int vi = 0; vi < hv; ++vi) {
        unsigned long long state_idx = base_state + (unsigned long long)tid * hv + vi;
        float st = state[state_idx] * g_t;

        reduce_sm[tid] = st * k_k;
        __syncthreads();
        for (unsigned int s = hk / 2; s > 0; s >>= 1) {
            if (tid < s) reduce_sm[tid] += reduce_sm[tid + s];
            __syncthreads();
        }
        float kv_mem = reduce_sm[0];
        __syncthreads();

        if (tid == 0) {
            float vt = v[base_v + vi];
            scalars_sm[2] = (vt - kv_mem) * beta_t;
        }
        __syncthreads();
        float delta = scalars_sm[2];

        float new_st = st + k_k * delta;
        state[state_idx] = new_st;

        reduce_sm[tid] = new_st * q_k;
        __syncthreads();
        for (unsigned int s = hk / 2; s > 0; s >>= 1) {
            if (tid < s) reduce_sm[tid] += reduce_sm[tid + s];
            __syncthreads();
        }
        if (tid == 0) {
            out[base_v + vi] = reduce_sm[0];
        }
        __syncthreads();
    }
}

extern "C" __global__ void gated_delta_rule_step_fused_rms_norm_f32_to_f16(
    const float*  __restrict__ q,
    const float*  __restrict__ k,
    const float*  __restrict__ v,
    const float*  __restrict__ g,
    const float*  __restrict__ beta,
    float*        __restrict__ state,
    const __half* __restrict__ gate_f16,
    const __half* __restrict__ weight_f16,
    __half*       __restrict__ out_f16,
    float q_scale,
    float eps,
    unsigned int B,
    unsigned int H,
    unsigned int hk,
    unsigned int hv,
    unsigned int gate_mode
) {
    unsigned int bi = blockIdx.x;
    unsigned int hi = blockIdx.y;
    if (bi >= B || hi >= H) return;
    unsigned int tid = threadIdx.x;
    if (tid >= hk) return;

    extern __shared__ float shm[];
    float* q_sm       = shm;
    float* k_sm       = shm + hk;
    float* reduce_sm  = shm + 2u * hk;
    float* scalars_sm = shm + 3u * hk;
    float* core_sm    = shm + 3u * hk + 4u;

    unsigned long long base_qk    = (unsigned long long)bi * H * hk + (unsigned long long)hi * hk;
    unsigned long long base_v     = (unsigned long long)bi * H * hv + (unsigned long long)hi * hv;
    unsigned long long base_state = (unsigned long long)bi * H * hk * hv + (unsigned long long)hi * hk * hv;

    float qv = q[base_qk + tid];
    float kv = k[base_qk + tid];

    float q_sq = qv * qv;
    float k_sq = kv * kv;
    reduce_sm[tid] = q_sq;
    __syncthreads();
    for (unsigned int s = hk / 2u; s > 0u; s >>= 1) {
        if (tid < s) reduce_sm[tid] += reduce_sm[tid + s];
        __syncthreads();
    }
    float sum_q_sq = reduce_sm[0];
    __syncthreads();

    reduce_sm[tid] = k_sq;
    __syncthreads();
    for (unsigned int s = hk / 2u; s > 0u; s >>= 1) {
        if (tid < s) reduce_sm[tid] += reduce_sm[tid + s];
        __syncthreads();
    }
    float sum_k_sq = reduce_sm[0];
    __syncthreads();

    float inv_l2_q = rsqrtf(sum_q_sq + 1e-6f);
    float inv_l2_k = rsqrtf(sum_k_sq + 1e-6f);
    q_sm[tid] = qv * inv_l2_q * q_scale;
    k_sm[tid] = kv * inv_l2_k;

    if (tid == 0u) {
        scalars_sm[0] = __expf(g[bi * H + hi]);
        scalars_sm[1] = beta[bi * H + hi];
    }
    __syncthreads();
    float g_t    = scalars_sm[0];
    float beta_t = scalars_sm[1];

    {
        unsigned int vi = tid;
        unsigned long long col = base_state + vi;
        float kv_mem = 0.0f;
        for (unsigned int kk = 0u; kk < hk; ++kk) {
            float st = state[col + (unsigned long long)kk * hv] * g_t;
            kv_mem += st * k_sm[kk];
        }
        float delta = (v[base_v + vi] - kv_mem) * beta_t;
        float out_acc = 0.0f;
        for (unsigned int kk = 0u; kk < hk; ++kk) {
            unsigned long long idx = col + (unsigned long long)kk * hv;
            float new_st = state[idx] * g_t + k_sm[kk] * delta;
            state[idx] = new_st;
            out_acc += new_st * q_sm[kk];
        }
        core_sm[vi] = out_acc;
    }
    __syncthreads();

    if (tid >= hv) return;

    float xv = core_sm[tid];
    float local_sq = xv * xv;

    reduce_sm[tid] = local_sq;
    __syncthreads();
    for (unsigned int s = hv / 2u; s > 0u; s >>= 1) {
        if (tid < s) reduce_sm[tid] += reduce_sm[tid + s];
        __syncthreads();
    }
    float total = reduce_sm[0];
    __syncthreads();

    float mean_sq = total / (float)hv;
    float inv = rsqrtf(mean_sq + eps);

    float w   = __half2float(weight_f16[tid]);
    float gz  = __half2float(gate_f16[base_v + tid]);
    float sig = 1.0f / (1.0f + __expf(-gz));
    float act = gate_mode ? sig : gz * sig;
    float result = w * xv * inv * act;
    out_f16[base_v + tid] = __float2half(result);
}

template <typename T>
__device__ __forceinline__ void gdn_decode_step_impl(
    const T*      __restrict__ x,
    T*            __restrict__ conv_state,
    const T*      __restrict__ conv_w,
    const T*      __restrict__ a_in,
    const T*      __restrict__ b_in,
    const float*  __restrict__ dt_bias,
    const float*  __restrict__ a_log,
    float*        __restrict__ state,
    const T*      __restrict__ gate_in,
    const T*      __restrict__ weight_in,
    T*            __restrict__ out_buf,
    float q_scale,
    float eps,
    unsigned int num_k,
    unsigned int n_rep,
    unsigned int hk,
    unsigned int hv,
    unsigned int conv_k,
    unsigned int ks_n,
    unsigned int gate_mode
) {
    unsigned int kh = blockIdx.x;
    if (kh >= num_k) return;
    unsigned int tid = threadIdx.x;
    unsigned int d = tid % hv;
    unsigned int rest = tid / hv;
    unsigned int ks = rest % ks_n;
    unsigned int sub = rest / ks_n;
    if (sub >= n_rep) return;
    unsigned int num_v = num_k * n_rep;
    unsigned int vh = kh * n_rep + sub;
    unsigned int key_dim = num_k * hk;
    unsigned int conv_dim = 2u * key_dim + num_v * hv;
    unsigned int km1 = conv_k - 1u;

    extern __shared__ float shm[];
    float* q_sm      = shm;
    float* k_sm      = shm + hk;
    float* v_sm      = shm + 2u * hk;
    float* reduce_sm = v_sm + n_rep * hv;
    float* core_sm   = reduce_sm + n_rep * hv;
    float* part_sm   = core_sm + n_rep * hv;
    float* scal_sm   = part_sm + n_rep * ks_n * hv;

    auto conv_ch = [&](unsigned int c) -> float {
        const T* wc = conv_w + (size_t)c * conv_k;
        float xc = gdn_ld(x + c);
        float acc = 0.0f;
        for (unsigned int j = 0u; j < km1; ++j)
            acc += gdn_ld(conv_state + (size_t)j * conv_dim + c) * gdn_ld(wc + j);
        acc += xc * gdn_ld(wc + km1);
        acc = acc / (1.0f + expf(-acc));
        for (unsigned int j = 0u; j + 1u < km1; ++j)
            conv_state[(size_t)j * conv_dim + c] = conv_state[(size_t)(j + 1u) * conv_dim + c];
        if (km1 > 0u) conv_state[(size_t)(km1 - 1u) * conv_dim + c] = gdn_st(x, xc);
        return gdn_rnd(x, acc);
    };

    if (ks == 0u) {
        if (sub == 0u) q_sm[d] = conv_ch(kh * hk + d);
        if (sub == (n_rep > 1u ? 1u : 0u)) k_sm[d] = conv_ch(key_dim + kh * hk + d);
        v_sm[sub * hv + d] = conv_ch(2u * key_dim + vh * hv + d);
        if (d == 0u) {
            float bv = gdn_ld(b_in + vh);
            scal_sm[sub * 2u + 1u] = 1.0f / (1.0f + __expf(-bv));
            float av = gdn_ld(a_in + vh);
            float dt = av + dt_bias[vh];
            float softplus_dt = __logf(1.0f + __expf(dt));
            float g = softplus_dt * (-__expf(a_log[vh]));
            scal_sm[sub * 2u] = __expf(g);
        }
    }
    __syncthreads();

    bool lead = (sub == 0u && ks == 0u);
    float qv = q_sm[d];
    float kv = k_sm[d];
    if (lead) reduce_sm[d] = qv * qv;
    __syncthreads();
    for (unsigned int s = hk / 2u; s > 0u; s >>= 1) {
        if (lead && d < s) reduce_sm[d] += reduce_sm[d + s];
        __syncthreads();
    }
    float sum_q_sq = reduce_sm[0];
    __syncthreads();
    if (lead) reduce_sm[d] = kv * kv;
    __syncthreads();
    for (unsigned int s = hk / 2u; s > 0u; s >>= 1) {
        if (lead && d < s) reduce_sm[d] += reduce_sm[d + s];
        __syncthreads();
    }
    float sum_k_sq = reduce_sm[0];
    __syncthreads();
    if (lead) {
        q_sm[d] = qv * rsqrtf(sum_q_sq + 1e-6f) * q_scale;
        k_sm[d] = kv * rsqrtf(sum_k_sq + 1e-6f);
    }
    __syncthreads();

    float g_t = scal_sm[sub * 2u];
    float beta_t = scal_sm[sub * 2u + 1u];
    unsigned int vi = d;
    unsigned long long col = (unsigned long long)vh * hk * hv + vi;
    float* part = part_sm + (sub * ks_n) * hv;
    float st_reg[16];
    unsigned int n_reg = 0u;
    {
        float kv_mem = 0.0f;
        #pragma unroll 8
        for (unsigned int kk = ks; kk < hk; kk += ks_n) {
            float st = state[col + (unsigned long long)kk * hv] * g_t;
            if (n_reg < 16u) st_reg[n_reg++] = st;
            kv_mem += st * k_sm[kk];
        }
        part[ks * hv + vi] = kv_mem;
    }
    __syncthreads();
    float kv_mem = 0.0f;
    for (unsigned int j = 0u; j < ks_n; ++j) kv_mem += part[j * hv + vi];
    float delta = (v_sm[sub * hv + vi] - kv_mem) * beta_t;
    __syncthreads();
    {
        float out_acc = 0.0f;
        unsigned int ri = 0u;
        #pragma unroll 8
        for (unsigned int kk = ks; kk < hk; kk += ks_n) {
            unsigned long long idx = col + (unsigned long long)kk * hv;
            float base_st = (ri < n_reg) ? st_reg[ri++] : (state[idx] * g_t);
            float new_st = base_st + k_sm[kk] * delta;
            state[idx] = new_st;
            out_acc += new_st * q_sm[kk];
        }
        part[ks * hv + vi] = out_acc;
    }
    __syncthreads();
    if (ks != 0u) return;
    {
        float out_acc = 0.0f;
        for (unsigned int j = 0u; j < ks_n; ++j) out_acc += part[j * hv + vi];
        core_sm[sub * hv + vi] = out_acc;
    }

    float* red = reduce_sm + sub * hv;
    float xv = core_sm[sub * hv + d];
    red[d] = xv * xv;
    asm volatile("bar.sync 1, %0;" :: "r"(n_rep * hv));
    for (unsigned int s = hv / 2u; s > 0u; s >>= 1) {
        if (d < s) red[d] += red[d + s];
        asm volatile("bar.sync 1, %0;" :: "r"(n_rep * hv));
    }
    float total = red[0];
    float inv = rsqrtf(total / (float)hv + eps);
    float w = gdn_ld(weight_in + d);
    float gz = gdn_ld(gate_in + (size_t)vh * hv + d);
    float sig = 1.0f / (1.0f + __expf(-gz));
    float act = gate_mode ? sig : gz * sig;
    out_buf[(size_t)vh * hv + d] = gdn_st(x, w * xv * inv * act);
}

extern "C" __global__ void gdn_decode_step_f16(
    const __half* __restrict__ x, __half* __restrict__ conv_state, const __half* __restrict__ conv_w,
    const __half* __restrict__ a_f16, const __half* __restrict__ b_f16, const float* __restrict__ dt_bias,
    const float* __restrict__ a_log, float* __restrict__ state, const __half* __restrict__ gate_f16,
    const __half* __restrict__ weight_f16, __half* __restrict__ out_f16,
    float q_scale, float eps, unsigned int num_k, unsigned int n_rep,
    unsigned int hk, unsigned int hv, unsigned int conv_k, unsigned int ks_n, unsigned int gate_mode
) {
    gdn_decode_step_impl<__half>(x, conv_state, conv_w, a_f16, b_f16, dt_bias, a_log, state,
        gate_f16, weight_f16, out_f16, q_scale, eps, num_k, n_rep, hk, hv, conv_k, ks_n, gate_mode);
}

extern "C" __global__ void gdn_decode_step_bf16(
    const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ conv_state, const __nv_bfloat16* __restrict__ conv_w,
    const __nv_bfloat16* __restrict__ a_in, const __nv_bfloat16* __restrict__ b_in, const float* __restrict__ dt_bias,
    const float* __restrict__ a_log, float* __restrict__ state, const __nv_bfloat16* __restrict__ gate_in,
    const __nv_bfloat16* __restrict__ weight_in, __nv_bfloat16* __restrict__ out_buf,
    float q_scale, float eps, unsigned int num_k, unsigned int n_rep,
    unsigned int hk, unsigned int hv, unsigned int conv_k, unsigned int ks_n, unsigned int gate_mode
) {
    gdn_decode_step_impl<__nv_bfloat16>(x, conv_state, conv_w, a_in, b_in, dt_bias, a_log, state,
        gate_in, weight_in, out_buf, q_scale, eps, num_k, n_rep, hk, hv, conv_k, ks_n, gate_mode);
}

template <typename T>
__device__ __forceinline__ void gdn_decode_step_v_impl(
    const T*      __restrict__ x,
    const T*      __restrict__ conv_in,
    T*            __restrict__ conv_out,
    const T*      __restrict__ conv_w,
    const T*      __restrict__ a_in,
    const T*      __restrict__ b_in,
    const float*  __restrict__ dt_bias,
    const float*  __restrict__ a_log,
    float*        __restrict__ state,
    const T*      __restrict__ gate_in,
    const T*      __restrict__ weight_in,
    T*            __restrict__ out_buf,
    float q_scale,
    float eps,
    unsigned int num_k,
    unsigned int n_rep,
    unsigned int hk,
    unsigned int hv,
    unsigned int conv_k,
    unsigned int ks_n,
    unsigned int gate_mode
) {
    unsigned int vh = blockIdx.x;
    unsigned int num_v = num_k * n_rep;
    if (vh >= num_v) return;
    unsigned int kh = vh / n_rep;
    unsigned int sub = vh % n_rep;
    unsigned int tid = threadIdx.x;
    unsigned int d = tid % hv;
    unsigned int ks = tid / hv;
    if (ks >= ks_n) return;
    unsigned int key_dim = num_k * hk;
    unsigned int conv_dim = 2u * key_dim + num_v * hv;
    unsigned int km1 = conv_k - 1u;

    extern __shared__ float shm[];
    float* q_sm      = shm;
    float* k_sm      = shm + hk;
    float* v_sm      = shm + 2u * hk;
    float* reduce_sm = v_sm + hv;
    float* core_sm   = reduce_sm + hv;
    float* part      = core_sm + hv;
    float* scal_sm   = part + ks_n * hv;

    auto conv_ch = [&](unsigned int c, bool write) -> float {
        const T* wc = conv_w + (size_t)c * conv_k;
        float xc = gdn_ld(x + c);
        float acc = 0.0f;
        for (unsigned int j = 0u; j < km1; ++j)
            acc += gdn_ld(conv_in + (size_t)j * conv_dim + c) * gdn_ld(wc + j);
        acc += xc * gdn_ld(wc + km1);
        acc = acc / (1.0f + expf(-acc));
        if (write) {
            for (unsigned int j = 0u; j + 1u < km1; ++j)
                conv_out[(size_t)j * conv_dim + c] = conv_in[(size_t)(j + 1u) * conv_dim + c];
            if (km1 > 0u) conv_out[(size_t)(km1 - 1u) * conv_dim + c] = gdn_st(x, xc);
        }
        return gdn_rnd(x, acc);
    };

    if (ks == 0u) {
        q_sm[d] = conv_ch(kh * hk + d, sub == 0u);
        k_sm[d] = conv_ch(key_dim + kh * hk + d, sub == 0u);
        v_sm[d] = conv_ch(2u * key_dim + vh * hv + d, true);
        if (d == 0u) {
            float bv = gdn_ld(b_in + vh);
            scal_sm[1] = 1.0f / (1.0f + __expf(-bv));
            float av = gdn_ld(a_in + vh);
            float dt = av + dt_bias[vh];
            float softplus_dt = __logf(1.0f + __expf(dt));
            float g = softplus_dt * (-__expf(a_log[vh]));
            scal_sm[0] = __expf(g);
        }
    }
    __syncthreads();

    bool lead = (ks == 0u);
    float qv = q_sm[d];
    float kv = k_sm[d];
    if (lead) reduce_sm[d] = qv * qv;
    __syncthreads();
    for (unsigned int s = hk / 2u; s > 0u; s >>= 1) {
        if (lead && d < s) reduce_sm[d] += reduce_sm[d + s];
        __syncthreads();
    }
    float sum_q_sq = reduce_sm[0];
    __syncthreads();
    if (lead) reduce_sm[d] = kv * kv;
    __syncthreads();
    for (unsigned int s = hk / 2u; s > 0u; s >>= 1) {
        if (lead && d < s) reduce_sm[d] += reduce_sm[d + s];
        __syncthreads();
    }
    float sum_k_sq = reduce_sm[0];
    __syncthreads();
    if (lead) {
        q_sm[d] = qv * rsqrtf(sum_q_sq + 1e-6f) * q_scale;
        k_sm[d] = kv * rsqrtf(sum_k_sq + 1e-6f);
    }
    __syncthreads();

    float g_t = scal_sm[0];
    float beta_t = scal_sm[1];
    unsigned int vi = d;
    unsigned long long col = (unsigned long long)vh * hk * hv + vi;
    {
        float kv_mem = 0.0f;
        #pragma unroll 8
        for (unsigned int kk = ks; kk < hk; kk += ks_n) {
            float st = state[col + (unsigned long long)kk * hv] * g_t;
            kv_mem += st * k_sm[kk];
        }
        part[ks * hv + vi] = kv_mem;
    }
    __syncthreads();
    float kv_mem = 0.0f;
    for (unsigned int j = 0u; j < ks_n; ++j) kv_mem += part[j * hv + vi];
    float delta = (v_sm[vi] - kv_mem) * beta_t;
    __syncthreads();
    {
        float out_acc = 0.0f;
        #pragma unroll 8
        for (unsigned int kk = ks; kk < hk; kk += ks_n) {
            unsigned long long idx = col + (unsigned long long)kk * hv;
            float new_st = state[idx] * g_t + k_sm[kk] * delta;
            state[idx] = new_st;
            out_acc += new_st * q_sm[kk];
        }
        part[ks * hv + vi] = out_acc;
    }
    __syncthreads();
    if (ks != 0u) return;
    {
        float out_acc = 0.0f;
        for (unsigned int j = 0u; j < ks_n; ++j) out_acc += part[j * hv + vi];
        core_sm[vi] = out_acc;
    }
    float xv = core_sm[d];
    reduce_sm[d] = xv * xv;
    asm volatile("bar.sync 1, %0;" :: "r"(hv));
    for (unsigned int s = hv / 2u; s > 0u; s >>= 1) {
        if (d < s) reduce_sm[d] += reduce_sm[d + s];
        asm volatile("bar.sync 1, %0;" :: "r"(hv));
    }
    float total = reduce_sm[0];
    float inv = rsqrtf(total / (float)hv + eps);
    float w = gdn_ld(weight_in + d);
    float gz = gdn_ld(gate_in + (size_t)vh * hv + d);
    float sig = 1.0f / (1.0f + __expf(-gz));
    float act = gate_mode ? sig : gz * sig;
    out_buf[(size_t)vh * hv + d] = gdn_st(x, w * xv * inv * act);
}

extern "C" __global__ void gdn_decode_step_v_f16(
    const __half* __restrict__ x, const __half* __restrict__ conv_in, __half* __restrict__ conv_out,
    const __half* __restrict__ conv_w, const __half* __restrict__ a_f16, const __half* __restrict__ b_f16,
    const float* __restrict__ dt_bias, const float* __restrict__ a_log, float* __restrict__ state,
    const __half* __restrict__ gate_f16, const __half* __restrict__ weight_f16, __half* __restrict__ out_f16,
    float q_scale, float eps, unsigned int num_k, unsigned int n_rep,
    unsigned int hk, unsigned int hv, unsigned int conv_k, unsigned int ks_n, unsigned int gate_mode
) {
    gdn_decode_step_v_impl<__half>(x, conv_in, conv_out, conv_w, a_f16, b_f16, dt_bias, a_log, state,
        gate_f16, weight_f16, out_f16, q_scale, eps, num_k, n_rep, hk, hv, conv_k, ks_n, gate_mode);
}

extern "C" __global__ void gdn_decode_step_v_bf16(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ conv_in, __nv_bfloat16* __restrict__ conv_out,
    const __nv_bfloat16* __restrict__ conv_w, const __nv_bfloat16* __restrict__ a_in, const __nv_bfloat16* __restrict__ b_in,
    const float* __restrict__ dt_bias, const float* __restrict__ a_log, float* __restrict__ state,
    const __nv_bfloat16* __restrict__ gate_in, const __nv_bfloat16* __restrict__ weight_in, __nv_bfloat16* __restrict__ out_buf,
    float q_scale, float eps, unsigned int num_k, unsigned int n_rep,
    unsigned int hk, unsigned int hv, unsigned int conv_k, unsigned int ks_n, unsigned int gate_mode
) {
    gdn_decode_step_v_impl<__nv_bfloat16>(x, conv_in, conv_out, conv_w, a_in, b_in, dt_bias, a_log, state,
        gate_in, weight_in, out_buf, q_scale, eps, num_k, n_rep, hk, hv, conv_k, ks_n, gate_mode);
}

template <typename T>
__device__ __forceinline__ void gdn_verify_prep_impl(
    const T*      __restrict__ all_in,
    T*            __restrict__ conv_state,
    T*            __restrict__ snap_conv,
    const T*      __restrict__ conv_w,
    const float*  __restrict__ dt_bias,
    const float*  __restrict__ a_log,
    float*        __restrict__ q_out,
    float*        __restrict__ k_out,
    float*        __restrict__ v_out,
    float*        __restrict__ g_out,
    float*        __restrict__ beta_out,
    float q_scale,
    unsigned int s_steps,
    unsigned int num_k,
    unsigned int n_rep,
    unsigned int hk,
    unsigned int hv,
    unsigned int conv_k
) {
    unsigned int kh = blockIdx.x;
    if (kh >= num_k) return;
    unsigned int d = threadIdx.x;
    if (d >= hk) return;
    unsigned int num_v = num_k * n_rep;
    unsigned int key_dim = num_k * hk;
    unsigned int value_dim = num_v * hv;
    unsigned int conv_dim = 2u * key_dim + value_dim;
    unsigned int all_stride = conv_dim + value_dim + 2u * num_v;
    unsigned int km1 = conv_k - 1u;
    extern __shared__ float reduce_sm[];

    auto conv_ch = [&](const T* x_row, unsigned int c, unsigned int t) -> float {
        const T* wc = conv_w + (size_t)c * conv_k;
        float xc = gdn_ld(x_row + c);
        float acc = 0.0f;
        for (unsigned int j = 0u; j < km1; ++j)
            acc += gdn_ld(conv_state + (size_t)j * conv_dim + c) * gdn_ld(wc + j);
        acc += xc * gdn_ld(wc + km1);
        acc = acc / (1.0f + expf(-acc));
        for (unsigned int j = 0u; j + 1u < km1; ++j)
            conv_state[(size_t)j * conv_dim + c] = conv_state[(size_t)(j + 1u) * conv_dim + c];
        if (km1 > 0u) conv_state[(size_t)(km1 - 1u) * conv_dim + c] = gdn_st(all_in, xc);
        if (t + 1u < s_steps && km1 > 0u) {
            T* sc = snap_conv + (size_t)t * km1 * conv_dim;
            for (unsigned int j = 0u; j < km1; ++j)
                sc[(size_t)j * conv_dim + c] = conv_state[(size_t)j * conv_dim + c];
        }
        return gdn_rnd(all_in, acc);
    };

    for (unsigned int t = 0u; t < s_steps; ++t) {
        const T* x_row = all_in + (size_t)t * all_stride;
        float qv = conv_ch(x_row, kh * hk + d, t);
        float kv = conv_ch(x_row, key_dim + kh * hk + d, t);
        for (unsigned int sub = 0u; sub < n_rep; ++sub) {
            unsigned int vh = kh * n_rep + sub;
            float vv = conv_ch(x_row, 2u * key_dim + vh * hv + d, t);
            v_out[((size_t)t * num_v + vh) * hv + d] = vv;
            if (d == 0u) {
                float av = gdn_ld(x_row + conv_dim + value_dim + vh);
                float bv = gdn_ld(x_row + conv_dim + value_dim + num_v + vh);
                beta_out[(size_t)t * num_v + vh] = 1.0f / (1.0f + __expf(-bv));
                float dt = av + dt_bias[vh];
                float softplus_dt = __logf(1.0f + __expf(dt));
                float g = softplus_dt * (-__expf(a_log[vh]));
                g_out[(size_t)t * num_v + vh] = __expf(g);
            }
        }
        reduce_sm[d] = qv * qv;
        __syncthreads();
        for (unsigned int st = hk / 2u; st > 0u; st >>= 1) {
            if (d < st) reduce_sm[d] += reduce_sm[d + st];
            __syncthreads();
        }
        float sum_q_sq = reduce_sm[0];
        __syncthreads();
        reduce_sm[d] = kv * kv;
        __syncthreads();
        for (unsigned int st = hk / 2u; st > 0u; st >>= 1) {
            if (d < st) reduce_sm[d] += reduce_sm[d + st];
            __syncthreads();
        }
        float sum_k_sq = reduce_sm[0];
        __syncthreads();
        q_out[((size_t)t * num_k + kh) * hk + d] = qv * rsqrtf(sum_q_sq + 1e-6f) * q_scale;
        k_out[((size_t)t * num_k + kh) * hk + d] = kv * rsqrtf(sum_k_sq + 1e-6f);
    }
}

extern "C" __global__ void gdn_verify_prep_f16(
    const __half* __restrict__ all_in, __half* __restrict__ conv_state, __half* __restrict__ snap_conv,
    const __half* __restrict__ conv_w, const float* __restrict__ dt_bias, const float* __restrict__ a_log,
    float* __restrict__ q_out, float* __restrict__ k_out, float* __restrict__ v_out,
    float* __restrict__ g_out, float* __restrict__ beta_out,
    float q_scale, unsigned int s_steps, unsigned int num_k, unsigned int n_rep,
    unsigned int hk, unsigned int hv, unsigned int conv_k
) {
    gdn_verify_prep_impl<__half>(all_in, conv_state, snap_conv, conv_w, dt_bias, a_log,
        q_out, k_out, v_out, g_out, beta_out, q_scale, s_steps, num_k, n_rep, hk, hv, conv_k);
}

extern "C" __global__ void gdn_verify_prep_bf16(
    const __nv_bfloat16* __restrict__ all_in, __nv_bfloat16* __restrict__ conv_state, __nv_bfloat16* __restrict__ snap_conv,
    const __nv_bfloat16* __restrict__ conv_w, const float* __restrict__ dt_bias, const float* __restrict__ a_log,
    float* __restrict__ q_out, float* __restrict__ k_out, float* __restrict__ v_out,
    float* __restrict__ g_out, float* __restrict__ beta_out,
    float q_scale, unsigned int s_steps, unsigned int num_k, unsigned int n_rep,
    unsigned int hk, unsigned int hv, unsigned int conv_k
) {
    gdn_verify_prep_impl<__nv_bfloat16>(all_in, conv_state, snap_conv, conv_w, dt_bias, a_log,
        q_out, k_out, v_out, g_out, beta_out, q_scale, s_steps, num_k, n_rep, hk, hv, conv_k);
}

extern "C" __global__ void gdn_verify_scan_f32(
    const float* __restrict__ q_in,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ g_in,
    const float* __restrict__ beta_in,
    float*       __restrict__ state,
    float*       __restrict__ snap_ssm,
    float*       __restrict__ core_out,
    unsigned int s_steps,
    unsigned int num_k,
    unsigned int n_rep,
    unsigned int hk,
    unsigned int hv
) {
    unsigned int vh = blockIdx.x;
    unsigned int num_v = num_k * n_rep;
    if (vh >= num_v) return;
    unsigned int kh = vh / n_rep;
    unsigned int vi_local = threadIdx.x;
    unsigned int ks = threadIdx.y;
    unsigned int vi = blockIdx.y * 16u + vi_local;
    if (vi >= hv) return;
    unsigned int tid = ks * 16u + vi_local;

    __shared__ float q_sm[128];
    __shared__ float k_sm[128];
    __shared__ float part[8 * 16];

    unsigned long long head_base = (unsigned long long)vh * hk * hv + vi;
    float st[16];
    unsigned int n_it = hk / 8u;
    #pragma unroll 16
    for (unsigned int i = 0u; i < 16u; ++i) {
        if (i < n_it) {
            unsigned int kk = ks + i * 8u;
            st[i] = state[head_base + (unsigned long long)kk * hv];
        }
    }

    for (unsigned int t = 0u; t < s_steps; ++t) {
        if (tid < hk) {
            q_sm[tid] = q_in[((size_t)t * num_k + kh) * hk + tid];
            k_sm[tid] = k_in[((size_t)t * num_k + kh) * hk + tid];
        }
        __syncthreads();

        float g_t = g_in[(size_t)t * num_v + vh];
        float beta_t = beta_in[(size_t)t * num_v + vh];
        float v_t = v_in[((size_t)t * num_v + vh) * hv + vi];

        float kv_acc = 0.0f;
        #pragma unroll 16
        for (unsigned int i = 0u; i < 16u; ++i) {
            if (i < n_it) {
                unsigned int kk = ks + i * 8u;
                st[i] *= g_t;
                kv_acc += st[i] * k_sm[kk];
            }
        }
        part[ks * 16u + vi_local] = kv_acc;
        __syncthreads();

        float kv_total = 0.0f;
        #pragma unroll 8
        for (unsigned int j = 0u; j < 8u; ++j) kv_total += part[j * 16u + vi_local];
        float delta = (v_t - kv_total) * beta_t;
        __syncthreads();

        float out_acc = 0.0f;
        unsigned long long snap_base = ((unsigned long long)t * num_v + vh) * hk * hv + vi;
        #pragma unroll 16
        for (unsigned int i = 0u; i < 16u; ++i) {
            if (i < n_it) {
                unsigned int kk = ks + i * 8u;
                st[i] += k_sm[kk] * delta;
                out_acc += st[i] * q_sm[kk];
                if (t + 1u < s_steps) {
                    snap_ssm[snap_base + (unsigned long long)kk * hv] = st[i];
                }
            }
        }
        part[ks * 16u + vi_local] = out_acc;
        __syncthreads();

        if (ks == 0u) {
            float out_total = 0.0f;
            #pragma unroll 8
            for (unsigned int j = 0u; j < 8u; ++j) out_total += part[j * 16u + vi_local];
            core_out[((size_t)t * num_v + vh) * hv + vi] = out_total;
        }
        __syncthreads();
    }

    #pragma unroll 16
    for (unsigned int i = 0u; i < 16u; ++i) {
        if (i < n_it) {
            unsigned int kk = ks + i * 8u;
            state[head_base + (unsigned long long)kk * hv] = st[i];
        }
    }
}

template <typename T>
__device__ __forceinline__ void gdn_verify_norm_impl(
    const float* __restrict__ core_in,
    const T*     __restrict__ all_in,
    const T*     __restrict__ weight_in,
    T*           __restrict__ out_buf,
    float eps,
    unsigned int s_steps,
    unsigned int num_v,
    unsigned int hv,
    unsigned int conv_dim,
    unsigned int all_stride,
    unsigned int gate_mode
) {
    unsigned int vh = blockIdx.x;
    unsigned int t = blockIdx.y;
    unsigned int d = threadIdx.x;
    if (vh >= num_v || t >= s_steps || d >= hv) return;
    extern __shared__ float red[];
    float xv = core_in[((size_t)t * num_v + vh) * hv + d];
    red[d] = xv * xv;
    __syncthreads();
    for (unsigned int st = hv / 2u; st > 0u; st >>= 1) {
        if (d < st) red[d] += red[d + st];
        __syncthreads();
    }
    float inv = rsqrtf(red[0] / (float)hv + eps);
    float w = gdn_ld(weight_in + d);
    float gz = gdn_ld(all_in + (size_t)t * all_stride + conv_dim + (size_t)vh * hv + d);
    float sig = 1.0f / (1.0f + __expf(-gz));
    float act = gate_mode ? sig : gz * sig;
    out_buf[((size_t)t * num_v + vh) * hv + d] = gdn_st(all_in, w * xv * inv * act);
}

extern "C" __global__ void gdn_verify_norm_f16(
    const float* __restrict__ core_in, const __half* __restrict__ all_in,
    const __half* __restrict__ weight_in, __half* __restrict__ out_buf,
    float eps, unsigned int s_steps, unsigned int num_v, unsigned int hv,
    unsigned int conv_dim, unsigned int all_stride, unsigned int gate_mode
) {
    gdn_verify_norm_impl<__half>(core_in, all_in, weight_in, out_buf,
        eps, s_steps, num_v, hv, conv_dim, all_stride, gate_mode);
}

extern "C" __global__ void gdn_verify_norm_bf16(
    const float* __restrict__ core_in, const __nv_bfloat16* __restrict__ all_in,
    const __nv_bfloat16* __restrict__ weight_in, __nv_bfloat16* __restrict__ out_buf,
    float eps, unsigned int s_steps, unsigned int num_v, unsigned int hv,
    unsigned int conv_dim, unsigned int all_stride, unsigned int gate_mode
) {
    gdn_verify_norm_impl<__nv_bfloat16>(core_in, all_in, weight_in, out_buf,
        eps, s_steps, num_v, hv, conv_dim, all_stride, gate_mode);
}
