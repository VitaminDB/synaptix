extern "C" __global__ void ling32_conv1d_silu(Hy4Args args) {
    const unsigned c = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned T = args.u[0], C = args.u[1];
    if (c >= C) return;
    const __nv_bfloat16* X = (const __nv_bfloat16*)args.a[0];
    const __nv_bfloat16* W = (const __nv_bfloat16*)args.a[1] + (size_t)c * 4ull;
    __nv_bfloat16* S = (__nv_bfloat16*)args.a[2] + (size_t)c * 3ull;
    __nv_bfloat16* O = (__nv_bfloat16*)args.a[3];

    const float w0 = __bfloat162float(W[0]);
    const float w1 = __bfloat162float(W[1]);
    const float w2 = __bfloat162float(W[2]);
    const float w3 = __bfloat162float(W[3]);
    float s0 = __bfloat162float(S[0]);
    float s1 = __bfloat162float(S[1]);
    float s2 = __bfloat162float(S[2]);

    for (unsigned t = 0; t < T; ++t) {
        const float xt = __bfloat162float(X[(size_t)t * C + c]);
        const float v = w0 * s0 + w1 * s1 + w2 * s2 + w3 * xt;
        const float y = v / (1.0f + expf(-v));
        O[(size_t)t * C + c] = __float2bfloat16(y);
        s0 = s1;
        s1 = s2;
        s2 = xt;
    }
    S[0] = __float2bfloat16(s0);
    S[1] = __float2bfloat16(s1);
    S[2] = __float2bfloat16(s2);
}

extern "C" __global__ void ling32_conv1d_silu_prefill(Hy4Args args) {
    const unsigned c = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned T = args.u[0], C = args.u[1];
    if (c >= C) return;
    const unsigned t0 = blockIdx.y * 32u;
    const unsigned t1 = min(T, t0 + 32u);
    const __nv_bfloat16* X = (const __nv_bfloat16*)args.a[0];
    const __nv_bfloat16* W = (const __nv_bfloat16*)args.a[1] + (size_t)c * 4ull;
    const __nv_bfloat16* S = (const __nv_bfloat16*)args.a[2] + (size_t)c * 3ull;
    __nv_bfloat16* O = (__nv_bfloat16*)args.a[3];

    const float w0 = __bfloat162float(W[0]);
    const float w1 = __bfloat162float(W[1]);
    const float w2 = __bfloat162float(W[2]);
    const float w3 = __bfloat162float(W[3]);
    auto get_x = [&](int idx) -> float {
        if (idx < 0) return __bfloat162float(S[3 + idx]);
        return __bfloat162float(X[(size_t)idx * C + c]);
    };
    float s0 = get_x((int)t0 - 3);
    float s1 = get_x((int)t0 - 2);
    float s2 = get_x((int)t0 - 1);
    for (unsigned t = t0; t < t1; ++t) {
        const float xt = __bfloat162float(X[(size_t)t * C + c]);
        const float v = w0 * s0 + w1 * s1 + w2 * s2 + w3 * xt;
        O[(size_t)t * C + c] = __float2bfloat16(v / (1.0f + expf(-v)));
        s0 = s1;
        s1 = s2;
        s2 = xt;
    }
}

extern "C" __global__ void ling32_conv1d_state_put(Hy4Args args) {
    const unsigned c = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned T = args.u[0], C = args.u[1];
    if (c >= C) return;
    const __nv_bfloat16* X = (const __nv_bfloat16*)args.a[0];
    __nv_bfloat16* S = (__nv_bfloat16*)args.a[1] + (size_t)c * 3ull;
    const __nv_bfloat16 old1 = S[1], old2 = S[2];
    if (T >= 3u) {
        S[0] = X[(size_t)(T - 3u) * C + c];
        S[1] = X[(size_t)(T - 2u) * C + c];
        S[2] = X[(size_t)(T - 1u) * C + c];
    } else if (T == 2u) {
        S[0] = old2;
        S[1] = X[c];
        S[2] = X[(size_t)C + c];
    } else if (T == 1u) {
        S[0] = old1;
        S[1] = old2;
        S[2] = X[c];
    }
}

extern "C" __global__ void ling32_kda_step(Hy4Args args) {
    __shared__ float sq[128];
    __shared__ float sk[128];
    __shared__ float sdec[128];

    const unsigned j = blockIdx.x * 32u + threadIdx.x;
    const unsigned h = blockIdx.y;
    const unsigned lane = threadIdx.x;
    const unsigned T = args.u[0], H = args.u[1];
    const float lower_bound = args.f[0];
    const float q_scale = args.f[1];

    const __nv_bfloat16* Q = (const __nv_bfloat16*)args.a[0];
    const __nv_bfloat16* K = (const __nv_bfloat16*)args.a[1];
    const __nv_bfloat16* V = (const __nv_bfloat16*)args.a[2];
    const __nv_bfloat16* G = (const __nv_bfloat16*)args.a[3];
    const __nv_bfloat16* B = (const __nv_bfloat16*)args.a[4];
    const float a_exp = expf(((const float*)args.a[5])[h]);
    const float* dt_bias = (const float*)args.a[6] + (size_t)h * 128ull;
    float* S_glob = (float*)args.a[7] + (size_t)h * 128ull * 128ull;
    __nv_bfloat16* O = (__nv_bfloat16*)args.a[8];

    float sr[128];
    #pragma unroll
    for (int i = 0; i < 128; ++i) {
        sr[i] = S_glob[(size_t)i * 128ull + j];
    }

    for (unsigned t = 0; t < T; ++t) {
        const size_t base = ((size_t)t * H + h) * 128ull;

        float qn = 0.0f, kn = 0.0f;
        float qv[4], kv[4];
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            const unsigned idx = m * 32u + lane;
            qv[m] = __bfloat162float(Q[base + idx]);
            kv[m] = __bfloat162float(K[base + idx]);
            qn += qv[m] * qv[m];
            kn += kv[m] * kv[m];
        }
        qn = rsqrtf(warp_sum(qn) + 1e-6f) * q_scale;
        kn = rsqrtf(warp_sum(kn) + 1e-6f);
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            const unsigned idx = m * 32u + lane;
            sq[idx] = qv[m] * qn;
            sk[idx] = kv[m] * kn;
            const float gi = __bfloat162float(G[base + idx]) + dt_bias[idx];
            const float g_log = lower_bound / (1.0f + expf(-a_exp * gi));
            sdec[idx] = expf(g_log);
        }
        __syncwarp();

        const float beta = 1.0f / (1.0f + expf(-__bfloat162float(B[(size_t)t * H + h])));
        const float vj = __bfloat162float(V[base + j]);

        float v_hat = 0.0f;
        #pragma unroll
        for (int i = 0; i < 128; ++i) {
            sr[i] *= sdec[i];
            v_hat += sk[i] * sr[i];
        }
        const float delta = beta * (vj - v_hat);
        float oj = 0.0f;
        #pragma unroll
        for (int i = 0; i < 128; ++i) {
            sr[i] += sk[i] * delta;
            oj += sq[i] * sr[i];
        }
        O[base + j] = __float2bfloat16(oj);
        __syncwarp();
    }

    #pragma unroll
    for (int i = 0; i < 128; ++i) {
        S_glob[(size_t)i * 128ull + j] = sr[i];
    }
}

extern "C" __global__ void ling32_rmsnorm_gated_sigmoid(Hy4Args args) {
    __shared__ float sw[4];
    const unsigned t = blockIdx.x, h = blockIdx.y;
    const unsigned H = args.u[1];
    const unsigned d = threadIdx.x;
    const unsigned wid = d >> 5;
    const unsigned lane = d & 31u;
    const size_t idx = ((size_t)t * H + h) * 128ull + d;

    const float ov = __bfloat162float(((const __nv_bfloat16*)args.a[0])[idx]);
    const float gv = __bfloat162float(((const __nv_bfloat16*)args.a[1])[idx]);
    const float wv = ((const float*)args.a[2])[d];

    float ss = warp_sum(ov * ov);
    if (lane == 0) sw[wid] = ss;
    __syncthreads();
    const float inv = rsqrtf((sw[0] + sw[1] + sw[2] + sw[3]) * (1.0f / 128.0f) + args.f[0]);
    const float sig = 1.0f / (1.0f + expf(-gv));
    ((__nv_bfloat16*)args.a[3])[idx] = __float2bfloat16(ov * inv * wv * sig);
}

extern "C" __global__ void ling32_mla_rope_interleave(Hy4Args args) {
    const unsigned t = blockIdx.x;
    const unsigned h = blockIdx.y * 8u + (threadIdx.x >> 5);
    const unsigned i = threadIdx.x & 31u;
    const unsigned H = args.u[1], stride = args.u[2], col_off = args.u[3];
    if (h >= H) return;
    const int p = ((const int*)args.a[3])[t];
    const int ap = p < 0 ? -p : p;
    const float c = ((const float*)args.a[1])[(size_t)ap * 32ull + i];
    float s = ((const float*)args.a[2])[(size_t)ap * 32ull + i];
    if (p < 0) s = -s;
    __nv_bfloat16* row = (__nv_bfloat16*)args.a[0] + ((size_t)t * H + h) * stride + col_off;
    const float x0 = __bfloat162float(row[2u * i]);
    const float x1 = __bfloat162float(row[2u * i + 1u]);
    row[2u * i]      = __float2bfloat16(x0 * c - x1 * s);
    row[2u * i + 1u] = __float2bfloat16(x1 * c + x0 * s);
}

extern "C" __global__ void ling32_mla_mrope_interleave(Hy4Args args) {
    const unsigned t = blockIdx.x;
    const unsigned h = blockIdx.y * 8u + (threadIdx.x >> 5);
    const unsigned i = threadIdx.x & 31u;
    const unsigned T = args.u[0], H = args.u[1], stride = args.u[2], col_off = args.u[3], hw_dim = args.u[4];
    if (h >= H) return;
    const unsigned row_idx = (i < hw_dim) ? ((i & 1u) == 0u ? 1u : 2u) : 0u;
    const int p = ((const int*)args.a[3])[(size_t)row_idx * T + t];
    const int ap = p < 0 ? -p : p;
    const float c = ((const float*)args.a[1])[(size_t)ap * 32ull + i];
    float s = ((const float*)args.a[2])[(size_t)ap * 32ull + i];
    if (p < 0) s = -s;
    __nv_bfloat16* row = (__nv_bfloat16*)args.a[0] + ((size_t)t * H + h) * stride + col_off;
    const float x0 = __bfloat162float(row[2u * i]);
    const float x1 = __bfloat162float(row[2u * i + 1u]);
    row[2u * i]      = __float2bfloat16(x0 * c - x1 * s);
    row[2u * i + 1u] = __float2bfloat16(x1 * c + x0 * s);
}

extern "C" __global__ void ling32_splice_rows_bf16(Hy4Args args) {
    const unsigned n = blockIdx.x;
    const unsigned d = blockIdx.y * 256u + threadIdx.x;
    const unsigned H = args.u[1];
    if (d >= H) return;
    const unsigned row = ((const unsigned*)args.a[2])[n];
    ((__nv_bfloat16*)args.a[0])[(size_t)row * H + d] = ((const __nv_bfloat16*)args.a[1])[(size_t)n * H + d];
}

extern "C" __global__ void ling32_mla_kv_put(Hy4Args args) {
    const unsigned t = blockIdx.x;
    const unsigned CAP = args.u[1];
    const int p = ((const int*)args.a[3])[t];
    const unsigned slot = (unsigned)p % CAP;
    const __nv_bfloat16* ckv = (const __nv_bfloat16*)args.a[0] + (size_t)t * 512ull;
    const __nv_bfloat16* raw = (const __nv_bfloat16*)args.a[1] + (size_t)t * 576ull;
    __nv_bfloat16* dst = (__nv_bfloat16*)args.a[2] + (size_t)slot * 576ull;
    for (unsigned d = threadIdx.x; d < 576u; d += blockDim.x) {
        dst[d] = (d < 512u) ? ckv[d] : raw[d];
    }
}

extern "C" __global__ void ling32_mla_head_gate(Hy4Args args) {
    const unsigned t = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const unsigned NH = args.u[1];
    const float g = __bfloat162float(((const __nv_bfloat16*)args.a[1])[(size_t)t * NH + h]);
    const float sig = 1.0f / (1.0f + expf(-g));
    __nv_bfloat16* p = (__nv_bfloat16*)args.a[0] + ((size_t)t * NH + h) * 128ull + d;
    *p = __float2bfloat16(__bfloat162float(*p) * sig);
}

extern "C" __global__ void ling32_router_group_topk(Hy4Args args) {
    __shared__ float s_raw[512];
    __shared__ float s_bias[512];
    __shared__ float s_grp[16];
    __shared__ int s_gmask[16];
    __shared__ float s_wmax[8];
    __shared__ unsigned s_widx[8];
    __shared__ unsigned s_chosen[16];
    __shared__ float s_craw[16];

    const unsigned t = blockIdx.x;
    const unsigned tid = threadIdx.x;
    const unsigned warp = tid >> 5;
    const unsigned lane = tid & 31u;
    const unsigned E = args.u[1];
    const unsigned NG = args.u[2], TG = args.u[3], K = args.u[4];
    const unsigned GSIZE = E / NG;
    const float rscale = args.f[0];

    const float* lg = (const float*)args.a[0] + (size_t)t * E;
    const float* eb = (const float*)args.a[1];

    for (unsigned e = tid; e < E; e += 256u) {
        const float sc = 1.0f / (1.0f + expf(-lg[e]));
        s_raw[e] = sc;
        s_bias[e] = sc + eb[e];
    }
    __syncthreads();

    for (unsigned g = warp; g < NG; g += 8u) {
        const unsigned base = g * GSIZE;
        float b1 = -INFINITY, b2 = -INFINITY;
        for (unsigned i = lane; i < GSIZE; i += 32u) {
            const float v = s_bias[base + i];
            if (v > b1) { b2 = b1; b1 = v; }
            else if (v > b2) { b2 = v; }
        }

        for (int off = 16; off > 0; off >>= 1) {
            const float o1 = __shfl_down_sync(0xffffffffu, b1, off);
            const float o2 = __shfl_down_sync(0xffffffffu, b2, off);
            if (o1 > b1) {
                b2 = fmaxf(b1, o2);
                b1 = o1;
            } else if (o1 > b2) {
                b2 = o1;
            }
        }
        if (lane == 0) {
            s_grp[g] = b1 + b2;
            s_gmask[g] = 0;
        }
    }
    __syncthreads();

    if (tid == 0) {
        for (unsigned pick = 0; pick < TG; ++pick) {
            float best = -INFINITY;
            int bi = 0;
            for (unsigned g = 0; g < NG; ++g) {
                if (!s_gmask[g] && s_grp[g] > best) { best = s_grp[g]; bi = (int)g; }
            }
            s_gmask[bi] = 1;
        }
    }
    __syncthreads();

    for (unsigned e = tid; e < E; e += 256u) {
        const unsigned g = e / GSIZE;
        if (!s_gmask[g]) s_bias[e] = -INFINITY;
    }
    __syncthreads();

    for (unsigned k = 0; k < K; ++k) {
        float best = -INFINITY;
        unsigned bi = E;
        for (unsigned e = tid; e < E; e += 256u) {
            const float v = s_bias[e];
            if (v > best || (v == best && e < bi)) { best = v; bi = e; }
        }
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, best, off);
            const unsigned oi = __shfl_down_sync(0xffffffffu, bi, off);
            if (ov > best || (ov == best && oi < bi)) { best = ov; bi = oi; }
        }
        if (lane == 0) {
            s_wmax[warp] = best;
            s_widx[warp] = bi;
        }
        __syncthreads();
        if (tid == 0) {
            float gb = -INFINITY;
            unsigned gi = 0;
            for (unsigned w = 0; w < 8u; ++w) {
                const float v = s_wmax[w];
                const unsigned idx = s_widx[w];
                if (v > gb || (v == gb && idx < gi)) { gb = v; gi = idx; }
            }
            s_chosen[k] = gi;
            s_craw[k] = s_raw[gi];
            s_bias[gi] = -INFINITY;
        }
        __syncthreads();
    }

    if (tid == 0) {
        float sum = 0.0f;
        for (unsigned k = 0; k < K; ++k) sum += s_craw[k];
        const float inv = rscale / (sum + 1e-20f);
        unsigned* o_idx = (unsigned*)args.a[2] + (size_t)t * K;
        float* o_w = (float*)args.a[3] + (size_t)t * K;
        for (unsigned k = 0; k < K; ++k) {
            o_idx[k] = s_chosen[k];
            o_w[k] = s_craw[k] * inv;
        }
    }
}

extern "C" __global__ void ling32_mla_bmm_bf16(Hy4Args args) {
    __shared__ float sx[512];
    const unsigned h = blockIdx.x;
    const unsigned n_base = blockIdx.y * 4u;
    const unsigned t = blockIdx.z;
    const unsigned tid = threadIdx.x;
    const unsigned warp = tid >> 5;
    const unsigned lane = tid & 31u;
    const unsigned NH = args.u[1], N = args.u[2], K = args.u[3], in_stride = args.u[4];

    const __nv_bfloat16* x_row = (const __nv_bfloat16*)args.a[0]
        + ((size_t)t * NH + h) * (size_t)in_stride;
    for (unsigned k = tid; k < K; k += 128u) {
        sx[k] = __bfloat162float(x_row[k]);
    }
    __syncthreads();

    const unsigned n = n_base + warp;
    if (n >= N) return;
    const __nv_bfloat16* w_row = (const __nv_bfloat16*)args.a[1]
        + ((size_t)h * N + n) * (size_t)K;

    float acc = 0.0f;
    for (unsigned k = lane * 4u; k < K; k += 128u) {
        const uint2 v = *(const uint2*)(w_row + k);
        const __nv_bfloat16* b = (const __nv_bfloat16*)&v;
        acc += sx[k + 0] * __bfloat162float(b[0])
             + sx[k + 1] * __bfloat162float(b[1])
             + sx[k + 2] * __bfloat162float(b[2])
             + sx[k + 3] * __bfloat162float(b[3]);
    }
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) {
        ((__nv_bfloat16*)args.a[2])[((size_t)t * NH + h) * (size_t)N + n] = __float2bfloat16(acc);
    }
}

extern "C" __global__ void ling32_swiglu_alpha_limit(Hy4Args args) {
    const unsigned p = blockIdx.x;
    const unsigned d = blockIdx.y * blockDim.x + threadIdx.x;
    const unsigned I = args.u[1], is_bf16 = args.u[2];
    if (d >= I) return;
    const float limit = args.f[0];
    float alpha = 1.0f;
    if (args.a[1] && args.a[2]) {
        const unsigned e = ((const unsigned*)args.a[2])[p];
        alpha = ((const float*)args.a[1])[e];
    }
    const size_t base = (size_t)p * (size_t)(2u * I);
    float g, u;
    if (is_bf16) {
        const __nv_bfloat16* src = (const __nv_bfloat16*)args.a[0];
        g = __bfloat162float(src[base + d]) * alpha;
        u = __bfloat162float(src[base + I + d]) * alpha;
    } else {
        const __half* src = (const __half*)args.a[0];
        g = __half2float(src[base + d]) * alpha;
        u = __half2float(src[base + I + d]) * alpha;
    }
    g = g / (1.0f + expf(-g));
    if (limit > 0.0f) {
        g = fminf(g, limit);
        u = fmaxf(-limit, fminf(limit, u));
    }
    const float y = g * u;
    if (is_bf16) {
        ((__nv_bfloat16*)args.a[3])[(size_t)p * I + d] = __float2bfloat16(y);
    } else {
        ((__half*)args.a[3])[(size_t)p * I + d] = __float2half(y);
    }
}

extern "C" __global__ void ling32_weighted_sum_alpha(Hy4Args args) {
    const unsigned t = blockIdx.x;
    const unsigned d = blockIdx.y * blockDim.x + threadIdx.x;
    const unsigned K = args.u[1], H = args.u[2], is_bf16 = args.u[3];
    if (d >= H) return;
    const float* ad = (const float*)args.a[1];
    const unsigned* idx = (const unsigned*)args.a[2];
    const float* w = (const float*)args.a[3];
    float acc = 0.0f;
    if (is_bf16) {
        const __nv_bfloat16* dn = (const __nv_bfloat16*)args.a[0];
        for (unsigned s = 0; s < K; ++s) {
            const unsigned p = t * K + s;
            const unsigned e = idx[p];
            acc += __bfloat162float(dn[(size_t)p * H + d]) * (w[p] * ad[e]);
        }
    } else {
        const __half* dn = (const __half*)args.a[0];
        for (unsigned s = 0; s < K; ++s) {
            const unsigned p = t * K + s;
            const unsigned e = idx[p];
            acc += __half2float(dn[(size_t)p * H + d]) * (w[p] * ad[e]);
        }
    }
    ((__nv_bfloat16*)args.a[4])[(size_t)t * H + d] = __float2bfloat16(acc);
}

extern "C" __global__ void ling32_swiglu_pair_limit(Hy4Args args) {
    const unsigned p = blockIdx.x;
    const unsigned d = blockIdx.y * blockDim.x + threadIdx.x;
    const unsigned I = args.u[1];
    if (d >= I) return;
    const float limit = args.f[0];
    const size_t idx = (size_t)p * (size_t)I + d;
    float g = __bfloat162float(((const __nv_bfloat16*)args.a[0])[idx]);
    float u = __bfloat162float(((const __nv_bfloat16*)args.a[1])[idx]);
    g = g / (1.0f + expf(-g));
    if (limit > 0.0f) {
        g = fminf(g, limit);
        u = fmaxf(-limit, fminf(limit, u));
    }
    ((__nv_bfloat16*)args.a[2])[idx] = __float2bfloat16(g * u);
}

extern "C" __global__ void ling32_scatter_add_bf16_w(Hy4Args args) {
    const unsigned n = blockIdx.x;
    const unsigned d = blockIdx.y * blockDim.x + threadIdx.x;
    const unsigned H = args.u[1];
    if (d >= H) return;
    const unsigned tok = ((const unsigned*)args.a[3])[n];
    const float w = ((const float*)args.a[2])[n];
    const float v = __bfloat162float(((const __nv_bfloat16*)args.a[1])[(size_t)n * H + d]) * w;
    atomicAdd((float*)args.a[0] + (size_t)tok * H + d, v);
}
