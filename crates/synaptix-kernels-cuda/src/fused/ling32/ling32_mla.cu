extern "C" __global__ void ling32_mla_prefill(Hy4Args args) {
    __shared__ __nv_bfloat16 s_kv[32][576];
    __shared__ float s_S[32][32];
    __shared__ __nv_bfloat16 s_P[32][32];
    __shared__ float s_m[32];
    __shared__ float s_l[32];
    __shared__ float s_alpha[32];

    const unsigned t = blockIdx.x;
    const unsigned h_base = blockIdx.y * 32u;
    const unsigned NH = args.u[1], CAP = args.u[2];
    const unsigned tid = threadIdx.x;
    const unsigned warp = tid >> 5;
    const unsigned lane = tid & 31u;
    const unsigned w_m = warp >> 2;
    const unsigned w_o = warp & 3u;
    const unsigned gid = lane >> 2;
    const unsigned tid4 = lane & 3u;

    const int p = ((const int*)args.a[3])[t];
    const float scale = args.f[0];

    const __nv_bfloat16* QA = (const __nv_bfloat16*)args.a[0];
    const __nv_bfloat16* QR = (const __nv_bfloat16*)args.a[1];
    const __nv_bfloat16* KV = (const __nv_bfloat16*)args.a[2];

    if (tid < 32u) {
        s_m[tid] = -INFINITY;
        s_l[tid] = 0.0f;
        s_alpha[tid] = 0.0f;
    }

    float o_reg[16][4];
    #pragma unroll
    for (int n8 = 0; n8 < 16; ++n8) {
        o_reg[n8][0] = 0.0f; o_reg[n8][1] = 0.0f;
        o_reg[n8][2] = 0.0f; o_reg[n8][3] = 0.0f;
    }

    const unsigned h0 = h_base + w_m * 16u + gid;
    const unsigned h1 = h0 + 8u;
    const __nv_bfloat16* qa0_ptr = (h0 < NH) ? (QA + ((size_t)t * NH + h0) * 512ull) : nullptr;
    const __nv_bfloat16* qa1_ptr = (h1 < NH) ? (QA + ((size_t)t * NH + h1) * 512ull) : nullptr;
    const __nv_bfloat16* qr0_ptr = (h0 < NH) ? (QR + ((size_t)t * NH + h0) * 192ull + 128ull) : nullptr;
    const __nv_bfloat16* qr1_ptr = (h1 < NH) ? (QR + ((size_t)t * NH + h1) * 192ull + 128ull) : nullptr;

    __syncthreads();

    for (int jb = 0; jb <= p; jb += 32) {

        #pragma unroll
        for (unsigned idx = tid; idx < 32u * 72u; idx += 256u) {
            const unsigned r = idx / 72u;
            const unsigned c8 = (idx % 72u) * 8u;
            const int j = jb + (int)r;
            uint4 val;
            if (j <= p) {
                val = *(const uint4*)(KV + (size_t)((unsigned)j % CAP) * 576ull + c8);
            } else {
                val = make_uint4(0u, 0u, 0u, 0u);
            }
            *(uint4*)(&s_kv[r][c8]) = val;
        }
        __syncthreads();

        float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const unsigned kv_r = w_o * 8u + gid;
        const unsigned kc0 = tid4 * 2u;
        const unsigned kc1 = kc0 + 8u;
        #pragma unroll 4
        for (unsigned k = 0; k < 512u; k += 16u) {
            unsigned int a[4];
            a[0] = qa0_ptr ? *(const unsigned int*)(qa0_ptr + k + kc0) : 0u;
            a[1] = qa1_ptr ? *(const unsigned int*)(qa1_ptr + k + kc0) : 0u;
            a[2] = qa0_ptr ? *(const unsigned int*)(qa0_ptr + k + kc1) : 0u;
            a[3] = qa1_ptr ? *(const unsigned int*)(qa1_ptr + k + kc1) : 0u;
            const unsigned int b0 = *(const unsigned int*)(&s_kv[kv_r][k + kc0]);
            const unsigned int b1 = *(const unsigned int*)(&s_kv[kv_r][k + kc1]);
            mma_m16n8k16_bf16(s, a, b0, b1);
        }
        #pragma unroll
        for (unsigned k = 0; k < 64u; k += 16u) {
            unsigned int a[4];
            a[0] = qr0_ptr ? *(const unsigned int*)(qr0_ptr + k + kc0) : 0u;
            a[1] = qr1_ptr ? *(const unsigned int*)(qr1_ptr + k + kc0) : 0u;
            a[2] = qr0_ptr ? *(const unsigned int*)(qr0_ptr + k + kc1) : 0u;
            a[3] = qr1_ptr ? *(const unsigned int*)(qr1_ptr + k + kc1) : 0u;
            const unsigned int b0 = *(const unsigned int*)(&s_kv[kv_r][512u + k + kc0]);
            const unsigned int b1 = *(const unsigned int*)(&s_kv[kv_r][512u + k + kc1]);
            mma_m16n8k16_bf16(s, a, b0, b1);
        }

        const unsigned sc0 = w_o * 8u + tid4 * 2u;
        const unsigned sc1 = sc0 + 1u;
        const int j0 = jb + (int)sc0;
        const int j1 = jb + (int)sc1;
        const unsigned sr0 = w_m * 16u + gid;
        const unsigned sr1 = sr0 + 8u;
        s_S[sr0][sc0] = (j0 <= p) ? (s[0] * scale) : -INFINITY;
        s_S[sr0][sc1] = (j1 <= p) ? (s[1] * scale) : -INFINITY;
        s_S[sr1][sc0] = (j0 <= p) ? (s[2] * scale) : -INFINITY;
        s_S[sr1][sc1] = (j1 <= p) ? (s[3] * scale) : -INFINITY;
        __syncthreads();

        {
            const unsigned row = tid >> 3;
            const unsigned sub = tid & 7u;
            const unsigned c = sub * 4u;
            const float v0 = s_S[row][c + 0u];
            const float v1 = s_S[row][c + 1u];
            const float v2 = s_S[row][c + 2u];
            const float v3 = s_S[row][c + 3u];
            float rmax = fmaxf(fmaxf(v0, v1), fmaxf(v2, v3));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 4));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));

            const float m_old = s_m[row];
            const float m_new = fmaxf(m_old, rmax);
            const float alpha = (m_old == -INFINITY) ? 0.0f : expf(m_old - m_new);
            const float p0 = (v0 == -INFINITY) ? 0.0f : expf(v0 - m_new);
            const float p1 = (v1 == -INFINITY) ? 0.0f : expf(v1 - m_new);
            const float p2 = (v2 == -INFINITY) ? 0.0f : expf(v2 - m_new);
            const float p3 = (v3 == -INFINITY) ? 0.0f : expf(v3 - m_new);
            s_P[row][c + 0u] = __float2bfloat16(p0);
            s_P[row][c + 1u] = __float2bfloat16(p1);
            s_P[row][c + 2u] = __float2bfloat16(p2);
            s_P[row][c + 3u] = __float2bfloat16(p3);

            float rsum = p0 + p1 + p2 + p3;
            rsum += __shfl_xor_sync(0xffffffffu, rsum, 4);
            rsum += __shfl_xor_sync(0xffffffffu, rsum, 2);
            rsum += __shfl_xor_sync(0xffffffffu, rsum, 1);
            if (sub == 0u) {
                s_l[row] = s_l[row] * alpha + rsum;
                s_m[row] = m_new;
                s_alpha[row] = alpha;
            }
        }
        __syncthreads();

        const float a0 = s_alpha[sr0];
        const float a1 = s_alpha[sr1];
        #pragma unroll
        for (int n8 = 0; n8 < 16; ++n8) {
            o_reg[n8][0] *= a0; o_reg[n8][1] *= a0;
            o_reg[n8][2] *= a1; o_reg[n8][3] *= a1;
        }

        unsigned int p_frag[2][4];
        #pragma unroll
        for (int k16 = 0; k16 < 2; ++k16) {
            const unsigned pk = (unsigned)k16 * 16u;
            p_frag[k16][0] = *(const unsigned int*)(&s_P[sr0][pk + kc0]);
            p_frag[k16][1] = *(const unsigned int*)(&s_P[sr1][pk + kc0]);
            p_frag[k16][2] = *(const unsigned int*)(&s_P[sr0][pk + kc1]);
            p_frag[k16][3] = *(const unsigned int*)(&s_P[sr1][pk + kc1]);
        }

        #pragma unroll
        for (int n8 = 0; n8 < 16; ++n8) {
            const unsigned vc = w_o * 128u + (unsigned)n8 * 8u + gid;
            #pragma unroll
            for (int k16 = 0; k16 < 2; ++k16) {
                const unsigned kr = (unsigned)k16 * 16u + tid4 * 2u;
                const unsigned int b0 = pack_bf16_pair(s_kv[kr][vc], s_kv[kr + 1u][vc]);
                const unsigned int b1 = pack_bf16_pair(s_kv[kr + 8u][vc], s_kv[kr + 9u][vc]);
                mma_m16n8k16_bf16(o_reg[n8], p_frag[k16], b0, b1);
            }
        }
        __syncthreads();
    }

    __nv_bfloat16* O = (__nv_bfloat16*)args.a[4];
    const unsigned sr0 = w_m * 16u + gid;
    const unsigned sr1 = sr0 + 8u;
    if (h0 < NH) {
        const float inv0 = (s_l[sr0] > 0.0f) ? (1.0f / s_l[sr0]) : 0.0f;
        __nv_bfloat16* o0 = O + ((size_t)t * NH + h0) * 512ull;
        #pragma unroll
        for (int n8 = 0; n8 < 16; ++n8) {
            const unsigned c = w_o * 128u + (unsigned)n8 * 8u + tid4 * 2u;
            *(unsigned int*)(o0 + c) = pack_bf162(o_reg[n8][0] * inv0, o_reg[n8][1] * inv0);
        }
    }
    if (h1 < NH) {
        const float inv1 = (s_l[sr1] > 0.0f) ? (1.0f / s_l[sr1]) : 0.0f;
        __nv_bfloat16* o1 = O + ((size_t)t * NH + h1) * 512ull;
        #pragma unroll
        for (int n8 = 0; n8 < 16; ++n8) {
            const unsigned c = w_o * 128u + (unsigned)n8 * 8u + tid4 * 2u;
            *(unsigned int*)(o1 + c) = pack_bf162(o_reg[n8][2] * inv1, o_reg[n8][3] * inv1);
        }
    }
}

extern "C" __global__ void ling32_mla_splitk(Hy4Args args) {
    __shared__ __nv_bfloat16 s_kv[32][576];
    __shared__ float s_S[32][32];
    __shared__ __nv_bfloat16 s_P[32][32];
    __shared__ float s_m[32];
    __shared__ float s_l[32];
    __shared__ float s_alpha[32];

    const unsigned sp = blockIdx.x;
    const unsigned h_base = blockIdx.y * 32u;
    const unsigned S = args.u[0], NH = args.u[1], CAP = args.u[2];
    const unsigned tid = threadIdx.x;
    const unsigned warp = tid >> 5;
    const unsigned lane = tid & 31u;
    const unsigned w_m = warp >> 2;
    const unsigned w_o = warp & 3u;
    const unsigned gid = lane >> 2;
    const unsigned tid4 = lane & 3u;

    const int p = ((const int*)args.a[3])[0];
    const int total = p + 1;
    const int chunk = (total + (int)S - 1) / (int)S;
    const int lo = (int)sp * chunk;
    const int hi = min(total, lo + chunk);
    const float scale = args.f[0];

    const __nv_bfloat16* QA = (const __nv_bfloat16*)args.a[0];
    const __nv_bfloat16* QR = (const __nv_bfloat16*)args.a[1];
    const __nv_bfloat16* KV = (const __nv_bfloat16*)args.a[2];

    if (tid < 32u) {
        s_m[tid] = -INFINITY;
        s_l[tid] = 0.0f;
        s_alpha[tid] = 0.0f;
    }

    float o_reg[16][4];
    #pragma unroll
    for (int n8 = 0; n8 < 16; ++n8) {
        o_reg[n8][0] = 0.0f; o_reg[n8][1] = 0.0f;
        o_reg[n8][2] = 0.0f; o_reg[n8][3] = 0.0f;
    }

    const unsigned h0 = h_base + w_m * 16u + gid;
    const unsigned h1 = h0 + 8u;
    const __nv_bfloat16* qa0_ptr = (h0 < NH) ? (QA + (size_t)h0 * 512ull) : nullptr;
    const __nv_bfloat16* qa1_ptr = (h1 < NH) ? (QA + (size_t)h1 * 512ull) : nullptr;
    const __nv_bfloat16* qr0_ptr = (h0 < NH) ? (QR + (size_t)h0 * 192ull + 128ull) : nullptr;
    const __nv_bfloat16* qr1_ptr = (h1 < NH) ? (QR + (size_t)h1 * 192ull + 128ull) : nullptr;

    __syncthreads();

    for (int jb = lo; jb < hi; jb += 32) {

        #pragma unroll
        for (unsigned idx = tid; idx < 32u * 72u; idx += 256u) {
            const unsigned r = idx / 72u;
            const unsigned c8 = (idx % 72u) * 8u;
            const int j = jb + (int)r;
            uint4 val;
            if (j < hi) {
                val = *(const uint4*)(KV + (size_t)((unsigned)j % CAP) * 576ull + c8);
            } else {
                val = make_uint4(0u, 0u, 0u, 0u);
            }
            *(uint4*)(&s_kv[r][c8]) = val;
        }
        __syncthreads();

        float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const unsigned kv_r = w_o * 8u + gid;
        const unsigned kc0 = tid4 * 2u;
        const unsigned kc1 = kc0 + 8u;
        #pragma unroll 4
        for (unsigned k = 0; k < 512u; k += 16u) {
            unsigned int a[4];
            a[0] = qa0_ptr ? *(const unsigned int*)(qa0_ptr + k + kc0) : 0u;
            a[1] = qa1_ptr ? *(const unsigned int*)(qa1_ptr + k + kc0) : 0u;
            a[2] = qa0_ptr ? *(const unsigned int*)(qa0_ptr + k + kc1) : 0u;
            a[3] = qa1_ptr ? *(const unsigned int*)(qa1_ptr + k + kc1) : 0u;
            const unsigned int b0 = *(const unsigned int*)(&s_kv[kv_r][k + kc0]);
            const unsigned int b1 = *(const unsigned int*)(&s_kv[kv_r][k + kc1]);
            mma_m16n8k16_bf16(s, a, b0, b1);
        }
        #pragma unroll
        for (unsigned k = 0; k < 64u; k += 16u) {
            unsigned int a[4];
            a[0] = qr0_ptr ? *(const unsigned int*)(qr0_ptr + k + kc0) : 0u;
            a[1] = qr1_ptr ? *(const unsigned int*)(qr1_ptr + k + kc0) : 0u;
            a[2] = qr0_ptr ? *(const unsigned int*)(qr0_ptr + k + kc1) : 0u;
            a[3] = qr1_ptr ? *(const unsigned int*)(qr1_ptr + k + kc1) : 0u;
            const unsigned int b0 = *(const unsigned int*)(&s_kv[kv_r][512u + k + kc0]);
            const unsigned int b1 = *(const unsigned int*)(&s_kv[kv_r][512u + k + kc1]);
            mma_m16n8k16_bf16(s, a, b0, b1);
        }

        const unsigned sc0 = w_o * 8u + tid4 * 2u;
        const unsigned sc1 = sc0 + 1u;
        const int j0 = jb + (int)sc0;
        const int j1 = jb + (int)sc1;
        const unsigned sr0 = w_m * 16u + gid;
        const unsigned sr1 = sr0 + 8u;
        s_S[sr0][sc0] = (j0 < hi) ? (s[0] * scale) : -INFINITY;
        s_S[sr0][sc1] = (j1 < hi) ? (s[1] * scale) : -INFINITY;
        s_S[sr1][sc0] = (j0 < hi) ? (s[2] * scale) : -INFINITY;
        s_S[sr1][sc1] = (j1 < hi) ? (s[3] * scale) : -INFINITY;
        __syncthreads();

        {
            const unsigned row = tid >> 3;
            const unsigned sub = tid & 7u;
            const unsigned c = sub * 4u;
            const float v0 = s_S[row][c + 0u];
            const float v1 = s_S[row][c + 1u];
            const float v2 = s_S[row][c + 2u];
            const float v3 = s_S[row][c + 3u];
            float rmax = fmaxf(fmaxf(v0, v1), fmaxf(v2, v3));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 4));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));

            const float m_old = s_m[row];
            const float m_new = fmaxf(m_old, rmax);
            const float alpha = (m_old == -INFINITY) ? 0.0f : expf(m_old - m_new);
            const float p0 = (v0 == -INFINITY) ? 0.0f : expf(v0 - m_new);
            const float p1 = (v1 == -INFINITY) ? 0.0f : expf(v1 - m_new);
            const float p2 = (v2 == -INFINITY) ? 0.0f : expf(v2 - m_new);
            const float p3 = (v3 == -INFINITY) ? 0.0f : expf(v3 - m_new);
            s_P[row][c + 0u] = __float2bfloat16(p0);
            s_P[row][c + 1u] = __float2bfloat16(p1);
            s_P[row][c + 2u] = __float2bfloat16(p2);
            s_P[row][c + 3u] = __float2bfloat16(p3);

            float rsum = p0 + p1 + p2 + p3;
            rsum += __shfl_xor_sync(0xffffffffu, rsum, 4);
            rsum += __shfl_xor_sync(0xffffffffu, rsum, 2);
            rsum += __shfl_xor_sync(0xffffffffu, rsum, 1);
            if (sub == 0u) {
                s_l[row] = s_l[row] * alpha + rsum;
                s_m[row] = m_new;
                s_alpha[row] = alpha;
            }
        }
        __syncthreads();

        const float a0 = s_alpha[sr0];
        const float a1 = s_alpha[sr1];
        #pragma unroll
        for (int n8 = 0; n8 < 16; ++n8) {
            o_reg[n8][0] *= a0; o_reg[n8][1] *= a0;
            o_reg[n8][2] *= a1; o_reg[n8][3] *= a1;
        }

        unsigned int p_frag[2][4];
        #pragma unroll
        for (int k16 = 0; k16 < 2; ++k16) {
            const unsigned pk = (unsigned)k16 * 16u;
            p_frag[k16][0] = *(const unsigned int*)(&s_P[sr0][pk + kc0]);
            p_frag[k16][1] = *(const unsigned int*)(&s_P[sr1][pk + kc0]);
            p_frag[k16][2] = *(const unsigned int*)(&s_P[sr0][pk + kc1]);
            p_frag[k16][3] = *(const unsigned int*)(&s_P[sr1][pk + kc1]);
        }

        #pragma unroll
        for (int n8 = 0; n8 < 16; ++n8) {
            const unsigned vc = w_o * 128u + (unsigned)n8 * 8u + gid;
            #pragma unroll
            for (int k16 = 0; k16 < 2; ++k16) {
                const unsigned kr = (unsigned)k16 * 16u + tid4 * 2u;
                const unsigned int b0 = pack_bf16_pair(s_kv[kr][vc], s_kv[kr + 1u][vc]);
                const unsigned int b1 = pack_bf16_pair(s_kv[kr + 8u][vc], s_kv[kr + 9u][vc]);
                mma_m16n8k16_bf16(o_reg[n8], p_frag[k16], b0, b1);
            }
        }
        __syncthreads();
    }

    float* PM = (float*)args.a[4];
    float* PL = (float*)args.a[5];
    float* PO = (float*)args.a[6];
    if (tid < 32u) {
        const unsigned h = h_base + tid;
        if (h < NH) {
            const size_t hs = (size_t)h * S + sp;
            PM[hs] = s_m[tid];
            PL[hs] = s_l[tid];
        }
    }
    if (h0 < NH) {
        float* po0 = PO + ((size_t)h0 * S + sp) * 512ull;
        #pragma unroll
        for (int n8 = 0; n8 < 16; ++n8) {
            const unsigned c = w_o * 128u + (unsigned)n8 * 8u + tid4 * 2u;
            po0[c + 0u] = o_reg[n8][0];
            po0[c + 1u] = o_reg[n8][1];
        }
    }
    if (h1 < NH) {
        float* po1 = PO + ((size_t)h1 * S + sp) * 512ull;
        #pragma unroll
        for (int n8 = 0; n8 < 16; ++n8) {
            const unsigned c = w_o * 128u + (unsigned)n8 * 8u + tid4 * 2u;
            po1[c + 0u] = o_reg[n8][2];
            po1[c + 1u] = o_reg[n8][3];
        }
    }
}

extern "C" __global__ void ling32_mla_reduce(Hy4Args args) {
    const unsigned h = blockIdx.x;
    const unsigned tid = threadIdx.x;
    const unsigned S = args.u[0];
    const float* pm = (const float*)args.a[0] + (size_t)h * S;
    const float* pl = (const float*)args.a[1] + (size_t)h * S;
    const float* po = (const float*)args.a[2] + (size_t)h * S * 512ull;

    float mall = -INFINITY;
    for (unsigned s = 0; s < S; ++s) {
        if (pl[s] > 0.0f) mall = fmaxf(mall, pm[s]);
    }
    float lall = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    for (unsigned s = 0; s < S; ++s) {
        if (pl[s] > 0.0f) {
            const float sc = expf(pm[s] - mall);
            lall += pl[s] * sc;
            const float* src = po + (size_t)s * 512ull + tid * 4u;
            o0 += src[0] * sc;
            o1 += src[1] * sc;
            o2 += src[2] * sc;
            o3 += src[3] * sc;
        }
    }
    const float inv = (lall > 0.0f) ? (1.0f / lall) : 0.0f;
    __nv_bfloat16* out = (__nv_bfloat16*)args.a[3] + (size_t)h * 512ull + tid * 4u;
    out[0] = __float2bfloat16(o0 * inv);
    out[1] = __float2bfloat16(o1 * inv);
    out[2] = __float2bfloat16(o2 * inv);
    out[3] = __float2bfloat16(o3 * inv);
}
