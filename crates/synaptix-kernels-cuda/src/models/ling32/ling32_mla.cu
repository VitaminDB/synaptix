__device__ __forceinline__ unsigned int smem_u32(const void* ptr) {
    return (unsigned int)__cvta_generic_to_shared(ptr);
}

__device__ __forceinline__ void ldmatrix_x4(unsigned int dst[4], unsigned int addr) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
        : "=r"(dst[0]), "=r"(dst[1]), "=r"(dst[2]), "=r"(dst[3])
        : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x2(unsigned int& d0, unsigned int& d1, unsigned int addr) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
        : "=r"(d0), "=r"(d1)
        : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x2_trans(unsigned int& d0, unsigned int& d1, unsigned int addr) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];"
        : "=r"(d0), "=r"(d1)
        : "r"(addr));
}

extern "C" __global__ void ling32_mla_prefill(Hy4Args args) {
    __shared__ __nv_bfloat16 s_Q[64][200];
    __shared__ __nv_bfloat16 s_K[32][200];
    __shared__ __nv_bfloat16 s_V[32][136];
    __shared__ int s_pos[64];
    __shared__ int s_maxp[2];

    const unsigned t_base = blockIdx.x * 64u;
    const unsigned h = blockIdx.y;
    const unsigned T = args.u[0];
    const unsigned NH = args.u[1];
    const unsigned KV_LEN = args.u[2];
    const unsigned CAP = args.u[3];
    const unsigned jb_base = args.u[4];
    const unsigned is_first = args.u[5];
    const unsigned is_last = args.u[6];
    const float scale = args.f[0];

    const unsigned tid = threadIdx.x;
    const unsigned warp = tid >> 5;
    const unsigned lane = tid & 31u;
    const unsigned gid = lane >> 2;
    const unsigned tid4 = lane & 3u;

    const int* POS = (const int*)args.a[4];
    if (tid < 64u) {
        int pv = (t_base + tid < T) ? POS[t_base + tid] : -1;
        s_pos[tid] = pv;
        for (int off = 16; off > 0; off >>= 1) {
            int o = __shfl_xor_sync(0xffffffffu, pv, off);
            if (o > pv) pv = o;
        }
        if (lane == 0u) s_maxp[warp] = pv;
    }
    __syncthreads();

    const int max_p = (s_maxp[0] > s_maxp[1]) ? s_maxp[0] : s_maxp[1];
    float* O_ACC = (float*)args.a[5];
    float* M_ACC = (float*)args.a[6];
    float* L_ACC = (float*)args.a[7];
    __nv_bfloat16* O_OUT = (__nv_bfloat16*)args.a[8];

    if (max_p < (int)jb_base) {
        if (is_last && !is_first) {
            for (unsigned r = warp; r < 64u; r += 4u) {
                const unsigned t = t_base + r;
                if (t < T) {
                    const float lval = L_ACC[(size_t)t * NH + h];
                    const float inv = (lval > 0.0f) ? (1.0f / lval) : 0.0f;
                    const float* src = O_ACC + ((size_t)t * NH + h) * 128ull;
                    __nv_bfloat16* dst = O_OUT + ((size_t)t * NH + h) * 128ull;
                    #pragma unroll
                    for (unsigned c = lane * 2u; c < 128u; c += 64u) {
                        *(unsigned int*)(dst + c) = pack_bf162(src[c] * inv, src[c + 1u] * inv);
                    }
                }
            }
        }
        return;
    }

    const int kv_end_raw = max_p - (int)jb_base + 1;
    const int kv_end = (kv_end_raw < (int)KV_LEN) ? kv_end_raw : (int)KV_LEN;

    const __nv_bfloat16* Q = (const __nv_bfloat16*)args.a[0];
    const __nv_bfloat16* KN = (const __nv_bfloat16*)args.a[1];
    const __nv_bfloat16* V = (const __nv_bfloat16*)args.a[2];
    const __nv_bfloat16* KV_CACHE = (const __nv_bfloat16*)args.a[3];

    #pragma unroll
    for (unsigned idx = tid; idx < 64u * 24u; idx += 128u) {
        const unsigned r = idx / 24u;
        const unsigned c8 = (idx % 24u) * 8u;
        const unsigned t = t_base + r;
        *(uint4*)(&s_Q[r][c8]) = (t < T)
            ? *(const uint4*)(Q + ((size_t)t * NH + h) * 192ull + c8)
            : make_uint4(0u, 0u, 0u, 0u);
    }

    const unsigned qr0 = warp * 16u + gid;
    const unsigned qr1 = qr0 + 8u;
    const unsigned t0 = t_base + qr0;
    const unsigned t1 = t_base + qr1;
    const int p0 = s_pos[qr0];
    const int p1 = s_pos[qr1];

    float o_reg[16][4];
    float m0, m1, l0, l1;
    if (is_first) {
        m0 = -INFINITY; m1 = -INFINITY;
        l0 = 0.0f; l1 = 0.0f;
        #pragma unroll
        for (int n8 = 0; n8 < 16; ++n8) {
            o_reg[n8][0] = 0.0f; o_reg[n8][1] = 0.0f;
            o_reg[n8][2] = 0.0f; o_reg[n8][3] = 0.0f;
        }
    } else {
        m0 = (t0 < T) ? M_ACC[(size_t)t0 * NH + h] : -INFINITY;
        m1 = (t1 < T) ? M_ACC[(size_t)t1 * NH + h] : -INFINITY;
        l0 = (t0 < T) ? L_ACC[(size_t)t0 * NH + h] : 0.0f;
        l1 = (t1 < T) ? L_ACC[(size_t)t1 * NH + h] : 0.0f;
        const float* src0 = (t0 < T) ? (O_ACC + ((size_t)t0 * NH + h) * 128ull) : nullptr;
        const float* src1 = (t1 < T) ? (O_ACC + ((size_t)t1 * NH + h) * 128ull) : nullptr;
        #pragma unroll
        for (int n8 = 0; n8 < 16; ++n8) {
            const unsigned c = (unsigned)n8 * 8u + tid4 * 2u;
            if (src0) { o_reg[n8][0] = src0[c]; o_reg[n8][1] = src0[c + 1u]; }
            else { o_reg[n8][0] = 0.0f; o_reg[n8][1] = 0.0f; }
            if (src1) { o_reg[n8][2] = src1[c]; o_reg[n8][3] = src1[c + 1u]; }
            else { o_reg[n8][2] = 0.0f; o_reg[n8][3] = 0.0f; }
        }
    }

    const unsigned q_ld_row = warp * 16u + (lane & 15u);
    const unsigned q_ld_col_off = (lane >> 4) * 8u;
    const unsigned k_ld_row_off = lane & 7u;
    const unsigned k_ld_col_off = ((lane >> 3) & 1u) * 8u;
    const unsigned v_ld_row_off = lane & 15u;

    for (int j_off = 0; j_off < kv_end; j_off += 32) {
        #pragma unroll
        for (unsigned idx = tid; idx < 32u * 16u; idx += 128u) {
            const unsigned r = idx >> 4;
            const unsigned c8 = (idx & 15u) * 8u;
            const int j = j_off + (int)r;
            *(uint4*)(&s_K[r][c8]) = (j < kv_end)
                ? *(const uint4*)(KN + ((size_t)j * NH + h) * 128ull + c8)
                : make_uint4(0u, 0u, 0u, 0u);
        }
        #pragma unroll
        for (unsigned idx = tid; idx < 32u * 8u; idx += 128u) {
            const unsigned r = idx >> 3;
            const unsigned c8 = (idx & 7u) * 8u;
            const int j = j_off + (int)r;
            *(uint4*)(&s_K[r][128u + c8]) = (j < kv_end)
                ? *(const uint4*)(KV_CACHE + (size_t)((jb_base + (unsigned)j) % CAP) * 576ull + 512u + c8)
                : make_uint4(0u, 0u, 0u, 0u);
        }
        #pragma unroll
        for (unsigned idx = tid; idx < 32u * 16u; idx += 128u) {
            const unsigned r = idx >> 4;
            const unsigned c8 = (idx & 15u) * 8u;
            const int j = j_off + (int)r;
            *(uint4*)(&s_V[r][c8]) = (j < kv_end)
                ? *(const uint4*)(V + ((size_t)j * NH + h) * 128ull + c8)
                : make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        float s_reg[4][4];
        #pragma unroll
        for (int n8 = 0; n8 < 4; ++n8) {
            s_reg[n8][0] = 0.0f; s_reg[n8][1] = 0.0f;
            s_reg[n8][2] = 0.0f; s_reg[n8][3] = 0.0f;
        }

        #pragma unroll
        for (unsigned k = 0; k < 192u; k += 16u) {
            unsigned int a[4];
            ldmatrix_x4(a, smem_u32(&s_Q[q_ld_row][k + q_ld_col_off]));
            #pragma unroll
            for (int n8 = 0; n8 < 4; ++n8) {
                unsigned int b0, b1;
                ldmatrix_x2(b0, b1, smem_u32(&s_K[(unsigned)n8 * 8u + k_ld_row_off][k + k_ld_col_off]));
                mma_m16n8k16_bf16(s_reg[n8], a, b0, b1);
            }
        }

        const int j_abs_base = (int)jb_base + j_off;
        float rmax0 = -INFINITY;
        float rmax1 = -INFINITY;
        #pragma unroll
        for (int n8 = 0; n8 < 4; ++n8) {
            const int c0 = n8 * 8 + (int)(tid4 * 2u);
            const int c1 = c0 + 1;
            const int ja0 = j_abs_base + c0;
            const int ja1 = j_abs_base + c1;
            s_reg[n8][0] = (j_off + c0 < kv_end && ja0 <= p0) ? (s_reg[n8][0] * scale) : -INFINITY;
            s_reg[n8][1] = (j_off + c1 < kv_end && ja1 <= p0) ? (s_reg[n8][1] * scale) : -INFINITY;
            s_reg[n8][2] = (j_off + c0 < kv_end && ja0 <= p1) ? (s_reg[n8][2] * scale) : -INFINITY;
            s_reg[n8][3] = (j_off + c1 < kv_end && ja1 <= p1) ? (s_reg[n8][3] * scale) : -INFINITY;
            rmax0 = fmaxf(rmax0, fmaxf(s_reg[n8][0], s_reg[n8][1]));
            rmax1 = fmaxf(rmax1, fmaxf(s_reg[n8][2], s_reg[n8][3]));
        }
        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 1));
        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 2));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 1));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 2));

        const float m0_new = fmaxf(m0, rmax0);
        const float m1_new = fmaxf(m1, rmax1);
        const float alpha0 = (m0 == -INFINITY) ? 0.0f : __expf(m0 - m0_new);
        const float alpha1 = (m1 == -INFINITY) ? 0.0f : __expf(m1 - m1_new);
        #pragma unroll
        for (int n8 = 0; n8 < 16; ++n8) {
            o_reg[n8][0] *= alpha0; o_reg[n8][1] *= alpha0;
            o_reg[n8][2] *= alpha1; o_reg[n8][3] *= alpha1;
        }

        float rsum0 = 0.0f;
        float rsum1 = 0.0f;
        unsigned int p_frag[2][4];
        #pragma unroll
        for (int k16 = 0; k16 < 2; ++k16) {
            const int n0 = k16 * 2;
            const int n1 = n0 + 1;
            const float p00 = (s_reg[n0][0] == -INFINITY) ? 0.0f : __expf(s_reg[n0][0] - m0_new);
            const float p01 = (s_reg[n0][1] == -INFINITY) ? 0.0f : __expf(s_reg[n0][1] - m0_new);
            const float p10 = (s_reg[n0][2] == -INFINITY) ? 0.0f : __expf(s_reg[n0][2] - m1_new);
            const float p11 = (s_reg[n0][3] == -INFINITY) ? 0.0f : __expf(s_reg[n0][3] - m1_new);
            const float q00 = (s_reg[n1][0] == -INFINITY) ? 0.0f : __expf(s_reg[n1][0] - m0_new);
            const float q01 = (s_reg[n1][1] == -INFINITY) ? 0.0f : __expf(s_reg[n1][1] - m0_new);
            const float q10 = (s_reg[n1][2] == -INFINITY) ? 0.0f : __expf(s_reg[n1][2] - m1_new);
            const float q11 = (s_reg[n1][3] == -INFINITY) ? 0.0f : __expf(s_reg[n1][3] - m1_new);
            rsum0 += (p00 + p01) + (q00 + q01);
            rsum1 += (p10 + p11) + (q10 + q11);
            p_frag[k16][0] = pack_bf162(p00, p01);
            p_frag[k16][1] = pack_bf162(p10, p11);
            p_frag[k16][2] = pack_bf162(q00, q01);
            p_frag[k16][3] = pack_bf162(q10, q11);
        }
        rsum0 += __shfl_xor_sync(0xffffffffu, rsum0, 1);
        rsum0 += __shfl_xor_sync(0xffffffffu, rsum0, 2);
        rsum1 += __shfl_xor_sync(0xffffffffu, rsum1, 1);
        rsum1 += __shfl_xor_sync(0xffffffffu, rsum1, 2);
        l0 = l0 * alpha0 + rsum0;
        l1 = l1 * alpha1 + rsum1;
        m0 = m0_new;
        m1 = m1_new;

        #pragma unroll
        for (int n8 = 0; n8 < 16; ++n8) {
            #pragma unroll
            for (int k16 = 0; k16 < 2; ++k16) {
                unsigned int b0, b1;
                ldmatrix_x2_trans(b0, b1, smem_u32(&s_V[(unsigned)k16 * 16u + v_ld_row_off][(unsigned)n8 * 8u]));
                mma_m16n8k16_bf16(o_reg[n8], p_frag[k16], b0, b1);
            }
        }
        __syncthreads();
    }

    if (is_last) {
        if (t0 < T) {
            const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
            __nv_bfloat16* dst0 = O_OUT + ((size_t)t0 * NH + h) * 128ull;
            #pragma unroll
            for (int n8 = 0; n8 < 16; ++n8) {
                const unsigned c = (unsigned)n8 * 8u + tid4 * 2u;
                *(unsigned int*)(dst0 + c) = pack_bf162(o_reg[n8][0] * inv0, o_reg[n8][1] * inv0);
            }
        }
        if (t1 < T) {
            const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
            __nv_bfloat16* dst1 = O_OUT + ((size_t)t1 * NH + h) * 128ull;
            #pragma unroll
            for (int n8 = 0; n8 < 16; ++n8) {
                const unsigned c = (unsigned)n8 * 8u + tid4 * 2u;
                *(unsigned int*)(dst1 + c) = pack_bf162(o_reg[n8][2] * inv1, o_reg[n8][3] * inv1);
            }
        }
    } else {
        if (t0 < T) {
            if (tid4 == 0u) {
                M_ACC[(size_t)t0 * NH + h] = m0;
                L_ACC[(size_t)t0 * NH + h] = l0;
            }
            float* dst0 = O_ACC + ((size_t)t0 * NH + h) * 128ull;
            #pragma unroll
            for (int n8 = 0; n8 < 16; ++n8) {
                const unsigned c = (unsigned)n8 * 8u + tid4 * 2u;
                dst0[c] = o_reg[n8][0];
                dst0[c + 1u] = o_reg[n8][1];
            }
        }
        if (t1 < T) {
            if (tid4 == 0u) {
                M_ACC[(size_t)t1 * NH + h] = m1;
                L_ACC[(size_t)t1 * NH + h] = l1;
            }
            float* dst1 = O_ACC + ((size_t)t1 * NH + h) * 128ull;
            #pragma unroll
            for (int n8 = 0; n8 < 16; ++n8) {
                const unsigned c = (unsigned)n8 * 8u + tid4 * 2u;
                dst1[c] = o_reg[n8][2];
                dst1[c + 1u] = o_reg[n8][3];
            }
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
