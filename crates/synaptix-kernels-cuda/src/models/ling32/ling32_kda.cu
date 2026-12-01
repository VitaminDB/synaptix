extern "C" __global__ void ling32_kda_chunk_prep(Hy4Args args) {
    __shared__ float sw[4];
    const unsigned c = blockIdx.x;
    const unsigned h = blockIdx.y;
    const unsigned d = threadIdx.x;
    const unsigned wid = d >> 5;
    const unsigned lane = d & 31u;
    const unsigned T = args.u[0], H = args.u[1];
    const float lower_bound = args.f[0];
    const float q_scale = args.f[1];

    const unsigned t0 = c * 32u;
    const unsigned L = min(32u, T - t0);

    const __nv_bfloat16* Q = (const __nv_bfloat16*)args.a[0];
    const __nv_bfloat16* K = (const __nv_bfloat16*)args.a[1];
    const __nv_bfloat16* G = (const __nv_bfloat16*)args.a[2];
    const __nv_bfloat16* B = (const __nv_bfloat16*)args.a[3];
    const float a_exp = expf(((const float*)args.a[4])[h]);
    const float dt_b = ((const float*)args.a[5])[(size_t)h * 128ull + d];

    float* QN = (float*)args.a[6];
    float* KN = (float*)args.a[7];
    float* GC = (float*)args.a[8];
    float* BT = (float*)args.a[9];

    float g_acc = 0.0f;
    for (unsigned r = 0; r < L; ++r) {
        const unsigned t = t0 + r;
        const size_t in_idx = ((size_t)t * H + h) * 128ull + d;
        const size_t out_idx = ((size_t)h * T + t) * 128ull + d;

        const float qv = __bfloat162float(Q[in_idx]);
        const float kv = __bfloat162float(K[in_idx]);

        float qss = warp_sum(qv * qv);
        if (lane == 0) sw[wid] = qss;
        __syncthreads();
        const float qinv = rsqrtf(sw[0] + sw[1] + sw[2] + sw[3] + 1e-6f) * q_scale;
        __syncthreads();

        float kss = warp_sum(kv * kv);
        if (lane == 0) sw[wid] = kss;
        __syncthreads();
        const float kinv = rsqrtf(sw[0] + sw[1] + sw[2] + sw[3] + 1e-6f);
        __syncthreads();

        const float gi = __bfloat162float(G[in_idx]) + dt_b;
        const float g_log = lower_bound / (1.0f + expf(-a_exp * gi));
        g_acc += g_log;

        QN[out_idx] = qv * qinv;
        KN[out_idx] = kv * kinv;
        GC[out_idx] = g_acc;

        if (d == 0) {
            BT[(size_t)h * T + t] = 1.0f / (1.0f + expf(-__bfloat162float(B[(size_t)t * H + h])));
        }
    }
}

extern "C" __global__ void ling32_kda_chunk_wy(Hy4Args args) {
    __shared__ float s_k[32][128];
    __shared__ float s_gc[32][128];
    __shared__ float s_A[32][32];
    __shared__ float s_T[32][32];
    __shared__ float s_beta[32];

    const unsigned c = blockIdx.x;
    const unsigned h = blockIdx.y;
    const unsigned d = threadIdx.x;
    const unsigned wid = d >> 5;
    const unsigned lane = d & 31u;
    const unsigned T = args.u[0], H = args.u[1], n_chunks = args.u[2];

    const unsigned t0 = c * 32u;
    const unsigned L = min(32u, T - t0);

    const float* QN = (const float*)args.a[0];
    const float* KN = (const float*)args.a[1];
    const float* GC = (const float*)args.a[2];
    const float* BT = (const float*)args.a[3];
    const __nv_bfloat16* V = (const __nv_bfloat16*)args.a[4];

    __nv_bfloat16* W_out = (__nv_bfloat16*)args.a[5];
    __nv_bfloat16* U_out = (__nv_bfloat16*)args.a[6];
    __nv_bfloat16* QD_out = (__nv_bfloat16*)args.a[7];
    __nv_bfloat16* KE_out = (__nv_bfloat16*)args.a[8];
    __nv_bfloat16* QK_out = (__nv_bfloat16*)args.a[9];
    float* GE_out = (float*)args.a[10];

    for (unsigned r = 0; r < L; ++r) {
        const size_t idx = ((size_t)h * T + (t0 + r)) * 128ull + d;
        s_k[r][d] = KN[idx];
        s_gc[r][d] = GC[idx];
    }
    if (d < L) {
        s_beta[d] = BT[(size_t)h * T + (t0 + d)];
    }
    __syncthreads();

    for (unsigned idx = d; idx < 1024u; idx += 128u) {
        s_A[idx >> 5][idx & 31u] = 0.0f;
        s_T[idx >> 5][idx & 31u] = ((idx >> 5) == (idx & 31u)) ? 1.0f : 0.0f;
    }
    __syncthreads();

    for (unsigned r = 1; r < L; ++r) {
        const float br = s_beta[r];
        for (unsigned s = wid; s < r; s += 4u) {
            float acc = 0.0f;
            #pragma unroll
            for (unsigned m = 0; m < 4u; ++m) {
                const unsigned col = m * 32u + lane;
                acc += s_k[r][col] * expf(s_gc[r][col] - s_gc[s][col]) * s_k[s][col];
            }
            acc = warp_sum(acc);
            if (lane == 0) {
                s_A[r][s] = br * acc;
            }
        }
    }
    __syncthreads();

    for (unsigned r = 1; r < L; ++r) {
        if (d < r) {
            float acc = 0.0f;
            for (unsigned m = d; m < r; ++m) {
                acc += s_A[r][m] * s_T[m][d];
            }
            s_T[r][d] = -acc;
        }
        __syncthreads();
    }

    const float g_last = s_gc[L - 1u][d];
    GE_out[((size_t)h * n_chunks + c) * 128ull + d] = expf(g_last);

    float k_scaled[32];
    float v_scaled[32];
    for (unsigned s = 0; s < L; ++s) {
        const float bs = s_beta[s];
        k_scaled[s] = bs * s_k[s][d] * expf(s_gc[s][d]);
        v_scaled[s] = bs * __bfloat162float(V[((size_t)(t0 + s) * H + h) * 128ull + d]);
    }
    for (unsigned r = 0; r < L; ++r) {
        float wv = 0.0f, uv = 0.0f;
        for (unsigned s = 0; s <= r; ++s) {
            const float trs = s_T[r][s];
            wv += trs * k_scaled[s];
            uv += trs * v_scaled[s];
        }
        const size_t out_idx = ((size_t)h * T + (t0 + r)) * 128ull + d;
        W_out[out_idx] = __float2bfloat16(wv);
        U_out[out_idx] = __float2bfloat16(uv);
        const float qr = QN[out_idx];
        const float gr = s_gc[r][d];
        QD_out[out_idx] = __float2bfloat16(qr * expf(gr));
        KE_out[out_idx] = __float2bfloat16(s_k[r][d] * expf(g_last - gr));
    }

    __nv_bfloat16* qk_base = QK_out + ((size_t)h * n_chunks + c) * 1024ull;
    for (unsigned idx = d; idx < 1024u; idx += 128u) {
        qk_base[idx] = __float2bfloat16(0.0f);
    }
    __syncthreads();
    for (unsigned r = 0; r < L; ++r) {
        const float* qr_ptr = QN + ((size_t)h * T + (t0 + r)) * 128ull;
        for (unsigned s = wid; s <= r; s += 4u) {
            float acc = 0.0f;
            #pragma unroll
            for (unsigned m = 0; m < 4u; ++m) {
                const unsigned col = m * 32u + lane;
                acc += qr_ptr[col] * expf(s_gc[r][col] - s_gc[s][col]) * s_k[s][col];
            }
            acc = warp_sum(acc);
            if (lane == 0) {
                qk_base[r * 32u + s] = __float2bfloat16(acc);
            }
        }
    }
}

extern "C" __global__ void ling32_kda_chunk_state(Hy4Args args) {
    __shared__ __nv_bfloat16 s_S_bf16[128][32];
    __shared__ __nv_bfloat16 s_A[32][128];
    __shared__ __nv_bfloat16 s_Ucorr[32][32];
    __shared__ __nv_bfloat16 s_QK[32][32];
    __shared__ float s_O[32][32];

    const unsigned j_blk = blockIdx.x;
    const unsigned j0 = j_blk * 32u;
    const unsigned h = blockIdx.y;
    const unsigned tid = threadIdx.x;
    const unsigned warp = tid >> 5;
    const unsigned lane = tid & 31u;
    const unsigned gid = lane >> 2;
    const unsigned tid4 = lane & 3u;
    const unsigned w_m = warp >> 1;
    const unsigned w_n = warp & 1u;

    const unsigned T = args.u[0], H = args.u[1], n_chunks = args.u[2];
    const __nv_bfloat16* W_in = (const __nv_bfloat16*)args.a[0];
    const __nv_bfloat16* U_in = (const __nv_bfloat16*)args.a[1];
    const __nv_bfloat16* QD_in = (const __nv_bfloat16*)args.a[2];
    const __nv_bfloat16* KE_in = (const __nv_bfloat16*)args.a[3];
    const __nv_bfloat16* QK_in = (const __nv_bfloat16*)args.a[4];
    const float* GE_in = (const float*)args.a[5];
    float* S_glob = (float*)args.a[6] + (size_t)h * 128ull * 128ull;
    __nv_bfloat16* O_out = (__nv_bfloat16*)args.a[7];

    float s_reg[4][2][4];
    const unsigned sr_base = w_m * 64u;
    const unsigned sc_base = w_n * 16u;
    #pragma unroll
    for (int m4 = 0; m4 < 4; ++m4) {
        const unsigned r0 = sr_base + m4 * 16u + gid;
        const unsigned r1 = r0 + 8u;
        #pragma unroll
        for (int n2 = 0; n2 < 2; ++n2) {
            const unsigned c0 = sc_base + n2 * 8u + tid4 * 2u;
            s_reg[m4][n2][0] = S_glob[(size_t)r0 * 128ull + j0 + c0];
            s_reg[m4][n2][1] = S_glob[(size_t)r0 * 128ull + j0 + c0 + 1u];
            s_reg[m4][n2][2] = S_glob[(size_t)r1 * 128ull + j0 + c0];
            s_reg[m4][n2][3] = S_glob[(size_t)r1 * 128ull + j0 + c0 + 1u];
        }
    }

    for (unsigned c = 0; c < n_chunks; ++c) {
        const unsigned t0 = c * 32u;
        const unsigned L = min(32u, T - t0);

        #pragma unroll
        for (int m4 = 0; m4 < 4; ++m4) {
            const unsigned r0 = sr_base + m4 * 16u + gid;
            const unsigned r1 = r0 + 8u;
            #pragma unroll
            for (int n2 = 0; n2 < 2; ++n2) {
                const unsigned c0 = sc_base + n2 * 8u + tid4 * 2u;
                s_S_bf16[r0][c0]      = __float2bfloat16(s_reg[m4][n2][0]);
                s_S_bf16[r0][c0 + 1u] = __float2bfloat16(s_reg[m4][n2][1]);
                s_S_bf16[r1][c0]      = __float2bfloat16(s_reg[m4][n2][2]);
                s_S_bf16[r1][c0 + 1u] = __float2bfloat16(s_reg[m4][n2][3]);
            }
        }

        const __nv_bfloat16* w_base = W_in + ((size_t)h * T + t0) * 128ull;
        for (unsigned idx = tid; idx < 32u * 128u; idx += 128u) {
            const unsigned r = idx >> 7;
            const unsigned col = idx & 127u;
            s_A[r][col] = (r < L) ? w_base[idx] : __float2bfloat16(0.0f);
        }
        __syncthreads();

        float ws[2][4] = {{0,0,0,0}, {0,0,0,0}};
        const unsigned mr0 = w_m * 16u + gid;
        const unsigned mr1 = mr0 + 8u;
        const unsigned kc0 = tid4 * 2u;
        const unsigned kc1 = kc0 + 8u;
        #pragma unroll
        for (unsigned k = 0; k < 128u; k += 16u) {
            unsigned int a[4];
            a[0] = *(const unsigned int*)(&s_A[mr0][k + kc0]);
            a[1] = *(const unsigned int*)(&s_A[mr1][k + kc0]);
            a[2] = *(const unsigned int*)(&s_A[mr0][k + kc1]);
            a[3] = *(const unsigned int*)(&s_A[mr1][k + kc1]);
            #pragma unroll
            for (int n2 = 0; n2 < 2; ++n2) {
                const unsigned nc = w_n * 16u + n2 * 8u + gid;
                const unsigned int b0 = pack_bf16_pair(s_S_bf16[k + kc0][nc], s_S_bf16[k + kc0 + 1u][nc]);
                const unsigned int b1 = pack_bf16_pair(s_S_bf16[k + kc1][nc], s_S_bf16[k + kc1 + 1u][nc]);
                mma_m16n8k16_bf16(ws[n2], a, b0, b1);
            }
        }

        const __nv_bfloat16* u_base = U_in + ((size_t)h * T + t0) * 128ull;
        #pragma unroll
        for (int n2 = 0; n2 < 2; ++n2) {
            const unsigned c0 = w_n * 16u + n2 * 8u + tid4 * 2u;
            const float u00 = (mr0 < L) ? __bfloat162float(u_base[(size_t)mr0 * 128ull + j0 + c0]) : 0.0f;
            const float u01 = (mr0 < L) ? __bfloat162float(u_base[(size_t)mr0 * 128ull + j0 + c0 + 1u]) : 0.0f;
            const float u10 = (mr1 < L) ? __bfloat162float(u_base[(size_t)mr1 * 128ull + j0 + c0]) : 0.0f;
            const float u11 = (mr1 < L) ? __bfloat162float(u_base[(size_t)mr1 * 128ull + j0 + c0 + 1u]) : 0.0f;
            s_Ucorr[mr0][c0]      = __float2bfloat16(mr0 < L ? (u00 - ws[n2][0]) : 0.0f);
            s_Ucorr[mr0][c0 + 1u] = __float2bfloat16(mr0 < L ? (u01 - ws[n2][1]) : 0.0f);
            s_Ucorr[mr1][c0]      = __float2bfloat16(mr1 < L ? (u10 - ws[n2][2]) : 0.0f);
            s_Ucorr[mr1][c0 + 1u] = __float2bfloat16(mr1 < L ? (u11 - ws[n2][3]) : 0.0f);
        }

        const __nv_bfloat16* qd_base = QD_in + ((size_t)h * T + t0) * 128ull;
        for (unsigned idx = tid; idx < 32u * 128u; idx += 128u) {
            const unsigned r = idx >> 7;
            const unsigned col = idx & 127u;
            s_A[r][col] = (r < L) ? qd_base[idx] : __float2bfloat16(0.0f);
        }
        const __nv_bfloat16* qk_base = QK_in + ((size_t)h * n_chunks + c) * 1024ull;
        for (unsigned idx = tid; idx < 1024u; idx += 128u) {
            s_QK[idx >> 5][idx & 31u] = qk_base[idx];
        }
        __syncthreads();

        float o_acc[2][4] = {{0,0,0,0}, {0,0,0,0}};
        #pragma unroll
        for (unsigned k = 0; k < 128u; k += 16u) {
            unsigned int a[4];
            a[0] = *(const unsigned int*)(&s_A[mr0][k + kc0]);
            a[1] = *(const unsigned int*)(&s_A[mr1][k + kc0]);
            a[2] = *(const unsigned int*)(&s_A[mr0][k + kc1]);
            a[3] = *(const unsigned int*)(&s_A[mr1][k + kc1]);
            #pragma unroll
            for (int n2 = 0; n2 < 2; ++n2) {
                const unsigned nc = w_n * 16u + n2 * 8u + gid;
                const unsigned int b0 = pack_bf16_pair(s_S_bf16[k + kc0][nc], s_S_bf16[k + kc0 + 1u][nc]);
                const unsigned int b1 = pack_bf16_pair(s_S_bf16[k + kc1][nc], s_S_bf16[k + kc1 + 1u][nc]);
                mma_m16n8k16_bf16(o_acc[n2], a, b0, b1);
            }
        }
        #pragma unroll
        for (unsigned k = 0; k < 32u; k += 16u) {
            unsigned int a[4];
            a[0] = *(const unsigned int*)(&s_QK[mr0][k + kc0]);
            a[1] = *(const unsigned int*)(&s_QK[mr1][k + kc0]);
            a[2] = *(const unsigned int*)(&s_QK[mr0][k + kc1]);
            a[3] = *(const unsigned int*)(&s_QK[mr1][k + kc1]);
            #pragma unroll
            for (int n2 = 0; n2 < 2; ++n2) {
                const unsigned nc = w_n * 16u + n2 * 8u + gid;
                const unsigned int b0 = pack_bf16_pair(s_Ucorr[k + kc0][nc], s_Ucorr[k + kc0 + 1u][nc]);
                const unsigned int b1 = pack_bf16_pair(s_Ucorr[k + kc1][nc], s_Ucorr[k + kc1 + 1u][nc]);
                mma_m16n8k16_bf16(o_acc[n2], a, b0, b1);
            }
        }

        #pragma unroll
        for (int n2 = 0; n2 < 2; ++n2) {
            const unsigned c0 = w_n * 16u + n2 * 8u + tid4 * 2u;
            s_O[mr0][c0]      = o_acc[n2][0];
            s_O[mr0][c0 + 1u] = o_acc[n2][1];
            s_O[mr1][c0]      = o_acc[n2][2];
            s_O[mr1][c0 + 1u] = o_acc[n2][3];
        }

        const __nv_bfloat16* ke_base = KE_in + ((size_t)h * T + t0) * 128ull;
        for (unsigned idx = tid; idx < 32u * 128u; idx += 128u) {
            const unsigned r = idx >> 7;
            const unsigned col = idx & 127u;
            s_A[r][col] = (r < L) ? ke_base[idx] : __float2bfloat16(0.0f);
        }
        __syncthreads();

        for (unsigned idx = tid; idx < L * 32u; idx += 128u) {
            const unsigned r = idx >> 5;
            const unsigned col = idx & 31u;
            O_out[((size_t)(t0 + r) * H + h) * 128ull + j0 + col] = __float2bfloat16(s_O[r][col]);
        }

        const float* ge_base = GE_in + ((size_t)h * n_chunks + c) * 128ull;
        #pragma unroll
        for (int m4 = 0; m4 < 4; ++m4) {
            const unsigned r0 = sr_base + m4 * 16u + gid;
            const unsigned r1 = r0 + 8u;
            const float g0 = ge_base[r0];
            const float g1 = ge_base[r1];
            #pragma unroll
            for (int n2 = 0; n2 < 2; ++n2) {
                s_reg[m4][n2][0] *= g0;
                s_reg[m4][n2][1] *= g0;
                s_reg[m4][n2][2] *= g1;
                s_reg[m4][n2][3] *= g1;
            }
            #pragma unroll
            for (unsigned k = 0; k < 32u; k += 16u) {
                unsigned int a[4];
                a[0] = pack_bf16_pair(s_A[k + kc0][r0], s_A[k + kc0 + 1u][r0]);
                a[1] = pack_bf16_pair(s_A[k + kc0][r1], s_A[k + kc0 + 1u][r1]);
                a[2] = pack_bf16_pair(s_A[k + kc1][r0], s_A[k + kc1 + 1u][r0]);
                a[3] = pack_bf16_pair(s_A[k + kc1][r1], s_A[k + kc1 + 1u][r1]);
                #pragma unroll
                for (int n2 = 0; n2 < 2; ++n2) {
                    const unsigned nc = sc_base + n2 * 8u + gid;
                    const unsigned int b0 = pack_bf16_pair(s_Ucorr[k + kc0][nc], s_Ucorr[k + kc0 + 1u][nc]);
                    const unsigned int b1 = pack_bf16_pair(s_Ucorr[k + kc1][nc], s_Ucorr[k + kc1 + 1u][nc]);
                    mma_m16n8k16_bf16(s_reg[m4][n2], a, b0, b1);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int m4 = 0; m4 < 4; ++m4) {
        const unsigned r0 = sr_base + m4 * 16u + gid;
        const unsigned r1 = r0 + 8u;
        #pragma unroll
        for (int n2 = 0; n2 < 2; ++n2) {
            const unsigned c0 = sc_base + n2 * 8u + tid4 * 2u;
            S_glob[(size_t)r0 * 128ull + j0 + c0]      = s_reg[m4][n2][0];
            S_glob[(size_t)r0 * 128ull + j0 + c0 + 1u] = s_reg[m4][n2][1];
            S_glob[(size_t)r1 * 128ull + j0 + c0]      = s_reg[m4][n2][2];
            S_glob[(size_t)r1 * 128ull + j0 + c0 + 1u] = s_reg[m4][n2][3];
        }
    }
}
