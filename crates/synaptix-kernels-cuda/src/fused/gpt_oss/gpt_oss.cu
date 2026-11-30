extern "C" __global__ void gpt_oss_kv_put(Hy4Args args) {
    const unsigned t = blockIdx.x, D = args.u[1], CAP = args.u[2];
    const int pos = ((const int*)args.a[4])[t];
    const size_t dst_row = (size_t)((unsigned)pos % CAP) * D;
    const size_t src_row = (size_t)t * D;
    const __nv_bfloat16* ks = (const __nv_bfloat16*)args.a[0] + src_row;
    const __nv_bfloat16* vs = (const __nv_bfloat16*)args.a[1] + src_row;
    __nv_bfloat16* kd = (__nv_bfloat16*)args.a[2] + dst_row;
    __nv_bfloat16* vd = (__nv_bfloat16*)args.a[3] + dst_row;
    for (unsigned d = threadIdx.x; d < D; d += blockDim.x) {
        kd[d] = ks[d];
        vd[d] = vs[d];
    }
}

extern "C" __global__ void gpt_oss_gqa_attn(Hy4Args args) {
    __shared__ float sm[4];
    __shared__ float sl[4];
    __shared__ float so[4][64];
    const unsigned t = blockIdx.x, h = blockIdx.y;
    const unsigned NH = args.u[1], NKV = args.u[2], CAP = args.u[3], win = args.u[4];
    const unsigned kv_h = h / (NH / NKV);
    const int p = ((const int*)args.a[4])[t];
    const int lo = (win > 0 && p + 1 > (int)win) ? (p - (int)win + 1) : 0;
    const float scale = args.f[0];
    const unsigned lane = threadIdx.x & 31u;
    const unsigned wid = threadIdx.x >> 5;

    const __nv_bfloat16* Q = (const __nv_bfloat16*)args.a[0];
    const __nv_bfloat16* K = (const __nv_bfloat16*)args.a[1];
    const __nv_bfloat16* V = (const __nv_bfloat16*)args.a[2];
    const __nv_bfloat162 qv = *(const __nv_bfloat162*)(Q + ((size_t)t * NH + h) * 64ull + lane * 2u);
    const float q0 = __bfloat162float(qv.x) * scale;
    const float q1 = __bfloat162float(qv.y) * scale;

    float m = -INFINITY, l = 0.0f, a0 = 0.0f, a1 = 0.0f;
    for (int j = lo + (int)wid; j <= p; j += 4) {
        const size_t slot = ((size_t)((unsigned)j % CAP) * NKV + kv_h) * 64ull + lane * 2u;
        const __nv_bfloat162 kv = *(const __nv_bfloat162*)(K + slot);
        const float s = warp_sum(q0 * __bfloat162float(kv.x) + q1 * __bfloat162float(kv.y));
        const __nv_bfloat162 vv = *(const __nv_bfloat162*)(V + slot);
        const float v0 = __bfloat162float(vv.x), v1 = __bfloat162float(vv.y);
        if (s > m) {
            const float sc = (m == -INFINITY) ? 0.0f : expf(m - s);
            l = l * sc + 1.0f;
            a0 = a0 * sc + v0;
            a1 = a1 * sc + v1;
            m = s;
        } else {
            const float e = expf(s - m);
            l += e;
            a0 += e * v0;
            a1 += e * v1;
        }
    }

    if (lane == 0) {
        sm[wid] = m;
        sl[wid] = l;
    }
    so[wid][lane * 2u] = a0;
    so[wid][lane * 2u + 1u] = a1;
    __syncthreads();

    if (wid == 0) {
        const float sink = ((const float*)args.a[3])[h];
        float mall = sink;
        for (int w = 0; w < 4; ++w) {
            if (sl[w] > 0.0f) mall = fmaxf(mall, sm[w]);
        }
        float lall = expf(sink - mall);
        float o0 = 0.0f, o1 = 0.0f;
        for (int w = 0; w < 4; ++w) {
            if (sl[w] > 0.0f) {
                const float sc = expf(sm[w] - mall);
                lall += sl[w] * sc;
                o0 += so[w][lane * 2u] * sc;
                o1 += so[w][lane * 2u + 1u] * sc;
            }
        }
        const float inv = 1.0f / lall;
        __nv_bfloat16* out = (__nv_bfloat16*)args.a[5] + ((size_t)t * NH + h) * 64ull + lane * 2u;
        out[0] = __float2bfloat16(o0 * inv);
        out[1] = __float2bfloat16(o1 * inv);
    }
}

extern "C" __global__ void gpt_oss_router_topk(Hy4Args args) {
    __shared__ float vals[256];
    const unsigned t = blockIdx.x, E = args.u[1], K = args.u[2];
    const float* lg = CPF(0) + (size_t)t * E;
    const float* bs = CPF(1);
    for (unsigned e = threadIdx.x; e < E; e += blockDim.x) {
        vals[e] = lg[e] + bs[e];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned* idx_o = (unsigned*)args.a[2] + (size_t)t * K;
        float* w_o = PF(3) + (size_t)t * K;
        float topv[16];
        for (unsigned k = 0; k < K; ++k) {
            unsigned best_i = 0;
            float best_v = -INFINITY;
            for (unsigned e = 0; e < E; ++e) {
                if (vals[e] > best_v) {
                    best_v = vals[e];
                    best_i = e;
                }
            }
            idx_o[k] = best_i;
            topv[k] = best_v;
            vals[best_i] = -INFINITY;
        }
        float mx = topv[0];
        for (unsigned k = 1; k < K; ++k) mx = fmaxf(mx, topv[k]);
        float s = 0.0f;
        for (unsigned k = 0; k < K; ++k) {
            topv[k] = expf(topv[k] - mx);
            s += topv[k];
        }
        const float inv = 1.0f / s;
        for (unsigned k = 0; k < K; ++k) w_o[k] = topv[k] * inv;
    }
}

extern "C" __global__ void gpt_oss_bias_swiglu_oai(Hy4Args args) {
    const unsigned p = blockIdx.x;
    const unsigned d = blockIdx.y * blockDim.x + threadIdx.x;
    const unsigned I = args.u[1], bf16 = args.u[2];
    if (d >= I) return;
    const unsigned e = ((const unsigned*)args.a[2])[p];
    const size_t row = (size_t)p * (2u * I);
    const size_t brow = (size_t)e * (2u * I);
    const __nv_bfloat16* bs = (const __nv_bfloat16*)args.a[1];
    float g, u;
    if (bf16) {
        const __nv_bfloat16* gu = (const __nv_bfloat16*)args.a[0];
        g = __bfloat162float(gu[row + d]) + __bfloat162float(bs[brow + d]);
        u = __bfloat162float(gu[row + I + d]) + __bfloat162float(bs[brow + I + d]);
    } else {
        const __half* gu = (const __half*)args.a[0];
        g = __half2float(gu[row + d]) + __bfloat162float(bs[brow + d]);
        u = __half2float(gu[row + I + d]) + __bfloat162float(bs[brow + I + d]);
    }
    const float alpha = args.f[0], lim = args.f[1];
    g = fminf(g, lim);
    u = fminf(fmaxf(u, -lim), lim);
    const float val = g * sigm(alpha * g) * (u + 1.0f);
    if (bf16) {
        ((__nv_bfloat16*)args.a[3])[(size_t)p * I + d] = __float2bfloat16(val);
    } else {
        ((__half*)args.a[3])[(size_t)p * I + d] = __float2half(val);
    }
}

extern "C" __global__ void gpt_oss_down_bias_weighted_sum(Hy4Args args) {
    const unsigned t = blockIdx.x;
    const unsigned d = blockIdx.y * blockDim.x + threadIdx.x;
    const unsigned H = args.u[1], K = args.u[2], bf16 = args.u[3];
    if (d >= H) return;
    const __nv_bfloat16* bs = (const __nv_bfloat16*)args.a[1];
    const unsigned* idx = (const unsigned*)args.a[2];
    const float* w = CPF(3);
    float acc = 0.0f;
    for (unsigned k = 0; k < K; ++k) {
        const unsigned p = t * K + k;
        const unsigned e = idx[p];
        float v;
        if (bf16) {
            v = __bfloat162float(((const __nv_bfloat16*)args.a[0])[(size_t)p * H + d]);
        } else {
            v = __half2float(((const __half*)args.a[0])[(size_t)p * H + d]);
        }
        v += __bfloat162float(bs[(size_t)e * H + d]);
        acc += w[p] * v;
    }
    ((__nv_bfloat16*)args.a[4])[(size_t)t * H + d] = __float2bfloat16(acc);
}

extern "C" __global__ void gpt_oss_rope_pos(Hy4Args args) {
    const unsigned t = blockIdx.x;
    const unsigned H = args.u[1];
    const unsigned h = blockIdx.y * 8u + (threadIdx.x >> 5);
    const unsigned d = threadIdx.x & 31u;
    if (h >= H) return;
    const int p = ((const int*)args.a[3])[t];
    const float c = ((const float*)args.a[1])[(size_t)p * 32u + d];
    const float s = ((const float*)args.a[2])[(size_t)p * 32u + d];
    __nv_bfloat16* row = (__nv_bfloat16*)args.a[0] + ((size_t)t * H + h) * 64ull;
    const float x0 = __bfloat162float(row[d]);
    const float x1 = __bfloat162float(row[d + 32u]);
    row[d]       = __float2bfloat16(x0 * c - x1 * s);
    row[d + 32u] = __float2bfloat16(x1 * c + x0 * s);
}

extern "C" __global__ void gpt_oss_scatter_add(Hy4Args args) {
    const unsigned n = blockIdx.x;
    const unsigned d = blockIdx.y * blockDim.x + threadIdx.x;
    const unsigned H = args.u[1];
    if (d >= H) return;
    const unsigned tok = ((const unsigned*)args.a[2])[n];
    const float v = ((const float*)args.a[1])[(size_t)n * H + d];
    atomicAdd((float*)args.a[0] + (size_t)tok * H + d, v);
}

extern "C" __global__ void gpt_oss_gqa_prefill(Hy4Args args) {
    __shared__ __nv_bfloat16 sk[64][72];
    __shared__ __nv_bfloat16 sv[64][72];

    const unsigned T = args.u[0], NH = args.u[1], NKV = args.u[2], CAP = args.u[3], win = args.u[4];
    const unsigned h = blockIdx.y;
    const unsigned kv_h = h / (NH / NKV);
    const unsigned wid = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31u;
    const unsigned gid = lane >> 2;
    const unsigned tid = lane & 3u;
    const float scale = args.f[0];

    const unsigned blk_t0 = blockIdx.x * 64u;
    const unsigned blk_t1 = min(T, blk_t0 + 64u) - 1u;
    const int* pos_ptr = (const int*)args.a[4];
    const int pos_min = pos_ptr[blk_t0];
    const int pos_max = pos_ptr[blk_t1];
    const int lo_blk = (win > 0 && pos_min + 1 > (int)win) ? (pos_min - (int)win + 1) : 0;
    const int hi_blk = pos_max;

    const unsigned r0 = blk_t0 + wid * 16u + gid;
    const unsigned r1 = r0 + 8u;
    const int p0 = (r0 < T) ? pos_ptr[r0] : -1;
    const int p1 = (r1 < T) ? pos_ptr[r1] : -1;
    const int lo0 = (win > 0 && p0 + 1 > (int)win) ? (p0 - (int)win + 1) : 0;
    const int lo1 = (win > 0 && p1 + 1 > (int)win) ? (p1 - (int)win + 1) : 0;

    const __nv_bfloat16* Q = (const __nv_bfloat16*)args.a[0];
    const __nv_bfloat16* K = (const __nv_bfloat16*)args.a[1];
    const __nv_bfloat16* V = (const __nv_bfloat16*)args.a[2];

    unsigned int q_reg[4][4];
    const __nv_bfloat16* q0_ptr = (r0 < T) ? (Q + ((size_t)r0 * NH + h) * 64ull) : nullptr;
    const __nv_bfloat16* q1_ptr = (r1 < T) ? (Q + ((size_t)r1 * NH + h) * 64ull) : nullptr;
    #pragma unroll
    for (int k16 = 0; k16 < 4; ++k16) {
        const unsigned c0 = (unsigned)k16 * 16u + tid * 2u;
        q_reg[k16][0] = q0_ptr ? *(const unsigned int*)(q0_ptr + c0) : 0u;
        q_reg[k16][1] = q1_ptr ? *(const unsigned int*)(q1_ptr + c0) : 0u;
        q_reg[k16][2] = q0_ptr ? *(const unsigned int*)(q0_ptr + c0 + 8u) : 0u;
        q_reg[k16][3] = q1_ptr ? *(const unsigned int*)(q1_ptr + c0 + 8u) : 0u;
    }

    float o_reg[8][4];
    #pragma unroll
    for (int n8 = 0; n8 < 8; ++n8) {
        o_reg[n8][0] = 0.0f; o_reg[n8][1] = 0.0f; o_reg[n8][2] = 0.0f; o_reg[n8][3] = 0.0f;
    }
    float m0 = -INFINITY, m1 = -INFINITY;
    float l0 = 0.0f, l1 = 0.0f;

    for (int base = lo_blk; base <= hi_blk; base += 64) {
        const int cnt = min(64, hi_blk - base + 1);

        #pragma unroll
        for (int iter = 0; iter < 8; ++iter) {
            const int idx = iter * 128 + threadIdx.x;
            const int r = idx >> 4;
            const int c4 = (idx & 15) << 2;
            if (r < cnt) {
                const size_t slot = ((size_t)((unsigned)(base + r) % CAP) * NKV + kv_h) * 64ull + c4;
                *(uint2*)&sk[r][c4] = *(const uint2*)(K + slot);
                *(uint2*)&sv[r][c4] = *(const uint2*)(V + slot);
            } else {
                *(uint2*)&sk[r][c4] = make_uint2(0u, 0u);
                *(uint2*)&sv[r][c4] = make_uint2(0u, 0u);
            }
        }
        __syncthreads();

        float s[8][4];
        #pragma unroll
        for (int n8 = 0; n8 < 8; ++n8) {
            s[n8][0] = 0.0f; s[n8][1] = 0.0f; s[n8][2] = 0.0f; s[n8][3] = 0.0f;
            const int kr = n8 * 8 + (int)gid;
            #pragma unroll
            for (int k16 = 0; k16 < 4; ++k16) {
                const unsigned c0 = (unsigned)k16 * 16u + tid * 2u;
                const unsigned int b0 = *(const unsigned int*)&sk[kr][c0];
                const unsigned int b1 = *(const unsigned int*)&sk[kr][c0 + 8u];
                mma_m16n8k16_bf16(s[n8], q_reg[k16], b0, b1);
            }
        }

        float rm0 = -INFINITY, rm1 = -INFINITY;
        #pragma unroll
        for (int n8 = 0; n8 < 8; ++n8) {
            const int k0 = base + n8 * 8 + (int)(tid * 2u);
            const int k1 = k0 + 1;
            const bool v00 = (r0 < T) && (k0 >= lo0) && (k0 <= p0);
            const bool v01 = (r0 < T) && (k1 >= lo0) && (k1 <= p0);
            const bool v10 = (r1 < T) && (k0 >= lo1) && (k0 <= p1);
            const bool v11 = (r1 < T) && (k1 >= lo1) && (k1 <= p1);
            s[n8][0] = v00 ? (s[n8][0] * scale) : -INFINITY;
            s[n8][1] = v01 ? (s[n8][1] * scale) : -INFINITY;
            s[n8][2] = v10 ? (s[n8][2] * scale) : -INFINITY;
            s[n8][3] = v11 ? (s[n8][3] * scale) : -INFINITY;
            rm0 = fmaxf(rm0, fmaxf(s[n8][0], s[n8][1]));
            rm1 = fmaxf(rm1, fmaxf(s[n8][2], s[n8][3]));
        }
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));

        const float m0_new = fmaxf(m0, rm0);
        const float m1_new = fmaxf(m1, rm1);
        const float a0 = (m0 == -INFINITY) ? 0.0f : expf(m0 - m0_new);
        const float a1 = (m1 == -INFINITY) ? 0.0f : expf(m1 - m1_new);
        l0 *= a0;
        l1 *= a1;
        #pragma unroll
        for (int n8 = 0; n8 < 8; ++n8) {
            o_reg[n8][0] *= a0; o_reg[n8][1] *= a0;
            o_reg[n8][2] *= a1; o_reg[n8][3] *= a1;
        }

        unsigned int p_reg[4][4];
        float rl0 = 0.0f, rl1 = 0.0f;
        #pragma unroll
        for (int t16 = 0; t16 < 4; ++t16) {
            const int nA = t16 * 2;
            const int nB = t16 * 2 + 1;
            const float pA0 = (s[nA][0] == -INFINITY) ? 0.0f : expf(s[nA][0] - m0_new);
            const float pA1 = (s[nA][1] == -INFINITY) ? 0.0f : expf(s[nA][1] - m0_new);
            const float pA2 = (s[nA][2] == -INFINITY) ? 0.0f : expf(s[nA][2] - m1_new);
            const float pA3 = (s[nA][3] == -INFINITY) ? 0.0f : expf(s[nA][3] - m1_new);
            const float pB0 = (s[nB][0] == -INFINITY) ? 0.0f : expf(s[nB][0] - m0_new);
            const float pB1 = (s[nB][1] == -INFINITY) ? 0.0f : expf(s[nB][1] - m0_new);
            const float pB2 = (s[nB][2] == -INFINITY) ? 0.0f : expf(s[nB][2] - m1_new);
            const float pB3 = (s[nB][3] == -INFINITY) ? 0.0f : expf(s[nB][3] - m1_new);
            rl0 += pA0 + pA1 + pB0 + pB1;
            rl1 += pA2 + pA3 + pB2 + pB3;
            p_reg[t16][0] = pack_bf162(pA0, pA1);
            p_reg[t16][1] = pack_bf162(pA2, pA3);
            p_reg[t16][2] = pack_bf162(pB0, pB1);
            p_reg[t16][3] = pack_bf162(pB2, pB3);
        }
        rl0 += __shfl_xor_sync(0xffffffffu, rl0, 1);
        rl0 += __shfl_xor_sync(0xffffffffu, rl0, 2);
        rl1 += __shfl_xor_sync(0xffffffffu, rl1, 1);
        rl1 += __shfl_xor_sync(0xffffffffu, rl1, 2);
        l0 += rl0;
        l1 += rl1;
        m0 = m0_new;
        m1 = m1_new;

        #pragma unroll
        for (int n8 = 0; n8 < 8; ++n8) {
            const int vc = n8 * 8 + (int)gid;
            #pragma unroll
            for (int k16 = 0; k16 < 4; ++k16) {
                const int kr = k16 * 16 + (int)(tid * 2u);
                const unsigned int b0 = pack_bf16_pair(sv[kr][vc], sv[kr + 1][vc]);
                const unsigned int b1 = pack_bf16_pair(sv[kr + 8][vc], sv[kr + 9][vc]);
                mma_m16n8k16_bf16(o_reg[n8], p_reg[k16], b0, b1);
            }
        }
        __syncthreads();
    }

    const float sink = ((const float*)args.a[3])[h];
    __nv_bfloat16* O = (__nv_bfloat16*)args.a[5];
    if (r0 < T) {
        const float mall = fmaxf(m0, sink);
        const float sc = (m0 == -INFINITY) ? 0.0f : expf(m0 - mall);
        const float inv = sc / (l0 * sc + expf(sink - mall));
        __nv_bfloat16* o0 = O + ((size_t)r0 * NH + h) * 64ull;
        #pragma unroll
        for (int n8 = 0; n8 < 8; ++n8) {
            const unsigned c = (unsigned)(n8 * 8) + tid * 2u;
            *(unsigned int*)(o0 + c) = pack_bf162(o_reg[n8][0] * inv, o_reg[n8][1] * inv);
        }
    }
    if (r1 < T) {
        const float mall = fmaxf(m1, sink);
        const float sc = (m1 == -INFINITY) ? 0.0f : expf(m1 - mall);
        const float inv = sc / (l1 * sc + expf(sink - mall));
        __nv_bfloat16* o1 = O + ((size_t)r1 * NH + h) * 64ull;
        #pragma unroll
        for (int n8 = 0; n8 < 8; ++n8) {
            const unsigned c = (unsigned)(n8 * 8) + tid * 2u;
            *(unsigned int*)(o1 + c) = pack_bf162(o_reg[n8][2] * inv, o_reg[n8][3] * inv);
        }
    }
}

extern "C" __global__ void gpt_oss_gather_u16(Hy4Args args) {
    const unsigned t = blockIdx.x;
    const unsigned d = blockIdx.y * blockDim.x + threadIdx.x;
    const unsigned H = args.u[1], V = args.u[2];
    if (d >= H) return;
    const unsigned id = ((const unsigned*)args.a[1])[t];
    const unsigned short* tbl = (const unsigned short*)args.a[0];
    unsigned short* out = (unsigned short*)args.a[2];
    out[(size_t)t * H + d] = (id < V) ? tbl[(size_t)id * H + d] : (unsigned short)0;
}

extern "C" __global__ void gpt_oss_gqa_splitk(Hy4Args args) {
    __shared__ __nv_bfloat16 sk[32][64];
    __shared__ __nv_bfloat16 sv[32][64];

    const unsigned sp = blockIdx.x, kv_h = blockIdx.y;
    const unsigned S = args.u[0], NH = args.u[1], NKV = args.u[2], CAP = args.u[3];
    const unsigned G = NH / NKV;
    const unsigned wid = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31u;
    const unsigned h = kv_h * G + wid;
    const int p = ((const int*)args.a[3])[0];
    const int total = p + 1;
    const int chunk = (total + (int)S - 1) / (int)S;
    const int lo = (int)sp * chunk;
    const int hi = min(total, lo + chunk);
    const float scale = args.f[0];

    const __nv_bfloat16* Q = (const __nv_bfloat16*)args.a[0];
    const __nv_bfloat16* K = (const __nv_bfloat16*)args.a[1];
    const __nv_bfloat16* V = (const __nv_bfloat16*)args.a[2];

    float q0 = 0.0f, q1 = 0.0f;
    if (wid < G) {
        const __nv_bfloat162 qv = *(const __nv_bfloat162*)(Q + (size_t)h * 64ull + lane * 2u);
        q0 = __bfloat162float(qv.x) * scale;
        q1 = __bfloat162float(qv.y) * scale;
    }

    float m = -INFINITY, l = 0.0f, a0 = 0.0f, a1 = 0.0f;
    for (int base = lo; base < hi; base += 32) {
        const int cnt = min(32, hi - base);
        for (int idx = threadIdx.x; idx < cnt * 32; idx += 256) {
            const int r = idx >> 5;
            const int c2 = (idx & 31) << 1;
            const size_t slot = ((size_t)((unsigned)(base + r) % CAP) * NKV + kv_h) * 64ull + c2;
            *(unsigned int*)&sk[r][c2] = *(const unsigned int*)(K + slot);
            *(unsigned int*)&sv[r][c2] = *(const unsigned int*)(V + slot);
        }
        __syncthreads();

        if (wid < G) {
            for (int r = 0; r < cnt; ++r) {
                const __nv_bfloat162 kv = *(const __nv_bfloat162*)&sk[r][lane * 2u];
                const float s = warp_sum(q0 * __bfloat162float(kv.x) + q1 * __bfloat162float(kv.y));
                const __nv_bfloat162 vv = *(const __nv_bfloat162*)&sv[r][lane * 2u];
                const float v0 = __bfloat162float(vv.x), v1 = __bfloat162float(vv.y);
                if (s > m) {
                    const float sc = (m == -INFINITY) ? 0.0f : expf(m - s);
                    l = l * sc + 1.0f;
                    a0 = a0 * sc + v0;
                    a1 = a1 * sc + v1;
                    m = s;
                } else {
                    const float e = expf(s - m);
                    l += e;
                    a0 += e * v0;
                    a1 += e * v1;
                }
            }
        }
        __syncthreads();
    }

    if (wid < G) {
        const size_t hs = (size_t)h * S + sp;
        if (lane == 0) {
            ((float*)args.a[4])[hs] = m;
            ((float*)args.a[5])[hs] = l;
        }
        float* po = (float*)args.a[6] + hs * 64ull + lane * 2u;
        po[0] = a0;
        po[1] = a1;
    }
}

extern "C" __global__ void gpt_oss_gqa_reduce(Hy4Args args) {
    const unsigned h = blockIdx.x;
    const unsigned lane = threadIdx.x;
    const unsigned S = args.u[0];
    const float* pm = (const float*)args.a[0] + (size_t)h * S;
    const float* pl = (const float*)args.a[1] + (size_t)h * S;
    const float* po = (const float*)args.a[2] + (size_t)h * S * 64ull;
    const float sink = ((const float*)args.a[3])[h];

    float mall = sink;
    for (unsigned s = 0; s < S; ++s) {
        if (pl[s] > 0.0f) mall = fmaxf(mall, pm[s]);
    }
    float lall = expf(sink - mall);
    float o0 = 0.0f, o1 = 0.0f;
    for (unsigned s = 0; s < S; ++s) {
        const float ls = pl[s];
        if (ls > 0.0f) {
            const float sc = expf(pm[s] - mall);
            lall += ls * sc;
            o0 += po[(size_t)s * 64ull + lane * 2u] * sc;
            o1 += po[(size_t)s * 64ull + lane * 2u + 1u] * sc;
        }
    }
    const float inv = 1.0f / lall;
    __nv_bfloat16* out = (__nv_bfloat16*)args.a[4] + (size_t)h * 64ull + lane * 2u;
    out[0] = __float2bfloat16(o0 * inv);
    out[1] = __float2bfloat16(o1 * inv);
}
