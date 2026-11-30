extern "C" __global__ void hy4_hc_pre(Hy4Args args) {
    __shared__ float red[32];
    __shared__ float pre[8];
    const unsigned t = blockIdx.x, H = args.u[1], M = args.u[2], head = args.u[3];
    const float* x = CPF(0) + (size_t)t * M * H;
    float ss = 0.0f;
    for (unsigned i = threadIdx.x; i < M * H; i += blockDim.x) ss += x[i] * x[i];
    ss = block_sum(ss, red);
    const float r = rsqrtf(ss / (float)(M * H) + args.f[0]);
    const unsigned nm = head ? M : 2 * M;
    if (threadIdx.x < nm) {
        const unsigned i = threadIdx.x;
        const float mix = CPF(1)[(size_t)t * nm + i] * r;
        const float* sc = CPF(3);
        const float b = CPF(2)[i];
        if (i < M) {
            pre[i] = sigm(mix * sc[0] + b) + args.f[1];
        } else {
            PF(5)[(size_t)t * M + (i - M)] = args.f[2] * sigm(mix * sc[1] + b) + args.f[1];
        }
    }
    __syncthreads();
    float* h = PF(4) + (size_t)t * H;
    for (unsigned d = threadIdx.x; d < H; d += blockDim.x) {
        float acc = 0.0f;
        for (unsigned i = 0; i < M; ++i) acc += pre[i] * x[(size_t)i * H + d];
        h[d] = acc;
    }
}

extern "C" __global__ void hy4_hc_post(Hy4Args args) {
    const unsigned t = blockIdx.x, H = args.u[1], M = args.u[2];
    float* x = PF(0) + (size_t)t * M * H;
    const float* post = CPF(1) + (size_t)t * M;
    for (unsigned d = threadIdx.x; d < H; d += blockDim.x) {
        const float y = ld_any(args.a[2], (size_t)t * H + d, args.u[3]);
        for (unsigned i = 0; i < M; ++i) x[(size_t)i * H + d] += post[i] * y;
    }
}

extern "C" __global__ void hy4_rms(Hy4Args args) {
    __shared__ float red[32];
    const unsigned t = blockIdx.x, H = args.u[1];
    const size_t stride = args.u[2] ? args.u[2] : H;
    float ss = 0.0f;
    for (unsigned d = threadIdx.x; d < H; d += blockDim.x) {
        const float v = ld_any(args.a[0], t * stride + d, args.u[3]);
        ss += v * v;
    }
    ss = block_sum(ss, red);
    const float r = rsqrtf(ss / (float)H + args.f[0]);
    const float* w = (const float*)args.a[1];
    for (unsigned d = threadIdx.x; d < H; d += blockDim.x) {
        const float v = ld_any(args.a[0], t * stride + d, args.u[3]) * r * (w ? w[d] : 1.0f);
        st_any(args.a[2], (size_t)t * H + d, args.u[4], v);
    }
}

extern "C" __global__ void hy4_rope(Hy4Args args) {
    const unsigned t = blockIdx.x, h = blockIdx.y, W = args.u[5];
    const int pos = ((const int*)args.a[1])[t];
    float* x = PF(0) + (size_t)t * args.u[1] + (size_t)h * args.u[2] + args.u[3];

    const float* p3 = args.a[2] ? (const float*)args.a[2] + (size_t)t * 3 : nullptr;
    for (unsigned j = threadIdx.x; j < W / 2; j += blockDim.x) {

        const float inv = 1.0f / exp2f(args.f[0] * (float)(2 * j) / (float)W);
        const unsigned ax = (p3 && j < args.u[6]) ? (j % 3) : 0;
        const float ang = (p3 ? p3[ax] : (float)pos) * inv;
        float s, c;
        sincosf(ang, &s, &c);
        const float a = x[2 * j], b = x[2 * j + 1];
        x[2 * j] = a * c - b * s;
        x[2 * j + 1] = b * c + a * s;
    }
}

#define HY4_MAXK 2304
extern "C" __global__ void hy4_mla_attn(Hy4Args args) {
    __shared__ float q[640];
    __shared__ float sc[HY4_MAXK];
    __shared__ int kp[HY4_MAXK];
    __shared__ float red[32];
    __shared__ int nk_s;
    const unsigned t = blockIdx.x, h = blockIdx.y, NH = args.u[1], L = args.u[2], R = args.u[3];
    const unsigned D = L + R, CAP = args.u[4], kind = args.u[7];
    const int pos = ((const int*)args.a[4])[t];
    const float* qp = CPF(0) + ((size_t)t * NH + h) * D;
    for (unsigned d = threadIdx.x; d < D; d += blockDim.x) q[d] = qp[d];

    if (args.u[5] == 0) {
        const int w = (int)args.u[6];
        const int lo = max(0, pos - w + 1);
        const int n = min(pos - lo + 1, HY4_MAXK);
        const int lo2 = pos - n + 1;
        for (int j = threadIdx.x; j < n; j += blockDim.x) kp[j] = lo2 + j;
        if (threadIdx.x == 0) nk_s = n;
    } else {

        const unsigned NG = args.u[8], G = args.u[9];
        const unsigned* gl = (const unsigned*)args.a[5] + (args.u[11] ? (size_t)0 : (size_t)t * NG);
        if (threadIdx.x == 0) {
            int n = 0;
            const int lo = args.u[10] == 0xffffffffu ? (pos / (int)G) * (int)G : (int)args.u[10];
            for (unsigned i = 0; i < NG && n + (int)G <= HY4_MAXK; ++i) {
                const unsigned g = gl[i];
                if (g == 0xffffffffu) continue;
                if ((int)(g * G) + (int)G > lo) continue;
                for (unsigned o = 0; o < G; ++o) kp[n++] = (int)(g * G + o);
            }
            for (int p = lo; p <= pos && n < HY4_MAXK; ++p) kp[n++] = p;
            nk_s = n;
        }
    }
    __syncthreads();
    const int nk = nk_s;
    const float scale = args.f[0];
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, nw = blockDim.x >> 5;
    for (int j = wid; j < nk; j += nw) {
        const size_t row = (size_t)((unsigned)kp[j] % CAP) * D;
        float acc = 0.0f;
        for (unsigned d = lane; d < D; d += 32) acc += q[d] * ld_any(args.a[1], row + d, kind);
        acc = warp_sum(acc);
        if (lane == 0) sc[j] = acc * scale;
    }
    __syncthreads();
    float m = -INFINITY;
    for (int j = threadIdx.x; j < nk; j += blockDim.x) m = fmaxf(m, sc[j]);
    m = block_max(m, red);
    const float sink = CPF(2)[h];
    m = fmaxf(m, sink);
    float s = 0.0f;
    for (int j = threadIdx.x; j < nk; j += blockDim.x) {
        const float e = expf(sc[j] - m);
        sc[j] = e;
        s += e;
    }
    s = block_sum(s, red);
    const float inv = 1.0f / (s + expf(sink - m));
    float* o = PF(3) + ((size_t)t * NH + h) * L;
    for (unsigned d = threadIdx.x; d < L; d += blockDim.x) {
        float acc = 0.0f;
        for (int j = 0; j < nk; ++j) acc += sc[j] * ld_any(args.a[1], (size_t)((unsigned)kp[j] % CAP) * D + d, kind);
        o[d] = acc * inv;
    }
}

extern "C" __global__ void hy4_cache_put(Hy4Args args) {
    const unsigned t = blockIdx.x, D = args.u[1];
    const int pos = ((const int*)args.a[2])[t];
    const size_t row = (size_t)((unsigned)pos % args.u[2]) * D;
    for (unsigned d = threadIdx.x; d < D; d += blockDim.x) st_any(args.a[1], row + d, args.u[3], CPF(0)[(size_t)t * D + d]);
}

extern "C" __global__ void hy4_idx_pool(Hy4Args args) {
    __shared__ float k[4][256];
    __shared__ float pooled[256];
    __shared__ float red[32];
    const unsigned g = args.u[0] + blockIdx.x, C = args.u[1], G = args.u[2];
    for (unsigned i = 0; i < G; ++i)
        for (unsigned c = threadIdx.x; c < C; c += blockDim.x)
            k[i][c] = CPF(0)[(size_t)((g * G + i) % args.u[3]) * C + c];
    __syncthreads();
    for (unsigned c = threadIdx.x; c < C; c += blockDim.x) {
        float v[4], gt[4];
        float mx = -INFINITY;
        for (unsigned i = 0; i < G; ++i) {
            float av = 0.0f, ag = 0.0f;
            for (unsigned j = 0; j < C; ++j) {
                av += CPF(1)[(size_t)c * C + j] * k[i][j];
                ag += CPF(2)[(size_t)c * C + j] * k[i][j];
            }
            v[i] = av;
            gt[i] = ag + CPF(3)[(size_t)i * C + c];
            mx = fmaxf(mx, gt[i]);
        }
        float s = 0.0f, acc = 0.0f;
        for (unsigned i = 0; i < G; ++i) {
            const float e = expf(gt[i] - mx);
            s += e;
            acc += v[i] * e;
        }
        pooled[c] = acc / s;
    }
    __syncthreads();
    float ss = 0.0f;
    for (unsigned c = threadIdx.x; c < C; c += blockDim.x) ss += pooled[c] * pooled[c];
    ss = block_sum(ss, red);
    const float r = rsqrtf(ss / (float)C + args.f[0]);
    for (unsigned c = threadIdx.x; c < C; c += blockDim.x) pooled[c] = pooled[c] * r * CPF(4)[c];
    __syncthreads();
    const unsigned W = args.u[5], off = C - W;
    float* out = PF(5) + (size_t)(g % args.u[4]) * C;

    const float* p3 = args.a[6] ? (const float*)args.a[6] + (size_t)((g * G) % args.u[7]) * 3 : nullptr;
    const float pos = (float)(g * G);
    for (unsigned c = threadIdx.x; c < C; c += blockDim.x) {
        float v = pooled[c];
        if (c >= off) {
            const unsigned j = (c - off) / 2;
            const float inv = 1.0f / exp2f(args.f[1] * (float)(2 * j) / (float)W);
            const unsigned ax = (p3 && j < args.u[8]) ? (j % 3) : 0;
            float s, co;
            sincosf((p3 ? p3[ax] : pos) * inv, &s, &co);
            const float a = pooled[off + 2 * j], b = pooled[off + 2 * j + 1];
            v = ((c - off) & 1) ? (b * co + a * s) : (a * co - b * s);
        }
        out[c] = v;
    }
}

extern "C" __global__ void hy4_idx_score(Hy4Args args) {
    __shared__ float qs[16 * 128];
    __shared__ float ws[16];
    const unsigned t = blockIdx.x, NHI = args.u[1], C = args.u[2];
    const int pos = ((const int*)args.a[4])[t];
    const unsigned own = (unsigned)pos / args.u[4];
    for (unsigned i = threadIdx.x; i < NHI * C; i += blockDim.x) qs[i] = CPF(0)[(size_t)t * NHI * C + i];
    if (threadIdx.x < NHI) ws[threadIdx.x] = CPF(1)[(size_t)t * NHI + threadIdx.x];
    __syncthreads();
    const unsigned g = blockIdx.y * blockDim.x + threadIdx.x;
    if (g >= own || g >= args.u[3]) return;
    const float* kg = CPF(2) + (size_t)(g % args.u[5]) * C;
    float total = 0.0f;
    for (unsigned h = 0; h < NHI; ++h) {
        float d = 0.0f;
        for (unsigned c = 0; c < C; ++c) d += qs[h * C + c] * kg[c];
        total += ws[h] * fmaxf(d, 0.0f);
    }
    PF(3)[(size_t)t * args.u[3] + g] = total;
}

extern "C" __global__ void hy4_engram_gate(Hy4Args args) {
    __shared__ float red[32];
    const unsigned t = blockIdx.x / args.u[2], c = blockIdx.x % args.u[2], H = args.u[1], M = args.u[2];
    if (!((const unsigned char*)args.a[6])[t]) return;
    float* x = PF(0) + ((size_t)t * M + c) * H;
    const float* key = CPF(1) + (size_t)t * (M + 1) * H + (size_t)c * H;
    const float* val = CPF(1) + (size_t)t * (M + 1) * H + (size_t)M * H;
    const float* kn = CPF(2) + (size_t)c * H;
    const float* qn = CPF(3) + (size_t)c * H;
    const float eps = args.f[0];
    float kk = 0.0f, xx = 0.0f, vv = 0.0f;
    for (unsigned d = threadIdx.x; d < H; d += blockDim.x) {
        kk += key[d] * key[d];
        xx += x[d] * x[d];
        vv += val[d] * val[d];
    }
    kk = block_sum(kk, red);
    xx = block_sum(xx, red);
    vv = block_sum(vv, red);
    const float rk = rsqrtf(kk / (float)H + eps), rx = rsqrtf(xx / (float)H + eps), rv = rsqrtf(vv / (float)H + eps);
    float dot = 0.0f;
    for (unsigned d = threadIdx.x; d < H; d += blockDim.x) dot += (key[d] * rk * kn[d]) * (x[d] * rx * qn[d]);
    dot = block_sum(dot, red) * rsqrtf((float)H);
    const float mag = sqrtf(fmaxf(fabsf(dot), 1e-6f));
    const float sign = dot > 0.0f ? 1.0f : (dot < 0.0f ? -1.0f : 0.0f);
    const float gate = sigm(sign * mag);
    __syncthreads();
    for (unsigned d = threadIdx.x; d < H; d += blockDim.x) {
        const float sig = CPF(4)[d] * val[d] * rv;
        x[d] += (gate + CPF(5)[(size_t)c * H + d]) * sig;
    }
}

extern "C" __global__ void hy4_gate_mul(Hy4Args args) {
    const unsigned t = blockIdx.x, N = args.u[1];
    for (unsigned i = threadIdx.x; i < N; i += blockDim.x) {
        const size_t k = (size_t)t * N + i;
        st_any(args.a[2], k, args.u[3], CPF(0)[k] * sigm(ld_any(args.a[1], k, args.u[2])));
    }
}

#define HY4_HG_T 8
extern "C" __global__ void hy4_head_gemv(Hy4Args args) {
    __shared__ float xs[HY4_HG_T][512];
    __shared__ float red[8][HY4_HG_T][64];
    const unsigned h = blockIdx.x, T = args.u[0], Din = args.u[2], Dout = args.u[3];
    const unsigned lx = threadIdx.x & 31, ly = threadIdx.x >> 5;
    const float* x = CPF(0);
    for (unsigned i = threadIdx.x; i < T * Din; i += blockDim.x) {
        const unsigned t = i / Din, d = i % Din;
        xs[t][d] = x[(size_t)t * args.u[4] + (size_t)h * args.u[5] + d];
    }
    __syncthreads();
    const unsigned c = blockIdx.y * 64 + 2 * lx;
    float acc[HY4_HG_T][2];
#pragma unroll
    for (int t = 0; t < HY4_HG_T; ++t) acc[t][0] = acc[t][1] = 0.0f;
    if (c < Dout) {
        const __nv_bfloat162* w = (const __nv_bfloat162*)((const __nv_bfloat16*)args.a[1] + (size_t)h * Din * Dout + c);
        for (unsigned d = ly; d < Din; d += 8) {
            const float2 wf = __bfloat1622float2(w[(size_t)d * (Dout / 2)]);
#pragma unroll
            for (int t = 0; t < HY4_HG_T; ++t) {
                if (t < (int)T) {
                    acc[t][0] += xs[t][d] * wf.x;
                    acc[t][1] += xs[t][d] * wf.y;
                }
            }
        }
    }
#pragma unroll
    for (int t = 0; t < HY4_HG_T; ++t) {
        red[ly][t][2 * lx] = acc[t][0];
        red[ly][t][2 * lx + 1] = acc[t][1];
    }
    __syncthreads();
    float* out = PF(2);
    for (unsigned i = threadIdx.x; i < T * 64; i += blockDim.x) {
        const unsigned t = i / 64, j = i % 64, col = blockIdx.y * 64 + j;
        if (col >= Dout) continue;
        float s = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) s += red[k][t][j];
        out[(size_t)t * args.u[6] + (size_t)h * args.u[7] + col] = s;
    }
}

extern "C" __global__ void ltx_na_prep(Hy4Args args) {
    const unsigned T = args.u[0], H = args.u[1], W = args.u[2], NH = args.u[3];
    const unsigned long long n = (unsigned long long)T * H * W;
    const unsigned long long id = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= n * NH * 2ull) return;
    const unsigned which = (unsigned)(id & 1ull);
    const unsigned long long th = id >> 1;
    const unsigned head = (unsigned)(th % NH);
    const unsigned long long tok = th / NH;
    const unsigned w = (unsigned)(tok % W), h = (unsigned)((tok / W) % H), t = (unsigned)(tok / ((unsigned long long)W * H));
    const unsigned C = NH * 64u;
    const __nv_bfloat16* src = (const __nv_bfloat16*)args.a[0] + tok * 3ull * C + (unsigned long long)which * C + head * 64u;
    const float* nw = which ? CPF(2) : CPF(1);
    __nv_bfloat16* dst = (__nv_bfloat16*)args.a[which ? 4 : 3] + (tok * NH + head) * 64ull;
    float x[64];
    float ss = 0.f;
    for (int c = 0; c < 64; ++c) { x[c] = bf(src + c); ss += x[c] * x[c]; }
    const float r = rsqrtf(ss / 64.f + args.f[0]) * (which ? 1.f : args.f[1]);
    for (int c = 0; c < 64; ++c) x[c] *= r * nw[c];
    for (int p = 0; p < 32; ++p) {
        const int c = 2 * p;
        float pos, d; int j;
        if (c < 16) { pos = (float)t; d = 16.f; j = p; }
        else if (c < 40) { pos = (float)h; d = 24.f; j = p - 8; }
        else { pos = (float)w; d = 24.f; j = p - 20; }
        const float ang = pos * powf(10000.f, -2.f * (float)j / d);
        const float cs = cosf(ang), sn = sinf(ang);
        const float e = x[c], o = x[c + 1];
        dst[c] = __float2bfloat16(e * cs - o * sn);
        dst[c + 1] = __float2bfloat16(e * sn + o * cs);
    }
}

extern "C" __global__ void ltx_na3d(Hy4Args args) {
    const unsigned H = args.u[1], W = args.u[2], NH = args.u[3];
    const int kt = (int)args.u[4], kh = (int)args.u[5], kw = (int)args.u[6];
    const int t_off = (int)args.u[9], Tg = (int)args.u[10], qa = (int)args.u[11];
    const unsigned long long base = ((unsigned long long)args.u[8] << 32) | args.u[7];
    const unsigned long long hw = (unsigned long long)H * W;
    const unsigned long long nq = (unsigned long long)args.u[12] * hw;
    const unsigned lane = threadIdx.x & 31u;
    const unsigned long long pair = base + (unsigned long long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (pair >= nq * NH) return;
    const unsigned head = (unsigned)(pair % NH);
    const unsigned long long qtok = pair / NH;
    const int w = (int)(qtok % W), h = (int)((qtok / W) % H), t = qa + (int)(qtok / hw);
    const unsigned long long tok = (unsigned long long)t * hw + (unsigned long long)h * W + (unsigned)w;
    const unsigned C = NH * 64u;
    const __nv_bfloat16* Q = (const __nv_bfloat16*)args.a[0];
    const __nv_bfloat16* K = (const __nv_bfloat16*)args.a[1];
    const __nv_bfloat16* V = (const __nv_bfloat16*)args.a[2];
    const __nv_bfloat162 qv = *(const __nv_bfloat162*)(Q + (tok * NH + head) * 64ull + lane * 2u);
    const float q0 = __bfloat162float(qv.x), q1 = __bfloat162float(qv.y);
    int tg = t + t_off - kt / 2; tg = tg < 0 ? 0 : (tg > Tg - kt ? Tg - kt : tg);
    const int t0 = tg - t_off;
    int h0 = h - kh / 2; h0 = h0 < 0 ? 0 : (h0 > (int)H - kh ? (int)H - kh : h0);
    int w0 = w - kw / 2; w0 = w0 < 0 ? 0 : (w0 > (int)W - kw ? (int)W - kw : w0);
    float m = -INFINITY, den = 0.f, a0 = 0.f, a1 = 0.f;
    for (int it = 0; it < kt; ++it) {
        for (int ih = 0; ih < kh; ++ih) {
            const unsigned long long row = ((unsigned long long)(t0 + it) * H + (unsigned)(h0 + ih)) * W + (unsigned)w0;
            for (int iw = 0; iw < kw; ++iw) {
                const unsigned long long kt_ = row + (unsigned)iw;
                const __nv_bfloat162 kv = *(const __nv_bfloat162*)(K + (kt_ * NH + head) * 64ull + lane * 2u);
                const float s = warp_sum(q0 * __bfloat162float(kv.x) + q1 * __bfloat162float(kv.y));
                const __nv_bfloat162 vv = *(const __nv_bfloat162*)(V + kt_ * 3ull * C + 2ull * C + head * 64u + lane * 2u);
                if (s > m) {
                    const float sc = expf(m - s);
                    den = den * sc + 1.f; a0 = a0 * sc + __bfloat162float(vv.x); a1 = a1 * sc + __bfloat162float(vv.y);
                    m = s;
                } else {
                    const float e = expf(s - m);
                    den += e; a0 += e * __bfloat162float(vv.x); a1 += e * __bfloat162float(vv.y);
                }
            }
        }
    }
    __nv_bfloat16* out = (__nv_bfloat16*)args.a[3] + qtok * (unsigned long long)C + head * 64u + lane * 2u;
    out[0] = __float2bfloat16(a0 / den);
    out[1] = __float2bfloat16(a1 / den);
}
