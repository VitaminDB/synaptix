extern "C" __global__ void ink2_rms(Ink2Args args) {
    __shared__ float red[32];
    unsigned int t = blockIdx.x, H = args.u[1], z = blockIdx.z;
    const float* x = CPF(0) + (unsigned long long)z * args.u[3] + (unsigned long long)t * H;
    const float* w = z == 0 ? CPF(1) : (const float*)args.a[3 + z];
    const unsigned long long outp = z == 0 ? args.a[2] : args.a[5 + z];
    float ss = 0.0f;
    for (unsigned int i = threadIdx.x; i < H; i += blockDim.x) ss += x[i] * x[i];
    ss = block_sum(ss, red);
    float inv = rsqrtf(ss / (float)H + args.f[0]);
    for (unsigned int i = threadIdx.x; i < H; i += blockDim.x) {
        float v = x[i] * inv * (w ? w[i] : 1.0f);
        if (args.u[2]) ((__nv_bfloat16*)outp)[(unsigned long long)t * H + i] = __float2bfloat16(v);
        else ((float*)outp)[(unsigned long long)t * H + i] = v;
    }
}

struct Ink2Conv {
    unsigned long long x, dyn;
    float* out;
    float* st;
    const float* w;
    const float* res;
};

__device__ __forceinline__ Ink2Conv ink2_conv_args(const Ink2Args& args) {
    const bool z = blockIdx.z != 0;
    Ink2Conv c;
    c.x = z ? args.a[6] : args.a[0];
    c.out = (float*)(z ? args.a[7] : args.a[1]);
    c.st = (float*)(z ? args.a[8] : args.a[2]);
    c.w = (const float*)(z ? args.a[9] : args.a[3]);
    c.dyn = z ? args.a[10] : args.a[4];
    c.res = z ? nullptr : CPF(5);
    return c;
}

extern "C" __global__ void ink2_conv(Ink2Args args) {
    unsigned int c = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int T = args.u[0], C = args.u[1], K = args.u[2], heads = args.u[3];
    if (c >= C) return;
    const Ink2Conv cv = ink2_conv_args(args);
    const unsigned bf = args.u[4];
    const unsigned long long xs = args.u[5] ? args.u[5] : C, ds = args.u[6] ? args.u[6] : heads * K;
    const float* w = cv.w + (unsigned long long)c * K;
    unsigned int h = heads ? c / (C / heads) : 0;
    const bool par = gridDim.y > 1;
    const unsigned t0 = par ? blockIdx.y : 0u, t1 = par ? blockIdx.y + 1u : T;
    float hist[8];
    for (unsigned int j = 0; j + 1 < K; ++j) {
        int p = (int)t0 - (int)(K - 1) + (int)j;
        hist[j] = p >= 0 ? ink2_ld(cv.x, (unsigned long long)p * xs + c, bf) : cv.st[(unsigned long long)(p + (int)K - 1) * C + c];
    }
    for (unsigned int t = t0; t < t1; ++t) {
        float xt = ink2_ld(cv.x, (unsigned long long)t * xs + c, bf);
        hist[K - 1] = xt;
        float acc = 0.0f;
        for (unsigned int j = 0; j < K; ++j) acc += w[j] * hist[j];
        if (cv.dyn) {
            const unsigned long long d = (unsigned long long)t * ds + h * K;
            for (unsigned int lag = 0; lag < K; ++lag) acc += ink2_ld(cv.dyn, d + lag, bf) * hist[K - 1 - lag];
        }

        float y = __fmul_rn(acc + xt, args.f[0]);
        if (cv.res) y = __fadd_rn(cv.res[(unsigned long long)t * C + c], y);
        cv.out[(unsigned long long)t * C + c] = y;
        for (unsigned int j = 0; j + 1 < K; ++j) hist[j] = hist[j + 1];
    }
    if (!par)
        for (unsigned int j = 0; j + 1 < K; ++j) cv.st[(unsigned long long)j * C + c] = hist[j];
}

extern "C" __global__ void ink2_conv_state(Ink2Args args) {
    unsigned int c = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int T = args.u[0], C = args.u[1], K = args.u[2];
    if (c >= C) return;
    const Ink2Conv cv = ink2_conv_args(args);
    const unsigned long long xs = args.u[5] ? args.u[5] : C;

    for (unsigned int j = 0; j + 1 < K; ++j) {
        int p = (int)T - (int)(K - 1) + (int)j;
        cv.st[(unsigned long long)j * C + c] = p >= 0 ? ink2_ld(cv.x, (unsigned long long)p * xs + c, args.u[4]) : cv.st[(unsigned long long)(p + (int)K - 1) * C + c];
    }
}

extern "C" __global__ void ink2_act(Ink2Args args) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y, I = args.u[1];
    if (i >= I) return;
    const unsigned int* idx = (const unsigned int*)args.a[3];
    float a = CPF(1)[idx ? idx[r] : r];
    const __nv_bfloat16* gu = CPB(0) + (unsigned long long)r * 2 * I;
    float g = __bfloat162float(gu[i]) * a, u = __bfloat162float(gu[I + i]) * a;
    float cg = args.f[0], cu = args.f[1];
    float v = tanhf(g / cg) * cg * sigm(g) * tanhf(u / cu) * cu;
    PB(2)[(unsigned long long)r * I + i] = __float2bfloat16(v);
}

extern "C" __global__ void ink2_route(Ink2Args args) {

    unsigned int t = blockIdx.x, E = args.u[1], K = args.u[2];
    int lane = threadIdx.x & 31;
    if (threadIdx.x >= 32) return;
    const float* lg = CPF(0) + (unsigned long long)t * E;
    if (E <= 128 && K <= 32) {

        float key[4], sv[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            unsigned int e = j * 32 + lane;
            sv[j] = e < E ? sigm(lg[e]) : 0.0f;
            key[j] = e < E ? sv[j] + CPF(1)[e] : -INFINITY;
        }
        int my_i = 0;
        float my_s = 0.0f, sum = 0.0f;
        for (unsigned int k = 0; k < K; ++k) {
            float best = -INFINITY;
            int idx = 0x7fffffff;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (key[j] > best) { best = key[j]; idx = j * 32 + lane; }
            }
            for (int o = 16; o > 0; o >>= 1) {
                float ob = __shfl_xor_sync(0xffffffffu, best, o);
                int oi = __shfl_xor_sync(0xffffffffu, idx, o);
                if (ob > best || (ob == best && oi < idx)) { best = ob; idx = oi; }
            }
            const int jw = idx >> 5;
            float own = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) if (j == jw) { own = sv[j]; if ((idx & 31) == lane) key[j] = -INFINITY; }
            const float s = __shfl_sync(0xffffffffu, own, idx & 31);
            if ((unsigned)lane == k) { my_i = idx; my_s = s; }
            sum += s;
        }
        if ((unsigned)lane < K) {
            ((unsigned int*)args.a[2])[t * K + lane] = (unsigned int)my_i;
            float m = args.a[4] ? CPF(4)[my_i] : 1.0f;
            PF(3)[t * K + lane] = my_s / (sum + 1e-20f) * args.f[0] * m;
        }
        return;
    }
    float key[32];
    unsigned int per = (E + 31) / 32;
    for (unsigned int j = 0; j < per; ++j) {
        unsigned int e = j * 32 + lane;
        key[j] = e < E ? sigm(lg[e]) + CPF(1)[e] : -INFINITY;
    }
    int sel_i[16];
    float sel_s[16], sum = 0.0f;
    for (unsigned int k = 0; k < K; ++k) {
        float best = -INFINITY;
        int idx = 0x7fffffff;
        for (unsigned int j = 0; j < per; ++j) {
            int e = (int)(j * 32 + lane);
            if (key[j] > best) { best = key[j]; idx = e; }
        }
        for (int o = 16; o > 0; o >>= 1) {
            float ob = __shfl_xor_sync(0xffffffffu, best, o);
            int oi = __shfl_xor_sync(0xffffffffu, idx, o);
            if (ob > best || (ob == best && oi < idx)) { best = ob; idx = oi; }
        }
        if ((unsigned int)(idx & 31) == (unsigned int)lane) key[idx / 32] = -INFINITY;
        sel_i[k] = idx;
        sel_s[k] = sigm(lg[idx]);
        sum += sel_s[k];
    }
    if (lane == 0) {
        for (unsigned int k = 0; k < K; ++k) {
            ((unsigned int*)args.a[2])[t * K + k] = (unsigned int)sel_i[k];
            float m = args.a[4] ? CPF(4)[sel_i[k]] : 1.0f;
            PF(3)[t * K + k] = sel_s[k] / (sum + 1e-20f) * args.f[0] * m;
        }
    }
}

extern "C" __global__ void ink2_combine(Ink2Args args) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y, H = args.u[1], K = args.u[2];
    if (i >= H) return;
    const unsigned int* rm = (const unsigned int*)args.a[2];
    float acc = 0.0f;
    for (unsigned int k = 0; k < K; ++k) {
        unsigned int p = t * K + k;
        unsigned long long r = rm ? rm[p] : p;
        acc += CPF(1)[p] * __bfloat162float(CPB(0)[r * H + i]);
    }
    PF(3)[(unsigned long long)t * H + i] = acc;
}

extern "C" __global__ void ink2_combine_conv(Ink2Args args) {
    unsigned int c = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int H = args.u[0], Km = args.u[1], Kc = args.u[2];
    if (c >= H) return;
    float xt = 0.0f;
    for (unsigned int k = 0; k < Km; ++k) {
        xt += CPF(1)[k] * __bfloat162float(CPB(0)[(unsigned long long)k * H + c]);
    }
    float* st = PF(2);
    const float* cw = CPF(3) + (unsigned long long)c * Kc;
    float hist[8];
    for (unsigned int j = 0; j + 1 < Kc; ++j) hist[j] = st[(unsigned long long)j * H + c];
    hist[Kc - 1] = xt;
    float acc = 0.0f;
    for (unsigned int j = 0; j < Kc; ++j) acc += cw[j] * hist[j];
    float y = __fmul_rn(acc + xt, args.f[0]);
    if (args.a[4]) y = __fadd_rn(CPF(4)[c], y);
    PF(5)[c] = y;
    for (unsigned int j = 0; j + 1 < Kc; ++j) st[(unsigned long long)j * H + c] = hist[j + 1];
}

extern "C" __global__ void ink2_logits(Ink2Args args) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y, V = args.u[1], Vu = args.u[2];
    if (i >= Vu) return;
    unsigned long long o = (unsigned long long)t * V + i;
    float v = args.u[3] ? __bfloat162float(CPB(0)[o]) : CPF(0)[o];
    float c = args.f[0];
    if (c > 0.0f) v = tanhf(v / c) * c;
    PF(1)[(unsigned long long)t * Vu + i] = v;
}

extern "C" __global__ void ink2_ctrl_down(Ink2Args args) {
    __shared__ float red[32];
    __shared__ float xs[2304];
    __shared__ float ms[2304];
    const unsigned int t = blockIdx.x, r0 = blockIdx.y * (blockDim.x >> 5), H = args.u[1], R = args.u[2];
    const unsigned long long z = blockIdx.z;
    const float* x = CPF(0) + z * args.u[3] + (unsigned long long)t * H;
    const float* m = CPF(1) + z * args.u[4] + (unsigned long long)t * H;
    float sx = 0.0f, sm = 0.0f;
    for (unsigned int i = threadIdx.x; i < H; i += blockDim.x) {
        float xv = x[i], mv = m[i];
        xs[i] = xv;
        ms[i] = mv;
        sx += xv * xv;
        sm += mv * mv;
    }
    sx = block_sum(sx, red);
    sm = block_sum(sm, red);
    const float invx = rsqrtf(sx / (float)H + 1e-6f);
    const float invm = rsqrtf(sm / (float)H + 1e-6f);
    const unsigned int wid = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const unsigned int r = r0 + wid;
    if (r >= R) return;
    float ax = 0.0f, am = 0.0f;
    if (args.u[7]) {
        const __nv_bfloat162* wx = (const __nv_bfloat162*)(CPB(2) + z * args.u[5] + (unsigned long long)r * 2 * H);
        const __nv_bfloat162* wm = wx + (H >> 1);
        const unsigned int h2 = H >> 1;
        for (unsigned int i = lane; i < h2; i += 32u) {
            float2 w0 = __bfloat1622float2(wx[i]);
            float2 w1 = __bfloat1622float2(wm[i]);
            ax += w0.x * xs[2 * i] + w0.y * xs[2 * i + 1];
            am += w1.x * ms[2 * i] + w1.y * ms[2 * i + 1];
        }
    } else {
        const float* w = CPF(2) + z * args.u[5] + (unsigned long long)r * 2 * H;
        for (unsigned int i = lane; i < H; i += 32u) {
            ax += w[i] * xs[i];
            am += w[H + i] * ms[i];
        }
    }
    ax = warp_sum(ax);
    am = warp_sum(am);
    if (lane == 0) PF(3)[z * args.u[6] + (unsigned long long)t * R + r] = ax * invx + am * invm;
}

extern "C" __global__ void ink2_ctrl_down_dec(Ink2Args args) {
    __shared__ float red[32];
    const unsigned int r = blockIdx.y, H = args.u[1], R = args.u[2];
    const unsigned long long z = blockIdx.z;
    const float* x = CPF(0) + z * args.u[3];
    const float* m = CPF(1) + z * args.u[4];
    float sx = 0.0f, sm = 0.0f, ax = 0.0f, am = 0.0f;
    if (args.u[7]) {
        const __nv_bfloat162* wx = (const __nv_bfloat162*)(CPB(2) + z * args.u[5] + (unsigned long long)r * 2 * H);
        const __nv_bfloat162* wm = wx + (H >> 1);
        const float2* x2 = (const float2*)x;
        const float2* m2 = (const float2*)m;
        const unsigned int h2 = H >> 1;
        for (unsigned int i = threadIdx.x; i < h2; i += blockDim.x) {
            float2 xv = x2[i], mv = m2[i];
            float2 w0 = __bfloat1622float2(wx[i]);
            float2 w1 = __bfloat1622float2(wm[i]);
            sx += xv.x * xv.x + xv.y * xv.y;
            sm += mv.x * mv.x + mv.y * mv.y;
            ax += w0.x * xv.x + w0.y * xv.y;
            am += w1.x * mv.x + w1.y * mv.y;
        }
    } else {
        const float* w = CPF(2) + z * args.u[5] + (unsigned long long)r * 2 * H;
        for (unsigned int i = threadIdx.x; i < H; i += blockDim.x) {
            float xv = x[i], mv = m[i];
            sx += xv * xv;
            sm += mv * mv;
            ax += w[i] * xv;
            am += w[H + i] * mv;
        }
    }
    sx = block_sum(sx, red);
    sm = block_sum(sm, red);
    ax = block_sum(ax, red);
    am = block_sum(am, red);
    if (threadIdx.x == 0) PF(3)[z * args.u[6] + r] = ax * rsqrtf(sx / (float)H + 1e-6f) + am * rsqrtf(sm / (float)H + 1e-6f);
}

extern "C" __global__ void ink2_ctrl_out(Ink2Args args) {
    __shared__ float d[128];
    unsigned int t = blockIdx.y, H = args.u[1], R = args.u[2];
    const unsigned long long z = blockIdx.z;
    for (unsigned int r = threadIdx.x; r < R; r += blockDim.x) d[r] = CPF(2)[z * args.u[6] + (unsigned long long)t * R + r];
    __syncthreads();
    unsigned int h = blockIdx.x * blockDim.x + threadIdx.x;
    if (h >= H) return;
    float ag = 0.0f, af = 0.0f;
    if (args.u[7]) {
        const __nv_bfloat16* gw = CPB(3) + z * args.u[5];
        const __nv_bfloat16* fw = CPB(4) + z * args.u[5];
        for (unsigned int r = 0; r < R; ++r) {
            float dr = d[r];
            ag += __bfloat162float(gw[(unsigned long long)r * H + h]) * dr;
            af += __bfloat162float(fw[(unsigned long long)r * H + h]) * dr;
        }
    } else {
        const float* gw = CPF(3) + z * args.u[5];
        const float* fw = CPF(4) + z * args.u[5];
        for (unsigned int r = 0; r < R; ++r) {
            ag += gw[(unsigned long long)r * H + h] * d[r];
            af += fw[(unsigned long long)r * H + h] * d[r];
        }
    }
    unsigned long long o = (unsigned long long)t * H + h;
    PF(5)[z * args.u[0] * H + o] = (1.0f - tanhf(af)) * CPF(0)[z * args.u[3] + o] + tanhf(ag) * CPF(1)[z * args.u[4] + o];
}

extern "C" __global__ void ink2_router(Ink2Args args) {
    unsigned int t = blockIdx.x, H = args.u[1], E = args.u[2];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    unsigned int e = blockIdx.y * 8 + wid;
    if (e >= E) return;
    const float* w = CPF(1) + (unsigned long long)e * H;
    const unsigned long long xo = (unsigned long long)t * H;
    float acc = 0.0f;
    if ((H & 3u) == 0u) {
        const float4* w4 = (const float4*)w;
        const unsigned int h4 = H >> 2;
        if (args.u[3]) {
            const __nv_bfloat162* x2 = (const __nv_bfloat162*)(CPB(0) + xo);
            for (unsigned int i = lane; i < h4; i += 32u) {
                float4 wv = w4[i];
                float2 xa = __bfloat1622float2(x2[2 * i]);
                float2 xb = __bfloat1622float2(x2[2 * i + 1]);
                acc += wv.x * xa.x + wv.y * xa.y + wv.z * xb.x + wv.w * xb.y;
            }
        } else {
            const float4* x4 = (const float4*)(CPF(0) + xo);
            for (unsigned int i = lane; i < h4; i += 32u) {
                float4 wv = w4[i], xv = x4[i];
                acc += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
            }
        }
    } else {
        for (unsigned int i = lane; i < H; i += 32) acc += w[i] * ink2_ld(args.a[0], xo + i, args.u[3]);
    }
    acc = warp_sum(acc);
    if (lane == 0) PF(2)[(unsigned long long)t * E + e] = acc;
}

extern "C" __global__ void ink2_mix_part(Ink2Args args) {
    __shared__ float part[8][40];
    unsigned int t = blockIdx.x, b = blockIdx.y, ns = args.u[0], H = args.u[2], nq = args.u[3], B = args.u[4];
    unsigned int nv = ns * (1 + nq), i = b * blockDim.x + threadIdx.x;
    const float* q = CPF(8);
    float acc[40];
    for (unsigned int v = 0; v < nv; ++v) acc[v] = 0.0f;
    if (i < H) {
        float qv[4];
        for (unsigned int j = 0; j < nq; ++j) qv[j] = q[j * H + i];
        for (unsigned int s = 0; s < ns; ++s) {
            float x = CPF(s)[(unsigned long long)t * H + i];
            acc[s * (1 + nq)] += x * x;
            for (unsigned int j = 0; j < nq; ++j) acc[s * (1 + nq) + 1 + j] += x * qv[j];
        }
    }
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, nw = (blockDim.x + 31) >> 5;
    for (unsigned int v = 0; v < nv; ++v) {
        float x = warp_sum(acc[v]);
        if (lane == 0) part[wid][v] = x;
    }
    __syncthreads();
    if (threadIdx.x < nv) {
        float x = 0.0f;
        for (int w = 0; w < nw; ++w) x += part[w][threadIdx.x];
        PF(10)[((unsigned long long)t * B + b) * 40 + threadIdx.x] = x;
    }
}

extern "C" __global__ void ink2_mix_out(Ink2Args args) {
    __shared__ float tot[40];
    __shared__ float prob[4][8];
    __shared__ float inv[8];
    unsigned int t = blockIdx.x, b = blockIdx.y, ns = args.u[0], T = args.u[1], H = args.u[2], nq = args.u[3], B = args.u[4];
    unsigned int nv = ns * (1 + nq);
    if (threadIdx.x < nv) {
        float x = 0.0f;
        for (unsigned int c = 0; c < B; ++c) x += CPF(10)[((unsigned long long)t * B + c) * 40 + threadIdx.x];
        tot[threadIdx.x] = x;
    }
    __syncthreads();
    if (threadIdx.x < nq) {
        unsigned int j = threadIdx.x;
        float m = -INFINITY;
        for (unsigned int s = 0; s < ns; ++s) {
            float iv = rsqrtf(tot[s * (1 + nq)] / (float)H + 1e-6f);
            prob[j][s] = tot[s * (1 + nq) + 1 + j] * iv * rsqrtf((float)H);
            m = fmaxf(m, prob[j][s]);
        }
        float l = 0.0f;
        for (unsigned int s = 0; s < ns; ++s) { float e = expf(prob[j][s] - m); prob[j][s] = e; l += e; }
        for (unsigned int s = 0; s < ns; ++s) prob[j][s] /= l;
    }
    if (threadIdx.x < ns) inv[threadIdx.x] = rsqrtf(tot[threadIdx.x * (1 + nq)] / (float)H + 1e-6f);
    __syncthreads();
    unsigned int i = b * blockDim.x + threadIdx.x;
    if (i >= H) return;
    float xs[8];
    for (unsigned int s = 0; s < ns; ++s) xs[s] = CPF(s)[(unsigned long long)t * H + i] * inv[s];
    for (unsigned int j = 0; j < nq; ++j) {
        float a = 0.0f;
        for (unsigned int s = 0; s < ns; ++s) a += prob[j][s] * xs[s];
        PF(9)[((unsigned long long)j * T + t) * H + i] = a;
    }
}

extern "C" __global__ void ink2_mix_dec(Ink2Args args) {
    __shared__ float part[32][40];
    __shared__ float tot[40];
    __shared__ float prob[4][8];
    __shared__ float inv[8];
    __shared__ float red[32];
    const unsigned int ns = args.u[0], H = args.u[2], nq = args.u[3], fused_rms = args.u[4];
    const unsigned int nv = ns * (1 + nq);
    const unsigned int tid = threadIdx.x;
    const unsigned int lane = tid & 31u, wid = tid >> 5, nw = (blockDim.x + 31u) >> 5;
    float4 xs[8];
    float4 qv[4];
    float acc[40];
    for (unsigned int v = 0; v < nv; ++v) acc[v] = 0.0f;
    const bool valid = (tid * 4u) < H;
    if (valid) {
        const float4* q4 = (const float4*)CPF(8);
        const unsigned int h4 = H >> 2;
        for (unsigned int j = 0; j < nq; ++j) qv[j] = q4[j * h4 + tid];
        for (unsigned int s = 0; s < ns; ++s) {
            float4 x = ((const float4*)CPF(s))[tid];
            xs[s] = x;
            acc[s * (1 + nq)] = x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w;
            for (unsigned int j = 0; j < nq; ++j) {
                acc[s * (1 + nq) + 1 + j] = x.x * qv[j].x + x.y * qv[j].y + x.z * qv[j].z + x.w * qv[j].w;
            }
        }
    }
    for (unsigned int v = 0; v < nv; ++v) {
        float x = warp_sum(acc[v]);
        if (lane == 0) part[wid][v] = x;
    }
    __syncthreads();
    if (tid < nv) {
        float x = 0.0f;
        for (unsigned int w = 0; w < nw; ++w) x += part[w][tid];
        tot[tid] = x;
    }
    __syncthreads();
    if (tid < nq) {
        unsigned int j = tid;
        float m = -INFINITY;
        for (unsigned int s = 0; s < ns; ++s) {
            float iv = rsqrtf(tot[s * (1 + nq)] / (float)H + 1e-6f);
            prob[j][s] = tot[s * (1 + nq) + 1 + j] * iv * rsqrtf((float)H);
            m = fmaxf(m, prob[j][s]);
        }
        float l = 0.0f;
        for (unsigned int s = 0; s < ns; ++s) { float e = expf(prob[j][s] - m); prob[j][s] = e; l += e; }
        for (unsigned int s = 0; s < ns; ++s) prob[j][s] /= l;
    }
    if (tid < ns) inv[tid] = rsqrtf(tot[tid * (1 + nq)] / (float)H + 1e-6f);
    __syncthreads();
    if (fused_rms) {
        float4 a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (valid) {
            for (unsigned int s = 0; s < ns; ++s) {
                float p = prob[0][s] * inv[s];
                a.x += p * xs[s].x;
                a.y += p * xs[s].y;
                a.z += p * xs[s].z;
                a.w += p * xs[s].w;
            }
        }
        float ss = valid ? (a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w) : 0.0f;
        ss = block_sum(ss, red);
        if (valid) {
            float iv = rsqrtf(ss / (float)H + args.f[0]);
            const float4 w = args.a[10] ? ((const float4*)CPF(10))[tid] : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
            __nv_bfloat162 b0 = __floats2bfloat162_rn(a.x * iv * w.x, a.y * iv * w.y);
            __nv_bfloat162 b1 = __floats2bfloat162_rn(a.z * iv * w.z, a.w * iv * w.w);
            __nv_bfloat162* dst = (__nv_bfloat162*)PB(9);
            dst[2 * tid] = b0;
            dst[2 * tid + 1] = b1;
        }
        return;
    }
    if (!valid) return;
    const unsigned int h4 = H >> 2;
    float4* dst = (float4*)PF(9);
    for (unsigned int j = 0; j < nq; ++j) {
        float4 a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (unsigned int s = 0; s < ns; ++s) {
            float p = prob[j][s] * inv[s];
            a.x += p * xs[s].x;
            a.y += p * xs[s].y;
            a.z += p * xs[s].z;
            a.w += p * xs[s].w;
        }
        dst[j * h4 + tid] = a;
    }
}
