extern "C" __global__ void ink2_qkv(Ink2Args args) {
    __shared__ float red[32];
    unsigned int t = blockIdx.x, vi = blockIdx.y;
    unsigned int nh = args.u[1], nkv = args.u[2], d = args.u[3], dr = args.u[4], cap = args.u[5];
    unsigned int past = args.a[10] ? *(const unsigned int*)args.a[10] : args.u[6];
    unsigned int pos = past + t;
    float tau = 1.0f;
    if (args.u[7]) tau = 1.0f + args.f[3] * logf(fmaxf(1.0f, (float)(pos + 1) / (float)args.u[8]));
    unsigned int i = threadIdx.x;
    if (vi < nh) {
        unsigned long long o = ((unsigned long long)t * nh + vi) * d;
        const unsigned qbf = args.u[12];
        const unsigned long long qi = (unsigned long long)t * (args.u[13] ? args.u[13] : nh * d) + vi * d;
        const unsigned long long ri = (unsigned long long)t * (args.u[13] ? args.u[13] : nh * dr) + vi * dr;
        float v = i < d ? ink2_ld(args.a[0], qi + i, qbf) * CPF(4)[vi * d + i] : 0.0f;
        float n = sqrtf(block_sum(v * v, red));
        float k = fminf(1.0f, args.f[0] / (n + 1e-6f));
        if (i < d) PF(6)[o + i] = v * k * tau;
        unsigned long long orr = ((unsigned long long)t * nh + vi) * dr;
        float r = i < dr ? ink2_ld(args.a[3], ri + i, qbf) * CPF(5)[vi * dr + i] : 0.0f;
        float nr = sqrtf(block_sum(r * r, red));
        float kr = fminf(1.0f, args.f[1] / (nr + 1e-6f));
        if (i < dr) PF(7)[orr + i] = r * kr * tau;
    } else if (vi < nh + nkv) {
        unsigned int h = vi - nh;
        float v = i < d ? CPF(1)[((unsigned long long)t * nkv + h) * d + i] : 0.0f;
        float n = sqrtf(block_sum(v * v, red));
        float k = fminf(1.0f, args.f[0] / (n + 1e-6f));
        unsigned long long row = (unsigned long long)h * cap + (args.u[9] ? pos % args.u[9] : pos);
        if (args.u[11]) {
            unsigned sb;
            unsigned char b = ink2_kv_enc(v * k, args.u[11], sb);
            ((unsigned char*)args.a[8])[row * d + i] = b;
            if ((i & 31u) == 0u) ((unsigned char*)args.a[11])[row * 4 + i / 32] = (unsigned char)sb;
        } else if (i < d) PB(8)[row * d + i] = __float2bfloat16(v * k);
    } else {
        unsigned int h = vi - nh - nkv;
        float v = i < d ? CPF(2)[((unsigned long long)t * nkv + h) * d + i] : 0.0f;
        float ss = block_sum(v * v, red);
        float inv = rsqrtf(ss / (float)d + args.f[2]);
        unsigned long long row = (unsigned long long)h * cap + (args.u[9] ? pos % args.u[9] : pos);
        if (args.u[11]) {
            unsigned sb;
            unsigned char b = ink2_kv_enc(v * inv, args.u[11], sb);
            ((unsigned char*)args.a[9])[row * d + i] = b;
            if ((i & 31u) == 0u) ((unsigned char*)args.a[11])[((unsigned long long)nkv * cap + row) * 4 + i / 32] = (unsigned char)sb;
        } else if (i < d) PB(9)[row * d + i] = __float2bfloat16(v * inv);
    }
}

extern "C" __global__ void ink2_kv_requant(Ink2Args args) {
    unsigned int p = blockIdx.x, h = blockIdx.y, i = threadIdx.x;
    unsigned int capo = args.u[2], capn = args.u[3], d = args.u[4];
    float x = __bfloat162float(CPB(0)[((unsigned long long)h * capo + p) * d + i]);
    unsigned sb;
    unsigned char b = ink2_kv_enc(x, args.u[5], sb);
    unsigned long long row = (unsigned long long)h * capn + p;
    ((unsigned char*)args.a[1])[row * d + i] = b;
    if ((i & 31u) == 0u) ((unsigned char*)args.a[2])[row * (d / 32) + i / 32] = (unsigned char)sb;
}

extern "C" __global__ void ink2_attn(Ink2Args args) {
    __shared__ float sm_m[4], sm_l[4];
    __shared__ float sm_acc[4][128];
    unsigned int t = blockIdx.x, h = blockIdx.y, sp = blockIdx.z;
    unsigned int nh = args.u[1], nkv = args.u[2], d = 128, dr = args.u[4], cap = args.u[5];
    unsigned int window = args.u[7], extent = args.u[8], S = args.u[9] ? args.u[9] : 1;
    unsigned int past = args.a[10] ? *(const unsigned int*)args.a[10] : args.u[6];
    unsigned int pos = past + t;
    unsigned int kvh = h / (nh / nkv);
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    unsigned long long qo = ((unsigned long long)t * nh + h) * d;
    float q[4];
    for (int j = 0; j < 4; ++j) q[j] = CPF(0)[qo + lane * 4 + j] * args.f[0];
    float rr = lane < (int)dr ? CPF(1)[((unsigned long long)t * nh + h) * dr + lane] : 0.0f;
    const float* proj = CPF(2);
    const __nv_bfloat16* kc = CPB(4) + (unsigned long long)kvh * cap * d;
    const __nv_bfloat16* vc = CPB(5) + (unsigned long long)kvh * cap * d;
    const unsigned fmt = args.u[11];
    const unsigned char* k8 = (const unsigned char*)args.a[4] + (unsigned long long)kvh * cap * d;
    const unsigned char* v8 = (const unsigned char*)args.a[5] + (unsigned long long)kvh * cap * d;
    const unsigned char* ks8 = fmt ? (const unsigned char*)args.a[11] + (unsigned long long)kvh * cap * 4 : nullptr;
    const unsigned char* vs8 = fmt ? ks8 + (unsigned long long)nkv * cap * 4 : nullptr;
    unsigned int lo0 = (window && pos + 1 > window) ? pos + 1 - window : 0;
    unsigned int len = pos + 1 - lo0, chunk = (len + S - 1) / S;
    unsigned int lo = lo0 + sp * chunk, hi = min(lo + chunk, pos + 1);
    float m = -INFINITY, l = 0.0f, acc[4] = {0.f, 0.f, 0.f, 0.f};

    uint2 kw = make_uint2(0u, 0u), vw = kw;
    unsigned ksb = 0, vsb = 0;
    float pj = 0.0f;
    auto fetch = [&](unsigned j) {
        unsigned long long jr = args.u[10] ? j % args.u[10] : j;
        if (fmt) {
            kw.x = *(const unsigned*)(k8 + jr * d + lane * 4);
            vw.x = *(const unsigned*)(v8 + jr * d + lane * 4);
            ksb = ks8[jr * 4 + (lane >> 3)];
            vsb = vs8[jr * 4 + (lane >> 3)];
        } else {
            kw = *(const uint2*)(kc + jr * d + lane * 4);
            vw = *(const uint2*)(vc + jr * d + lane * 4);
        }
        unsigned dist = pos - j;
        pj = (dist < extent && lane < (int)dr) ? proj[(unsigned long long)lane * extent + dist] : 0.0f;
    };
    if (lo + wid < hi) fetch(lo + wid);
    for (unsigned int j = lo + wid; j < hi; j += 4) {
        const uint2 kc0 = kw, vc0 = vw;
        const unsigned ks0 = ksb, vs0 = vsb;
        const float pj0 = pj;
        if (j + 4 < hi) fetch(j + 4);
        float kf[4], vf[4];
        if (fmt) {
            ink2_kv_dec4(kc0.x, fmt, ink2_e8m0(ks0), kf);
        } else {
            float2 k01 = __bfloat1622float2(*(const __nv_bfloat162*)&kc0.x);
            float2 k23 = __bfloat1622float2(*(const __nv_bfloat162*)&kc0.y);
            kf[0] = k01.x; kf[1] = k01.y; kf[2] = k23.x; kf[3] = k23.y;
        }
        float part = q[0] * kf[0] + q[1] * kf[1] + q[2] * kf[2] + q[3] * kf[3];
        unsigned int dist = pos - j;
        if (dist < extent && lane < (int)dr) part += rr * pj0;
        float s = warp_sum(part);
        float mn = fmaxf(m, s);
        float corr = expf(m - mn), p = expf(s - mn);
        if (fmt) {
            ink2_kv_dec4(vc0.x, fmt, ink2_e8m0(vs0), vf);
        } else {
            float2 v01 = __bfloat1622float2(*(const __nv_bfloat162*)&vc0.x);
            float2 v23 = __bfloat1622float2(*(const __nv_bfloat162*)&vc0.y);
            vf[0] = v01.x; vf[1] = v01.y; vf[2] = v23.x; vf[3] = v23.y;
        }
        acc[0] = acc[0] * corr + p * vf[0];
        acc[1] = acc[1] * corr + p * vf[1];
        acc[2] = acc[2] * corr + p * vf[2];
        acc[3] = acc[3] * corr + p * vf[3];
        l = l * corr + p;
        m = mn;
    }
    if (lane == 0) { sm_m[wid] = m; sm_l[wid] = l; }
    for (int j = 0; j < 4; ++j) sm_acc[wid][lane * 4 + j] = acc[j];
    __syncthreads();
    unsigned int i = threadIdx.x;
    if (S > 1) {
        float M = -INFINITY;
        for (int w = 0; w < 4; ++w) if (sm_l[w] > 0.0f) M = fmaxf(M, sm_m[w]);
        float L = 0.0f, o = 0.0f;
        for (int w = 0; w < 4; ++w) if (sm_l[w] > 0.0f) { float c = expf(sm_m[w] - M); L += sm_l[w] * c; o += sm_acc[w][i] * c; }
        float* pp = PF(8) + (((unsigned long long)t * nh + h) * S + sp) * 130;
        pp[2 + i] = o;
        if (i == 0) { pp[0] = M; pp[1] = L; }
        return;
    }
    float sink = ink2_ld(args.a[3], (unsigned long long)t * (args.u[13] ? args.u[13] : nh) + h, args.u[12]);
    float M = sink;
    for (int w = 0; w < 4; ++w) if (sm_l[w] > 0.0f) M = fmaxf(M, sm_m[w]);
    float L = expf(sink - M);
    for (int w = 0; w < 4; ++w) if (sm_l[w] > 0.0f) L += sm_l[w] * expf(sm_m[w] - M);
    float o = 0.0f;
    for (int w = 0; w < 4; ++w) if (sm_l[w] > 0.0f) o += sm_acc[w][i] * expf(sm_m[w] - M);
    o /= L;
    float g = ink2_ld(args.a[6], (unsigned long long)t * (args.u[13] ? args.u[13] : nh * d) + h * d + i, args.u[12]);
    PF(7)[(unsigned long long)t * nh * d + h * d + i] = o * sigm(g);
}

extern "C" __global__ void ink2_attn_gqa(Ink2Args args) {
    __shared__ float sm_m[3][4], sm_l[3][4];
    __shared__ float sm_acc[3][4][128];
    const unsigned int t = blockIdx.x, kvh = blockIdx.y, sp = blockIdx.z;
    const unsigned int nh = args.u[1], nkv = args.u[2], gqa = nh / nkv;
    const unsigned int d = 128, dr = args.u[4], cap = args.u[5];
    const unsigned int window = args.u[7], extent = args.u[8], S = args.u[9] ? args.u[9] : 1;
    const unsigned int past = args.a[10] ? *(const unsigned int*)args.a[10] : args.u[6];
    const unsigned int pos = past + t;
    const unsigned int h0 = kvh * gqa;
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    float q[3][4];
    float rr[3];
    #pragma unroll
    for (unsigned int g = 0; g < 3; ++g) {
        if (g < gqa) {
            unsigned long long qo = ((unsigned long long)t * nh + (h0 + g)) * d;
            #pragma unroll
            for (int j = 0; j < 4; ++j) q[g][j] = CPF(0)[qo + lane * 4 + j] * args.f[0];
            rr[g] = lane < (int)dr ? CPF(1)[((unsigned long long)t * nh + (h0 + g)) * dr + lane] : 0.0f;
        }
    }
    const float* proj = CPF(2);
    const __nv_bfloat16* kc = CPB(4) + (unsigned long long)kvh * cap * d;
    const __nv_bfloat16* vc = CPB(5) + (unsigned long long)kvh * cap * d;
    const unsigned fmt = args.u[11];
    const unsigned char* k8 = (const unsigned char*)args.a[4] + (unsigned long long)kvh * cap * d;
    const unsigned char* v8 = (const unsigned char*)args.a[5] + (unsigned long long)kvh * cap * d;
    const unsigned char* ks8 = fmt ? (const unsigned char*)args.a[11] + (unsigned long long)kvh * cap * 4 : nullptr;
    const unsigned char* vs8 = fmt ? ks8 + (unsigned long long)nkv * cap * 4 : nullptr;
    const unsigned int lo0 = (window && pos + 1 > window) ? pos + 1 - window : 0;
    const unsigned int len = pos + 1 - lo0, chunk = (len + S - 1) / S;
    const unsigned int lo = lo0 + sp * chunk, hi = min(lo + chunk, pos + 1);
    float m[3], l[3], acc[3][4];
    #pragma unroll
    for (int g = 0; g < 3; ++g) {
        m[g] = -INFINITY;
        l[g] = 0.0f;
        acc[g][0] = acc[g][1] = acc[g][2] = acc[g][3] = 0.0f;
    }
    uint2 kw = make_uint2(0u, 0u), vw = kw;
    unsigned ksb = 0, vsb = 0;
    float pj = 0.0f;
    auto fetch = [&](unsigned j) {
        unsigned long long jr = args.u[10] ? j % args.u[10] : j;
        if (fmt) {
            kw.x = *(const unsigned*)(k8 + jr * d + lane * 4);
            vw.x = *(const unsigned*)(v8 + jr * d + lane * 4);
            ksb = ks8[jr * 4 + (lane >> 3)];
            vsb = vs8[jr * 4 + (lane >> 3)];
        } else {
            kw = *(const uint2*)(kc + jr * d + lane * 4);
            vw = *(const uint2*)(vc + jr * d + lane * 4);
        }
        unsigned dist = pos - j;
        pj = (dist < extent && lane < (int)dr) ? proj[(unsigned long long)lane * extent + dist] : 0.0f;
    };
    if (lo + wid < hi) fetch(lo + wid);
    for (unsigned int j = lo + wid; j < hi; j += 4) {
        const uint2 kc0 = kw, vc0 = vw;
        const unsigned ks0 = ksb, vs0 = vsb;
        const float pj0 = pj;
        if (j + 4 < hi) fetch(j + 4);
        float kf[4], vf[4];
        if (fmt) {
            ink2_kv_dec4(kc0.x, fmt, ink2_e8m0(ks0), kf);
            ink2_kv_dec4(vc0.x, fmt, ink2_e8m0(vs0), vf);
        } else {
            float2 k01 = __bfloat1622float2(*(const __nv_bfloat162*)&kc0.x);
            float2 k23 = __bfloat1622float2(*(const __nv_bfloat162*)&kc0.y);
            kf[0] = k01.x; kf[1] = k01.y; kf[2] = k23.x; kf[3] = k23.y;
            float2 v01 = __bfloat1622float2(*(const __nv_bfloat162*)&vc0.x);
            float2 v23 = __bfloat1622float2(*(const __nv_bfloat162*)&vc0.y);
            vf[0] = v01.x; vf[1] = v01.y; vf[2] = v23.x; vf[3] = v23.y;
        }
        const unsigned int dist = pos - j;
        const bool has_bias = (dist < extent && lane < (int)dr);
        #pragma unroll
        for (unsigned int g = 0; g < 3; ++g) {
            if (g < gqa) {
                float part = q[g][0] * kf[0] + q[g][1] * kf[1] + q[g][2] * kf[2] + q[g][3] * kf[3];
                if (has_bias) part += rr[g] * pj0;
                float s = warp_sum(part);
                float mn = fmaxf(m[g], s);
                float corr = expf(m[g] - mn), p = expf(s - mn);
                acc[g][0] = acc[g][0] * corr + p * vf[0];
                acc[g][1] = acc[g][1] * corr + p * vf[1];
                acc[g][2] = acc[g][2] * corr + p * vf[2];
                acc[g][3] = acc[g][3] * corr + p * vf[3];
                l[g] = l[g] * corr + p;
                m[g] = mn;
            }
        }
    }
    for (unsigned int g = 0; g < gqa; ++g) {
        if (lane == 0) { sm_m[g][wid] = m[g]; sm_l[g][wid] = l[g]; }
        for (int j = 0; j < 4; ++j) sm_acc[g][wid][lane * 4 + j] = acc[g][j];
    }
    __syncthreads();
    const unsigned int i = threadIdx.x;
    for (unsigned int g = 0; g < gqa; ++g) {
        const unsigned int h = h0 + g;
        if (S > 1) {
            float M = -INFINITY;
            for (int w = 0; w < 4; ++w) if (sm_l[g][w] > 0.0f) M = fmaxf(M, sm_m[g][w]);
            float L = 0.0f, o = 0.0f;
            for (int w = 0; w < 4; ++w) if (sm_l[g][w] > 0.0f) { float c = expf(sm_m[g][w] - M); L += sm_l[g][w] * c; o += sm_acc[g][w][i] * c; }
            float* pp = PF(8) + (((unsigned long long)t * nh + h) * S + sp) * 130;
            pp[2 + i] = o;
            if (i == 0) { pp[0] = M; pp[1] = L; }
        } else {
            float sink = ink2_ld(args.a[3], (unsigned long long)t * (args.u[13] ? args.u[13] : nh) + h, args.u[12]);
            float M = sink;
            for (int w = 0; w < 4; ++w) if (sm_l[g][w] > 0.0f) M = fmaxf(M, sm_m[g][w]);
            float L = expf(sink - M);
            for (int w = 0; w < 4; ++w) if (sm_l[g][w] > 0.0f) L += sm_l[g][w] * expf(sm_m[g][w] - M);
            float o = 0.0f;
            for (int w = 0; w < 4; ++w) if (sm_l[g][w] > 0.0f) o += sm_acc[g][w][i] * expf(sm_m[g][w] - M);
            o /= L;
            float gt = ink2_ld(args.a[6], (unsigned long long)t * (args.u[13] ? args.u[13] : nh * d) + h * d + i, args.u[12]);
            PF(7)[(unsigned long long)t * nh * d + h * d + i] = o * sigm(gt);
        }
    }
}

#define FA_BM 64
#define FA_BN 32
#define FA_LD 136
#define FA_PD 96
#define FA_PLD 24
#define FA_BLD 52
#define FA_L2E 1.4426950408889634f
#define FA_LN2 0.6931471805599453f

__device__ __forceinline__ void ink2_mma(float* c, const unsigned* a, unsigned b0, unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void ink2_split2(float x0, float x1, unsigned& hi, unsigned& lo) {
    __nv_bfloat162 h = __floats2bfloat162_rn(x0, x1);
    float2 hf = __bfloat1622float2(h);
    __nv_bfloat162 l = __floats2bfloat162_rn(x0 - hf.x, x1 - hf.y);
    hi = *(unsigned*)&h;
    lo = *(unsigned*)&l;
}

__device__ __forceinline__ unsigned ink2_smem(const void* p) {
    unsigned r;
    asm("{ .reg .u64 t; cvta.to.shared.u64 t, %1; cvt.u32.u64 %0, t; }" : "=r"(r) : "l"(p));
    return r;
}

__device__ __forceinline__ void ink2_cp16(unsigned dst, const void* src, bool ok) {

    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(ok ? 16 : 0));
}

__device__ __forceinline__ void ink2_ldm4(unsigned* r, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}

__device__ __forceinline__ void ink2_ldm4t(unsigned* r, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}

extern "C" __global__ void __launch_bounds__(128, 2) ink2_attn_fa(Ink2Args args) {
    __shared__ __align__(16) __nv_bfloat16 ks[FA_BN * FA_LD];
    __shared__ __align__(16) __nv_bfloat16 vs[FA_BN * FA_LD];
    __shared__ __align__(16) __nv_bfloat16 prh[FA_PD * FA_PLD];
    __shared__ __align__(16) __nv_bfloat16 prl[FA_PD * FA_PLD];
    __shared__ __align__(16) float btab[4][16 * FA_BLD];
    const unsigned T = args.u[0], nh = args.u[1], nkv = args.u[2], cap = args.u[5];
    const unsigned window = args.u[7], extent = args.u[8], S = args.u[9] > 1 ? args.u[9] : 1u, ring = args.u[10];
    const unsigned h = blockIdx.y, kvh = h / (nh / nkv), z = blockIdx.z;
    const unsigned past = args.a[10] ? *(const unsigned int*)args.a[10] : args.u[6];
    const unsigned t0 = blockIdx.x * FA_BM;
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, tg = lane & 3;
    const unsigned wrow = t0 + w * 16;
    const unsigned ta = wrow + g, tb = ta + 8;
    const bool va = ta < T, vb = tb < T;
    const unsigned pa = past + ta, pb = past + tb;

    const unsigned tlast = min(t0 + FA_BM, T) - 1u;
    const unsigned kend = past + tlast + 1u;
    const unsigned kbeg = (window && past + t0 + 1u > window) ? past + t0 + 1u - window : 0u;
    const unsigned tile0 = kbeg / FA_BN, tile1 = (kend + FA_BN - 1u) / FA_BN;
    const unsigned per = (tile1 - tile0 + S - 1u) / S;
    const unsigned my0 = tile0 + z * per, my1 = min(my0 + per, tile1);

    unsigned qh[8][4], rh[4], rl[4];
    {
        const float qs = args.f[0] * FA_L2E;
        const float* q = CPF(0);
        #pragma unroll
        for (int kq = 0; kq < 8; ++kq) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                unsigned row = (r & 1) ? tb : ta;
                unsigned col = kq * 16 + 2 * tg + ((r & 2) ? 8 : 0);
                float2 x = make_float2(0.0f, 0.0f);
                if (row < T) x = *(const float2*)(q + ((unsigned long long)row * nh + h) * 128 + col);
                __nv_bfloat162 b2 = __floats2bfloat162_rn(x.x * qs, x.y * qs);
                qh[kq][r] = *(unsigned*)&b2;
            }
        }
        const float* rr = CPF(1);
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            unsigned row = (r & 1) ? tb : ta;
            unsigned col = 2 * tg + ((r & 2) ? 8 : 0);
            float2 x = make_float2(0.0f, 0.0f);
            if (row < T) x = *(const float2*)(rr + ((unsigned long long)row * nh + h) * 16 + col);
            ink2_split2(x.x * FA_L2E, x.y * FA_L2E, rh[r], rl[r]);
        }
    }
    float o[16][4];
    #pragma unroll
    for (int i = 0; i < 16; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.0f;
    float ma = -INFINITY, mb = -INFINITY, la = 0.0f, lb = 0.0f;
    const __nv_bfloat16* kc = CPB(4) + (unsigned long long)kvh * cap * 128;
    const __nv_bfloat16* vc = CPB(5) + (unsigned long long)kvh * cap * 128;
    const unsigned fmt = args.u[11];
    const unsigned char* k8 = (const unsigned char*)args.a[4] + (unsigned long long)kvh * cap * 128;
    const unsigned char* v8 = (const unsigned char*)args.a[5] + (unsigned long long)kvh * cap * 128;
    const unsigned char* ks8 = fmt ? (const unsigned char*)args.a[11] + (unsigned long long)kvh * cap * 4 : nullptr;
    const unsigned char* vs8 = fmt ? ks8 + (unsigned long long)nkv * cap * 4 : nullptr;
    const float* proj = CPF(2);
    float* bt = btab[w];

    const unsigned wlast = wrow < T ? min(wrow + 15u, T - 1u) : 0u;

    for (unsigned kt = my0; kt < my1; ++kt) {
        const unsigned j0 = kt * FA_BN;
        __syncthreads();
        if (fmt) {

            for (int i = tid; i < FA_BN * 8; i += 128) {
                int r = i >> 3, c = (i & 7) * 16;
                unsigned j = j0 + r;
                uint4 kw = make_uint4(0u, 0u, 0u, 0u), vw = kw;
                float kscl = 0.0f, vscl = 0.0f;
                if (j < kend) {
                    unsigned long long jr = ring ? j % ring : j;
                    kw = *(const uint4*)(k8 + jr * 128 + c);
                    vw = *(const uint4*)(v8 + jr * 128 + c);
                    kscl = ink2_e8m0(ks8[jr * 4 + (c >> 5)]);
                    vscl = ink2_e8m0(vs8[jr * 4 + (c >> 5)]);
                }
                const unsigned kws[4] = {kw.x, kw.y, kw.z, kw.w}, vws[4] = {vw.x, vw.y, vw.z, vw.w};
                unsigned kb[8], vb[8];
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    float y[4];
                    ink2_kv_dec4(kws[u], fmt, kscl, y);
                    __nv_bfloat162 a0 = __floats2bfloat162_rn(y[0], y[1]), a1 = __floats2bfloat162_rn(y[2], y[3]);
                    kb[2 * u] = *(unsigned*)&a0;
                    kb[2 * u + 1] = *(unsigned*)&a1;
                    ink2_kv_dec4(vws[u], fmt, vscl, y);
                    a0 = __floats2bfloat162_rn(y[0], y[1]);
                    a1 = __floats2bfloat162_rn(y[2], y[3]);
                    vb[2 * u] = *(unsigned*)&a0;
                    vb[2 * u + 1] = *(unsigned*)&a1;
                }
                uint4* kd = (uint4*)(ks + r * FA_LD + c);
                uint4* vd = (uint4*)(vs + r * FA_LD + c);
                kd[0] = make_uint4(kb[0], kb[1], kb[2], kb[3]);
                kd[1] = make_uint4(kb[4], kb[5], kb[6], kb[7]);
                vd[0] = make_uint4(vb[0], vb[1], vb[2], vb[3]);
                vd[1] = make_uint4(vb[4], vb[5], vb[6], vb[7]);
            }
        } else {
            for (int i = tid; i < FA_BN * 16; i += 128) {
                int r = i >> 4, c = (i & 15) * 8;
                unsigned j = j0 + r;
                bool ok = j < kend;
                unsigned long long jr = ok ? (ring ? j % ring : j) : 0ull;
                ink2_cp16(ink2_smem(ks + r * FA_LD + c), kc + jr * 128 + c, ok);
                ink2_cp16(ink2_smem(vs + r * FA_LD + c), vc + jr * 128 + c, ok);
            }
        }
        asm volatile("cp.async.commit_group;\n");

        const int base0 = (int)(past + t0) - (int)(j0 + FA_BN - 1);
        const bool near_blk = base0 < (int)extent;
        if (near_blk) {
            for (int i = tid; i < FA_PD * 16; i += 128) {
                int ch = i / FA_PD, di = i - ch * FA_PD, dist = base0 + di;
                float v = (dist >= 0 && dist < (int)extent) ? proj[(unsigned long long)ch * extent + dist] : 0.0f;
                __nv_bfloat16 hv = __float2bfloat16_rn(v);
                prh[di * FA_PLD + ch] = hv;
                prl[di * FA_PLD + ch] = __float2bfloat16_rn(v - __bfloat162float(hv));
            }
        }
        asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();

        if (wrow >= T || j0 > past + wlast) continue;
        if (window && (int)(past + wrow) - (int)(j0 + FA_BN - 1) >= (int)window) continue;

        float s[4][4];
        #pragma unroll
        for (int n = 0; n < 4; ++n) s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.0f;
        #pragma unroll
        for (int kp = 0; kp < 4; ++kp) {
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                unsigned kb[4];
                ink2_ldm4(kb, ink2_smem(ks + (n * 8 + (lane & 7)) * FA_LD + kp * 32 + (lane >> 3) * 8));
                ink2_mma(s[n], qh[2 * kp], kb[0], kb[1]);
                ink2_mma(s[n], qh[2 * kp + 1], kb[2], kb[3]);
            }
        }

        const int base_w = base0 + w * 16;
        if (base_w < (int)extent) {
            #pragma unroll
            for (int nt = 0; nt < 6; ++nt) {
                float c4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                const int pr = (w * 16 + nt * 8 + g) * FA_PLD + 2 * tg;
                unsigned bh0 = *(const unsigned*)(prh + pr), bh1 = *(const unsigned*)(prh + pr + 8);
                unsigned bl0 = *(const unsigned*)(prl + pr), bl1 = *(const unsigned*)(prl + pr + 8);
                ink2_mma(c4, rl, bh0, bh1);
                ink2_mma(c4, rh, bl0, bl1);
                ink2_mma(c4, rh, bh0, bh1);
                *(float2*)(bt + g * FA_BLD + nt * 8 + 2 * tg) = make_float2(c4[0], c4[1]);
                *(float2*)(bt + (g + 8) * FA_BLD + nt * 8 + 2 * tg) = make_float2(c4[2], c4[3]);
            }
            __syncwarp();
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                #pragma unroll
                for (int e = 0; e < 2; ++e) {
                    int c = n * 8 + 2 * tg + e;
                    s[n][e] += bt[g * FA_BLD + g + (FA_BN - 1) - c];
                    s[n][2 + e] += bt[(g + 8) * FA_BLD + g + 8 + (FA_BN - 1) - c];
                }
            }
            __syncwarp();
        }

        const bool full = (wrow + 15u < T) && (j0 + FA_BN - 1u <= past + wrow) &&
                          (!window || (int)(past + wrow + 15u) - (int)j0 < (int)window);
        if (!full) {
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                #pragma unroll
                for (int e = 0; e < 2; ++e) {
                    unsigned j = j0 + n * 8 + 2 * tg + e;
                    if (!va || j > pa || (window && pa - j >= window)) s[n][e] = -INFINITY;
                    if (!vb || j > pb || (window && pb - j >= window)) s[n][2 + e] = -INFINITY;
                }
            }
        }

        float mxa = -INFINITY, mxb = -INFINITY;
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            mxa = fmaxf(mxa, fmaxf(s[n][0], s[n][1]));
            mxb = fmaxf(mxb, fmaxf(s[n][2], s[n][3]));
        }
        mxa = fmaxf(mxa, __shfl_xor_sync(0xffffffffu, mxa, 1));
        mxa = fmaxf(mxa, __shfl_xor_sync(0xffffffffu, mxa, 2));
        mxb = fmaxf(mxb, __shfl_xor_sync(0xffffffffu, mxb, 1));
        mxb = fmaxf(mxb, __shfl_xor_sync(0xffffffffu, mxb, 2));
        const float mna = fmaxf(ma, mxa), mnb = fmaxf(mb, mxb);
        const float ca = mna == -INFINITY ? 1.0f : exp2f(ma - mna);
        const float cb = mnb == -INFINITY ? 1.0f : exp2f(mb - mnb);
        float sa = 0.0f, sb = 0.0f;
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            #pragma unroll
            for (int e = 0; e < 2; ++e) {
                float p0 = mna == -INFINITY ? 0.0f : exp2f(s[n][e] - mna);
                float p1 = mnb == -INFINITY ? 0.0f : exp2f(s[n][2 + e] - mnb);
                s[n][e] = p0;
                s[n][2 + e] = p1;
                sa += p0;
                sb += p1;
            }
        }
        sa += __shfl_xor_sync(0xffffffffu, sa, 1);
        sa += __shfl_xor_sync(0xffffffffu, sa, 2);
        sb += __shfl_xor_sync(0xffffffffu, sb, 1);
        sb += __shfl_xor_sync(0xffffffffu, sb, 2);
        la = la * ca + sa;
        lb = lb * cb + sb;
        ma = mna;
        mb = mnb;

        unsigned ph[2][4];
        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            __nv_bfloat162 b0 = __floats2bfloat162_rn(s[2 * kk][0], s[2 * kk][1]);
            __nv_bfloat162 b1 = __floats2bfloat162_rn(s[2 * kk][2], s[2 * kk][3]);
            __nv_bfloat162 b2 = __floats2bfloat162_rn(s[2 * kk + 1][0], s[2 * kk + 1][1]);
            __nv_bfloat162 b3 = __floats2bfloat162_rn(s[2 * kk + 1][2], s[2 * kk + 1][3]);
            ph[kk][0] = *(unsigned*)&b0;
            ph[kk][1] = *(unsigned*)&b1;
            ph[kk][2] = *(unsigned*)&b2;
            ph[kk][3] = *(unsigned*)&b3;
        }
        #pragma unroll
        for (int np = 0; np < 8; ++np) {
            float pv[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
            #pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                unsigned vb4[4];
                ink2_ldm4t(vb4, ink2_smem(vs + (kk * 16 + (lane & 15)) * FA_LD + np * 16 + (lane >> 4) * 8));
                ink2_mma(pv[0], ph[kk], vb4[0], vb4[1]);
                ink2_mma(pv[1], ph[kk], vb4[2], vb4[3]);
            }
            #pragma unroll
            for (int x = 0; x < 2; ++x) {
                o[2 * np + x][0] = fmaf(o[2 * np + x][0], ca, pv[x][0]);
                o[2 * np + x][1] = fmaf(o[2 * np + x][1], ca, pv[x][1]);
                o[2 * np + x][2] = fmaf(o[2 * np + x][2], cb, pv[x][2]);
                o[2 * np + x][3] = fmaf(o[2 * np + x][3], cb, pv[x][3]);
            }
        }
    }

    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        const unsigned t = half ? tb : ta;
        if (t >= T) continue;
        const float m = half ? mb : ma, l = half ? lb : la;
        const int oi = half ? 2 : 0;
        if (S > 1) {
            float* d = PF(8) + (((unsigned long long)t * nh + h) * S + z) * 130;
            #pragma unroll
            for (int nd = 0; nd < 16; ++nd)
                *(float2*)(d + 2 + nd * 8 + 2 * tg) = make_float2(o[nd][oi], o[nd][oi + 1]);
            if (tg == 0) { d[0] = l > 0.0f ? m * FA_LN2 : -INFINITY; d[1] = l; }
        } else {
            const float sk = ink2_ld(args.a[3], (unsigned long long)t * (args.u[13] ? args.u[13] : nh) + h, args.u[12]) * FA_L2E;
            const float M = l > 0.0f ? fmaxf(m, sk) : sk;
            const float c = l > 0.0f ? exp2f(m - M) : 0.0f;
            const float inv = c / (l * c + exp2f(sk - M));
            const unsigned long long gt = (unsigned long long)t * (args.u[13] ? args.u[13] : nh * 128) + h * 128;
            float* out = PF(7) + (unsigned long long)t * nh * 128 + h * 128;
            #pragma unroll
            for (int nd = 0; nd < 16; ++nd) {
                int col = nd * 8 + 2 * tg;
                float2 gg = make_float2(ink2_ld(args.a[6], gt + col, args.u[12]), ink2_ld(args.a[6], gt + col + 1, args.u[12]));
                *(float2*)(out + col) = make_float2(o[nd][oi] * inv * sigm(gg.x), o[nd][oi + 1] * inv * sigm(gg.y));
            }
        }
    }
}

extern "C" __global__ void ink2_attn_merge(Ink2Args args) {
    unsigned int t = blockIdx.x, h = blockIdx.y, nh = args.u[1], S = args.u[9], d = 128, i = threadIdx.x;
    const float* pp = CPF(8) + ((unsigned long long)t * nh + h) * S * 130;
    float sink = ink2_ld(args.a[3], (unsigned long long)t * (args.u[13] ? args.u[13] : nh) + h, args.u[12]);
    float M = sink;
    for (unsigned int s = 0; s < S; ++s) if (pp[s * 130 + 1] > 0.0f) M = fmaxf(M, pp[s * 130]);
    float L = expf(sink - M), o = 0.0f;
    for (unsigned int s = 0; s < S; ++s) {
        float ls = pp[s * 130 + 1];
        if (ls > 0.0f) { float c = expf(pp[s * 130] - M); L += ls * c; o += pp[s * 130 + 2 + i] * c; }
    }
    o /= L;
    float g = ink2_ld(args.a[6], (unsigned long long)t * (args.u[13] ? args.u[13] : nh * d) + h * d + i, args.u[12]);
    PF(7)[(unsigned long long)t * nh * d + h * d + i] = o * sigm(g);
}
