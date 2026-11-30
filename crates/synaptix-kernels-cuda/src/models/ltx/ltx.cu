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
