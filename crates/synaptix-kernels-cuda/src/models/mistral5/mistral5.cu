// Ядра Mistral 5 (Nano / Mistral Large 5). Аргументы — Hy4Args из common.cuh:
// a[] — адреса, f[] — числа с плавающей точкой, u[] — целые.

// ── Широкий остаток ────────────────────────────────────────────────────────
// Потоки x [T, S, H] F32. Чтение: mix = Σ_s f_s·x_s, затем RMSNorm с весом.
// a0 x, a1 out (kind u3), a2 norm_w F32 [H] (0 — без нормы), a3 factors F32 [S]
// f0 eps; u0 T, u1 H, u2 S, u3 kind выхода.
// Блок — токен, 1024 нити; смесь потоков держится в регистрах (до 4 значений
// на нить, H ≤ 4096), так что каждый поток читается один раз.
#define WIDE_MAXV 4
extern "C" __global__ void __launch_bounds__(1024) mistral5_wide_read(Hy4Args args) {
    __shared__ float red[32];
    const unsigned t = blockIdx.x, H = args.u[1], S = args.u[2];
    const float* x = (const float*)args.a[0] + (size_t)t * S * H;
    const float* fac = (const float*)args.a[3];
    const float* nw = (const float*)args.a[2];
    float m[WIDE_MAXV];
    float ss = 0.0f;
#pragma unroll
    for (unsigned k = 0; k < WIDE_MAXV; ++k) {
        const unsigned i = threadIdx.x + k * blockDim.x;
        float v = 0.0f;
        if (i < H)
            for (unsigned s = 0; s < S; ++s) v += fac[s] * x[(size_t)s * H + i];
        m[k] = v;
        ss += v * v;
    }
    const float inv = nw ? rsqrtf(block_sum(ss, red) / (float)H + args.f[0]) : 1.0f;
#pragma unroll
    for (unsigned k = 0; k < WIDE_MAXV; ++k) {
        const unsigned i = threadIdx.x + k * blockDim.x;
        if (i < H) st_any(args.a[1], (size_t)t * H + i, args.u[3], nw ? m[k] * inv * nw[i] : m[k]);
    }
}

// Запись: x_s = x_s·ret_s + (u + u2)·wr_s на месте.
// a0 x, a1 u (kind u3), a2 u2 (kind u4, 0 — нет), a3 coef F32 [2S] (wr, ret).
// u0 T, u1 H, u2 S.
// Сетка (T, ⌈H/256⌉): по элементу на нить.
extern "C" __global__ void mistral5_wide_write(Hy4Args args) {
    const unsigned t = blockIdx.x, H = args.u[1], S = args.u[2];
    float* x = (float*)args.a[0] + (size_t)t * S * H;
    const float* c = (const float*)args.a[3];
    for (unsigned i = blockIdx.y * blockDim.x + threadIdx.x; i < H; i += gridDim.y * blockDim.x) {
        float u = ld_any(args.a[1], (size_t)t * H + i, args.u[3]);
        if (args.a[2]) u += ld_any(args.a[2], (size_t)t * H + i, args.u[4]);
        for (unsigned s = 0; s < S; ++s) {
            float* p = x + (size_t)s * H + i;
            *p = *p * c[S + s] + u * c[s];
        }
    }
}

// Эмбеддинг в потоки: x_s = e для всех s. a0 e F32 [T, H], a1 x [T, S, H].
extern "C" __global__ void mistral5_wide_init(Hy4Args args) {
    const unsigned t = blockIdx.x, H = args.u[1], S = args.u[2];
    const float* e = (const float*)args.a[0] + (size_t)t * H;
    float* x = (float*)args.a[1] + (size_t)t * S * H;
    for (unsigned i = blockIdx.y * blockDim.x + threadIdx.x; i < H; i += gridDim.y * blockDim.x) {
        const float v = e[i];
        for (unsigned s = 0; s < S; ++s) x[(size_t)s * H + i] = v;
    }
}

// ── Причинная свёртка GDP ─────────────────────────────────────────────────
// in [T, C] (kind u3), w [C, K] F32, state [K-1, C] F32 (прежние входы,
// старший — последний), out [T, C] F32 = silu(conv). Состояние обновляется.
// u0 T, u1 C, u2 K.
extern "C" __global__ void mistral5_conv_silu(Hy4Args args) {
    const unsigned c = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned T = args.u[0], C = args.u[1], K = args.u[2];
    if (c >= C) return;
    const float* w = (const float*)args.a[1] + (size_t)c * K;
    float* st = (float*)args.a[2];
    float* out = (float*)args.a[3];
    float hist[8];
    for (unsigned j = 0; j + 1 < K; ++j) hist[j] = st[(size_t)j * C + c];
    for (unsigned t = 0; t < T; ++t) {
        const float xv = ld_any(args.a[0], (size_t)t * C + c, args.u[3]);
        float acc = w[K - 1] * xv;
        for (unsigned j = 0; j + 1 < K; ++j) acc += w[j] * hist[j];
        for (unsigned j = 0; j + 2 < K; ++j) hist[j] = hist[j + 1];
        if (K > 1) hist[K - 2] = xv;
        out[(size_t)t * C + c] = acc / (1.0f + __expf(-acc));
        // a4 (необязательно) — состояние после каждого токена [T, K-1, C]
        // (откат спекулятивного прогона на принятую длину).
        if (args.a[4]) {
            float* ho = (float*)args.a[4] + (size_t)t * (K - 1) * C;
            for (unsigned j = 0; j + 1 < K; ++j) ho[(size_t)j * C + c] = hist[j];
        }
    }
    for (unsigned j = 0; j + 1 < K; ++j) st[(size_t)j * C + c] = hist[j];
}

// ── Рекуррентный скан Gated DeltaProduct ─────────────────────────────────
// Блок — голова, нить — канал v (DV нитей), столбец состояния S[:, v] (DK)
// в регистрах. На токен: S ·= exp(g); для j < NH: S += β_j (v_j − Sᵀk_j) k_j;
// o = Sᵀ q. q, k нормируются по L2 (eps 1e-6), q ·= DK^-1/2.
// a0 conv [T, C] F32 (q | k[H, NH, DK] | v[H, NH, DV]), a1 db [T, H + H·NH] F32
// (логиты затухания и β), a2 A_log F32 [H], a3 dt_bias F32 [H],
// a4 state F32 [H, DK, DV], a5 out F32 [T, H, DV], a6 (необязательно) состояния
// после каждого токена F32 [T, H, DK, DV].
// u0 T, u1 H, u2 NH. Размеры DK = 128, DV = 64 — константы ядра.
#define GDP_DK 128
#define GDP_DV 64
extern "C" __global__ void __launch_bounds__(GDP_DV) mistral5_gdp_scan(Hy4Args args) {
    __shared__ float qs[GDP_DK];
    __shared__ float ks[GDP_DK];
    __shared__ float red[2][2];
    const unsigned h = blockIdx.x, v = threadIdx.x;
    const unsigned T = args.u[0], H = args.u[1], NH = args.u[2];
    const unsigned C = H * GDP_DK + H * NH * GDP_DK + H * NH * GDP_DV;
    const unsigned DB = H + H * NH;
    const float* conv = (const float*)args.a[0];
    const float* db = (const float*)args.a[1];
    const float a = __expf(((const float*)args.a[2])[h]);
    const float dtb = ((const float*)args.a[3])[h];
    float* state = (float*)args.a[4] + (size_t)h * GDP_DK * GDP_DV;
    float* out = (float*)args.a[5];
    float S[GDP_DK];
#pragma unroll
    for (unsigned k = 0; k < GDP_DK; ++k) S[k] = state[(size_t)k * GDP_DV + v];
    const unsigned lane = v & 31, wid = v >> 5;
    const float qscale = rsqrtf((float)GDP_DK);
    // Сумма квадратов вектора длины DK (по два элемента на нить).
    auto l2 = [&](const float* src, float* dst, float mul, int slot) {
        const float e0 = src[v], e1 = src[v + GDP_DV];
        float s = warp_sum(e0 * e0 + e1 * e1);
        if (lane == 0) red[slot][wid] = s;
        __syncthreads();
        const float inv = rsqrtf(red[slot][0] + red[slot][1] + 1e-6f) * mul;
        dst[v] = e0 * inv;
        dst[v + GDP_DV] = e1 * inv;
    };
    for (unsigned t = 0; t < T; ++t) {
        const float* row = conv + (size_t)t * C;
        const float dl = db[(size_t)t * DB + h] + dtb;
        const float sp = dl > 20.0f ? dl : log1pf(__expf(dl));
        const float decay = __expf(-a * sp);
#pragma unroll
        for (unsigned k = 0; k < GDP_DK; ++k) S[k] *= decay;
        for (unsigned j = 0; j < NH; ++j) {
            __syncthreads();
            l2(row + H * GDP_DK + ((size_t)h * NH + j) * GDP_DK, ks, 1.0f, j & 1);
            __syncthreads();
            const float bl = db[(size_t)t * DB + H + h * NH + j];
            const float beta = 1.0f / (1.0f + __expf(-bl));
            const float vv = row[H * GDP_DK + H * NH * GDP_DK + ((size_t)h * NH + j) * GDP_DV + v];
            float pred = 0.0f;
#pragma unroll
            for (unsigned k = 0; k < GDP_DK; ++k) pred += S[k] * ks[k];
            const float d = beta * (vv - pred);
#pragma unroll
            for (unsigned k = 0; k < GDP_DK; ++k) S[k] += d * ks[k];
        }
        __syncthreads();
        l2(row + (size_t)h * GDP_DK, qs, qscale, 0);
        __syncthreads();
        float o = 0.0f;
#pragma unroll
        for (unsigned k = 0; k < GDP_DK; ++k) o += S[k] * qs[k];
        out[((size_t)t * H + h) * GDP_DV + v] = o;
        // a6 (необязательно) — состояние после каждого токена [T, H, DK, DV].
        if (args.a[6]) {
            float* so = (float*)args.a[6] + ((size_t)t * H + h) * GDP_DK * GDP_DV;
#pragma unroll
            for (unsigned k = 0; k < GDP_DK; ++k) so[(size_t)k * GDP_DV + v] = S[k];
        }
    }
#pragma unroll
    for (unsigned k = 0; k < GDP_DK; ++k) state[(size_t)k * GDP_DV + v] = S[k];
}

// ── Чанковый префилл GDP через общий chunk gated delta rule ───────────────
// Шаг DeltaProduct с NH отражениями — это NH подшагов Gated DeltaNet: затухание
// только на первом (log g), на остальных 0; выход только после последнего
// (q на прочих — нули). Подшаги раскладываются в последовательность длины
// T·NH, добитую нулями до Tp (k = 0, β = 0 — подшаг ничего не меняет).
// a0 conv [T, C] F32 (q | k | v, как у mistral5_gdp_scan), a1 db [T, H + H·NH] F32,
// a2 A_log [H], a3 dt_bias [H]; выход: a4 q [H, Tp, DK], a5 k [H, Tp, DK],
// a6 v [H, Tp, DV], a7 g [H, Tp], a8 beta [H, Tp] — всё F32.
// u0 T, u1 H, u2 NH, u3 Tp. Сетка (Tp, H), блок 128 нитей.
extern "C" __global__ void mistral5_gdp_expand(Hy4Args args) {
    const unsigned p = blockIdx.x, h = blockIdx.y, i = threadIdx.x;
    const unsigned T = args.u[0], H = args.u[1], NH = args.u[2], Tp = args.u[3];
    const unsigned C = H * GDP_DK + H * NH * GDP_DK + H * NH * GDP_DV;
    const unsigned DB = H + H * NH;
    const size_t o = (size_t)h * Tp + p;
    float* q = (float*)args.a[4] + o * GDP_DK;
    float* k = (float*)args.a[5] + o * GDP_DK;
    float* v = (float*)args.a[6] + o * GDP_DV;
    const unsigned t = p / NH, j = p % NH;
    if (t >= T) {
        q[i] = 0.0f;
        k[i] = 0.0f;
        if (i < GDP_DV) v[i] = 0.0f;
        if (i == 0) {
            ((float*)args.a[7])[o] = 0.0f;
            ((float*)args.a[8])[o] = 0.0f;
        }
        return;
    }
    const float* row = (const float*)args.a[0] + (size_t)t * C;
    q[i] = j + 1 == NH ? row[(size_t)h * GDP_DK + i] : 0.0f;
    k[i] = row[H * GDP_DK + ((size_t)h * NH + j) * GDP_DK + i];
    if (i < GDP_DV) v[i] = row[H * GDP_DK + H * NH * GDP_DK + ((size_t)h * NH + j) * GDP_DV + i];
    if (i == 0) {
        const float* db = (const float*)args.a[1] + (size_t)t * DB;
        float g = 0.0f;
        if (j == 0) {
            const float dl = db[h] + ((const float*)args.a[3])[h];
            const float sp = dl > 20.0f ? dl : log1pf(__expf(dl));
            g = -__expf(((const float*)args.a[2])[h]) * sp;
        }
        ((float*)args.a[7])[o] = g;
        ((float*)args.a[8])[o] = 1.0f / (1.0f + __expf(-db[H + h * NH + j]));
    }
}

// Выход подшагов [H, Tp, DV] → выход шагов [T, H, DV] (последний подшаг шага).
// a0 in, a1 out; u0 T, u1 H, u2 NH, u3 Tp. Сетка (T, H), блок DV нитей.
extern "C" __global__ void mistral5_gdp_gather(Hy4Args args) {
    const unsigned t = blockIdx.x, h = blockIdx.y, v = threadIdx.x;
    const unsigned H = args.u[1], NH = args.u[2], Tp = args.u[3];
    const float* src = (const float*)args.a[0] + ((size_t)h * Tp + (size_t)t * NH + NH - 1) * GDP_DV;
    ((float*)args.a[1])[((size_t)t * H + h) * GDP_DV + v] = src[v];
}

// Гейт Mamba2 и групповая RMSNorm: y = o·silu(z); y /= rms(y по группе G);
// y ·= w. Блок — (t, h), нить — канал группы.
// a0 o F32 [T, H·G], a1 z (kind u3) [T, H·G], a2 w F32 [H·G], a3 out (kind u4).
// f0 eps; u0 T, u1 H, u2 G.
extern "C" __global__ void mistral5_gate_norm(Hy4Args args) {
    __shared__ float red[32];
    const unsigned t = blockIdx.x, h = blockIdx.y, G = args.u[2], H = args.u[1];
    const size_t base = ((size_t)t * H + h) * G;
    float y = 0.0f;
    if (threadIdx.x < G) {
        const float o = ((const float*)args.a[0])[base + threadIdx.x];
        const float z = ld_any(args.a[1], base + threadIdx.x, args.u[3]);
        y = o * (z / (1.0f + __expf(-z)));
    }
    const float inv = rsqrtf(block_sum(y * y, red) / (float)G + args.f[0]);
    if (threadIdx.x < G) {
        st_any(args.a[3], base + threadIdx.x, args.u[4], y * inv * ((const float*)args.a[2])[(size_t)h * G + threadIdx.x]);
    }
}

// Строки в кэш по позициям: cache[pos[t]] = src[t]. a0 src, a1 cache, a2 pos I32.
// u0 T, u1 D; тип один (u3 = байт на элемент: 2 или 4).
extern "C" __global__ void mistral5_cache_put(Hy4Args args) {
    const unsigned t = blockIdx.x, D = args.u[1];
    const int p = ((const int*)args.a[2])[t];
    if (args.u[3] == 2) {
        const unsigned short* s = (const unsigned short*)args.a[0] + (size_t)t * D;
        unsigned short* d = (unsigned short*)args.a[1] + (size_t)p * D;
        for (unsigned i = threadIdx.x; i < D; i += blockDim.x) d[i] = s[i];
    } else {
        const float* s = (const float*)args.a[0] + (size_t)t * D;
        float* d = (float*)args.a[1] + (size_t)p * D;
        for (unsigned i = threadIdx.x; i < D; i += blockDim.x) d[i] = s[i];
    }
}

// relu(L·tanh(x/L))² с округлением зажатого значения до типа входа.
// a0 in (kind u3), a1 out (kind u4); f0 L; u0 n (младшие 32 бита), u1 n >> 32.
extern "C" __global__ void mistral5_relu2c(Hy4Args args) {
    const size_t n = (size_t)args.u[0] | ((size_t)args.u[1] << 32);
    const float L = args.f[0], inv = 1.0f / L;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        float c = L * tanhf(ld_any(args.a[0], i, args.u[3]) * inv);
        if (args.u[3] == 1) c = __bfloat162float(__float2bfloat16(c));
        else if (args.u[3] == 2) c = __half2float(__float2half(c));
        c = fmaxf(c, 0.0f);
        st_any(args.a[1], i, args.u[4], c * c);
    }
}

// ── Индексатор DSA ─────────────────────────────────────────────────────────
// LayerNorm строк с весом и смещением F32: a0 in (kind u3), a1 w, a2 b, a3 out
// (kind u4); f0 eps; u0 T, u1 D.
extern "C" __global__ void mistral5_layernorm(Hy4Args args) {
    __shared__ float red[32];
    const unsigned t = blockIdx.x, D = args.u[1];
    float s = 0.0f;
    for (unsigned i = threadIdx.x; i < D; i += blockDim.x) s += ld_any(args.a[0], (size_t)t * D + i, args.u[3]);
    const float mean = block_sum(s, red) / (float)D;
    float v = 0.0f;
    for (unsigned i = threadIdx.x; i < D; i += blockDim.x) {
        const float d = ld_any(args.a[0], (size_t)t * D + i, args.u[3]) - mean;
        v += d * d;
    }
    const float inv = rsqrtf(block_sum(v, red) / (float)D + args.f[0]);
    const float* w = (const float*)args.a[1];
    const float* b = (const float*)args.a[2];
    for (unsigned i = threadIdx.x; i < D; i += blockDim.x) {
        const float d = ld_any(args.a[0], (size_t)t * D + i, args.u[3]) - mean;
        st_any(args.a[3], (size_t)t * D + i, args.u[4], d * inv * w[i] + b[i]);
    }
}

// Оценки индексатора: score[t, s] = Σ_h w[t,h]·relu(q[t,h]·k[s]), s ≤ pos[t].
// a0 q F32 [T, NH, C], a1 w F32 [T, NH] (с учётом масштаба), a2 kcache F32
// [CAP, C], a3 out F32 [T, S], a4 pos I32 [T]. u0 T, u1 NH, u2 C, u3 S.
extern "C" __global__ void mistral5_idx_score(Hy4Args args) {
    __shared__ float qs[8 * 128];
    __shared__ float ws[8];
    const unsigned t = blockIdx.x, NH = args.u[1], C = args.u[2], S = args.u[3];
    const int pos = ((const int*)args.a[4])[t];
    for (unsigned i = threadIdx.x; i < NH * C; i += blockDim.x) qs[i] = CPF(0)[(size_t)t * NH * C + i];
    if (threadIdx.x < NH) ws[threadIdx.x] = CPF(1)[(size_t)t * NH + threadIdx.x];
    __syncthreads();
    const unsigned s = blockIdx.y * blockDim.x + threadIdx.x;
    if (s > (unsigned)pos || s >= S) return;
    const float4* k4 = (const float4*)(CPF(2) + (size_t)s * C);
    float total = 0.0f;
    for (unsigned h = 0; h < NH; ++h) {
        const float4* q4 = (const float4*)(qs + h * C);
        float d = 0.0f;
        for (unsigned c = 0; c < C / 4; ++c) {
            const float4 a = q4[c], b = k4[c];
            d += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
        }
        total += ws[h] * fmaxf(d, 0.0f);
    }
    PF(3)[(size_t)t * S + s] = total;
}

// Разреженное MQA по выбранным позициям: блок — (t, голова), 8 варпов,
// у нити 8 каналов головы (D = 256). Онлайн-softmax по варпам, затем слияние.
// a0 q BF16 [T, NH, 256], a1 k BF16 [CAP, 256], a2 v BF16 [CAP, 256],
// a3 idx U32 [T, K] (u32::MAX — пусто), a4 out BF16 [T, NH, 256].
// f0 scale; u0 T, u1 NH, u2 K.
extern "C" __global__ void __launch_bounds__(256) mistral5_sparse_attn(Hy4Args args) {
    __shared__ float sm[8], sl[8];
    __shared__ float so[8][256];
    const unsigned t = blockIdx.x, h = blockIdx.y, NH = args.u[1], K = args.u[2];
    const unsigned lane = threadIdx.x & 31u, wid = threadIdx.x >> 5;
    const __nv_bfloat16* Q = (const __nv_bfloat16*)args.a[0] + ((size_t)t * NH + h) * 256u + lane * 8u;
    const __nv_bfloat16* Kc = (const __nv_bfloat16*)args.a[1];
    const __nv_bfloat16* Vc = (const __nv_bfloat16*)args.a[2];
    const unsigned* idx = (const unsigned*)args.a[3] + (size_t)t * K;
    const float scale = args.f[0];
    float q[8], acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) { q[i] = __bfloat162float(Q[i]) * scale; acc[i] = 0.0f; }
    float m = -INFINITY, l = 0.0f;
    for (unsigned j = wid; j < K; j += 8) {
        const unsigned s = idx[j];
        if (s == 0xFFFFFFFFu) continue;
        const uint4 kr = *(const uint4*)(Kc + (size_t)s * 256u + lane * 8u);
        const __nv_bfloat16* kb = (const __nv_bfloat16*)&kr;
        float d = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) d += q[i] * __bfloat162float(kb[i]);
        d = warp_sum(d);
        const float mn = fmaxf(m, d);
        const float c = __expf(m - mn), p = __expf(d - mn);
        const uint4 vr = *(const uint4*)(Vc + (size_t)s * 256u + lane * 8u);
        const __nv_bfloat16* vb = (const __nv_bfloat16*)&vr;
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] = acc[i] * c + p * __bfloat162float(vb[i]);
        l = l * c + p;
        m = mn;
    }
    if (lane == 0) { sm[wid] = m; sl[wid] = l; }
#pragma unroll
    for (int i = 0; i < 8; ++i) so[wid][lane * 8 + i] = acc[i];
    __syncthreads();
    float M = -INFINITY;
    for (int w = 0; w < 8; ++w) M = fmaxf(M, sm[w]);
    const unsigned d = threadIdx.x;
    float L = 0.0f, o = 0.0f;
    for (int w = 0; w < 8; ++w) {
        if (sm[w] == -INFINITY) continue;
        const float c = __expf(sm[w] - M);
        L += sl[w] * c;
        o += so[w][d] * c;
    }
    __nv_bfloat16* out = (__nv_bfloat16*)args.a[4] + ((size_t)t * NH + h) * 256u;
    out[d] = __float2bfloat16(L > 0.0f ? o / L : 0.0f);
}
