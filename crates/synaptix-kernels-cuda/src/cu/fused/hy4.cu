// Ядра Hy4-flash (tencent, hy_v4_flash): этапы, которых нет среди общих
// операций — iHC (сведение 4 потоков и возврат в них), RoPE со сдвигом в
// строке, MLA-внимание по латентному кэшу с синками (окно / выбранные группы),
// сжатый индексатор (пулинг групп, оценки), гейт engram.
// Счёт в F32. Аргументы — одна структура Hy4Args (synaptix_core::backend::Ink2Launch).
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#ifndef INFINITY
#define INFINITY __int_as_float(0x7f800000)
#endif

struct Hy4Args {
    unsigned long long a[12];
    float f[4];
    unsigned int u[16];
};

#define PF(i) ((float*)args.a[i])
#define CPF(i) ((const float*)args.a[i])

__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + expf(-x)); }

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// Сумма по блоку; red — не меньше 32 float.
__device__ __forceinline__ float block_sum(float v, float* red) {
    v = warp_sum(v);
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    __syncthreads();
    if (lane == 0) red[wid] = v;
    __syncthreads();
    int nw = (blockDim.x + 31) >> 5;
    float r = 0.0f;
    for (int i = 0; i < nw; ++i) r += red[i];
    return r;
}

__device__ __forceinline__ float block_max(float v, float* red) {
    v = warp_max(v);
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    __syncthreads();
    if (lane == 0) red[wid] = v;
    __syncthreads();
    int nw = (blockDim.x + 31) >> 5;
    float r = -INFINITY;
    for (int i = 0; i < nw; ++i) r = fmaxf(r, red[i]);
    return r;
}

// Элемент входа в F32 / BF16 / F16 (u-флаг: 0 / 1 / 2).
__device__ __forceinline__ float ld_any(unsigned long long p, unsigned long long i, unsigned kind) {
    if (kind == 1) return __bfloat162float(((const __nv_bfloat16*)p)[i]);
    if (kind == 2) return __half2float(((const __half*)p)[i]);
    return ((const float*)p)[i];
}

__device__ __forceinline__ void st_any(unsigned long long p, unsigned long long i, unsigned kind, float v) {
    if (kind == 1) ((__nv_bfloat16*)p)[i] = __float2bfloat16(v);
    else if (kind == 2) ((__half*)p)[i] = __float2half(v);
    else ((float*)p)[i] = v;
}

// ---- iHC: сведение потоков ----
// a0 X [T, M, H] F32; a1 mixes [T, NM] F32 (flat·fnᵀ, без нормы); a2 base [NM];
// a3 scale [2] (голова: [1]); a4 → h [T, H] F32; a5 → post [T, M] F32 (не голова).
// u0 T, u1 H, u2 M, u3 голова (только pre: NM = M, один масштаб).
// f0 eps нормы, f1 hc_eps, f2 множитель post.
// pre_i = σ(mix_i·r·s0 + b_i) + eps; post_i = mag·σ(mix_{M+i}·r·s1 + b_{M+i}) + eps;
// r = rsqrt(mean(X²) + eps) по всей строке M·H; h = Σ pre_i·X_i.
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

// ---- iHC: возврат в потоки ----
// a0 X [T, M, H] F32 (на месте); a1 post [T, M]; a2 y [T, H] (u3 — тип: 0 F32, 1 BF16, 2 F16).
// u0 T, u1 H, u2 M.
extern "C" __global__ void hy4_hc_post(Hy4Args args) {
    const unsigned t = blockIdx.x, H = args.u[1], M = args.u[2];
    float* x = PF(0) + (size_t)t * M * H;
    const float* post = CPF(1) + (size_t)t * M;
    for (unsigned d = threadIdx.x; d < H; d += blockDim.x) {
        const float y = ld_any(args.a[2], (size_t)t * H + d, args.u[3]);
        for (unsigned i = 0; i < M; ++i) x[(size_t)i * H + d] += post[i] * y;
    }
}

// ---- RMS-норма строк с весом ----
// a0 x [T, H] (u3 — тип входа), a1 w [H] F32 (0 — без веса), a2 → out [T, H] (u4 — тип выхода).
// u0 T, u1 H, u2 шаг строки входа (элементов; 0 — H). f0 eps.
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

// ---- RoPE со сдвигом (чередующиеся пары, как apply_rotary_pos_emb Hy4) ----
// a0 x F32 (на месте): строка t, голова h — x[t·u1 + h·u2 + u3 + …];
// a1 позиции [T] I32. u0 T, u1 шаг строки, u2 шаг головы, u3 сдвиг, u4 голов, u5 ширина RoPE.
// f0 log2(theta). Пара j (каналы 2j, 2j+1) крутится на pos·theta^(−2j/width).
extern "C" __global__ void hy4_rope(Hy4Args args) {
    const unsigned t = blockIdx.x, h = blockIdx.y, W = args.u[5];
    const int pos = ((const int*)args.a[1])[t];
    float* x = PF(0) + (size_t)t * args.u[1] + (size_t)h * args.u[2] + args.u[3];
    // M-RoPE (картинки): a2 — позиции [T, 3] (t, h, w) F32, u6 — граница секций
    // h/w в парах (у Hy4 30): пара j%3==1 → h, j%3==2 → w, иначе t.
    const float* p3 = args.a[2] ? (const float*)args.a[2] + (size_t)t * 3 : nullptr;
    for (unsigned j = threadIdx.x; j < W / 2; j += blockDim.x) {
        // Частота как в torch: 1/(theta^(2j/W)) в F32, угол pos·inv_freq в F32.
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

// ---- MLA-внимание по латентному кэшу с синками ----
// a0 qa [T, NH, L+R] F32 (латентная часть q·W_uk и q_rot); a1 кэш [CAP, L+R] (u7 — тип: 0 F32, 1 BF16);
// a2 sinks [NH] F32; a3 → o [T, NH, L] F32; a4 позиции запросов [T] I32;
// a5 группы [T, NG] U32 (режим 1; u32::MAX — пусто) — плюс своя группа запроса.
// u0 T, u1 NH, u2 L, u3 R, u4 CAP (слот = pos mod CAP), u5 режим (0 окно, 1 группы),
// u6 окно (режим 0: ключи pos−окно+1 … pos), u8 NG, u9 токенов в группе.
// f0 масштаб.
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
    // Список позиций ключей.
    if (args.u[5] == 0) {
        const int w = (int)args.u[6];
        const int lo = max(0, pos - w + 1);
        const int n = min(pos - lo + 1, HY4_MAXK);
        const int lo2 = pos - n + 1;
        for (int j = threadIdx.x; j < n; j += blockDim.x) kp[j] = lo2 + j;
        if (threadIdx.x == 0) nk_s = n;
    } else {
        // u10 — нижняя граница сплошного отрезка [lo, pos] (0xffffffff — начало
        // своей группы); группы списка берутся только целиком ниже lo. u11 = 1 —
        // одна строка групп на все запросы (блок драфтера DFly: история — выбор
        // целевого слоя для последнего принятого токена).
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

// ---- Запись латентов в кэш ----
// a0 src [T, D] F32; a1 кэш [CAP, D] (u3 — тип: 0 F32, 1 BF16); a2 позиции [T] I32.
// u0 T, u1 D, u2 CAP.
extern "C" __global__ void hy4_cache_put(Hy4Args args) {
    const unsigned t = blockIdx.x, D = args.u[1];
    const int pos = ((const int*)args.a[2])[t];
    const size_t row = (size_t)((unsigned)pos % args.u[2]) * D;
    for (unsigned d = threadIdx.x; d < D; d += blockDim.x) st_any(args.a[1], row + d, args.u[3], CPF(0)[(size_t)t * D + d]);
}

// ---- Индексатор: пулинг групп ----
// a0 ключи токенов [CAPT, C] F32 (нормированные; слот = pos mod CAPT); a1 Wv [C, C] F32;
// a2 Wg [C, C] F32; a3 ape [G, C] F32; a4 вес key_norm [C] F32; a5 → ключи групп [CAPG, C] F32.
// u0 первая группа, u1 C, u2 G (токенов в группе), u3 CAPT, u4 CAPG, u5 ширина RoPE (хвост строки).
// f0 eps, f1 log2(theta). Позиция группы — позиция её первого токена (g·G).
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
    // RoPE ключа группы — позиция её первого токена; с картинками (a6) — из
    // таблицы RoPE-позиций по слотам [u7, 3] F32 (t, h, w), граница секций u8.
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

// ---- Индексатор: оценки групп ----
// a0 q [T, NHI, C] F32 (RoPE уже на хвосте); a1 веса голов [T, NHI] F32 (с масштабом);
// a2 ключи групп [CAPG, C]; a3 → оценки [T, NGMAX] F32; a4 позиции [T] I32.
// u0 T, u1 NHI, u2 C, u3 NGMAX (ширина строки оценок), u4 G, u5 CAPG.
// Группа g < своей группы запроса: Σ_h w_h·relu(q_h·K_g); остальные не пишутся
// (их отсекает valid у topk_wide).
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

// ---- Гейт engram ----
// a0 X [T, M, H] F32 (на месте); a1 proj [T, (M+1)·H] F32 (ключи потоков, затем value);
// a2 key_norm [M, H]; a3 query_norm [M, H]; a4 pre_gamma [H]; a5 hc_scale [M, H];
// a6 live [T] U8. u0 T, u1 H, u2 M. f0 eps.
// key = rms(k_c)·kn_c, query = rms(X_c)·qn_c, dot = Σ key·query / √H,
// gate = σ(sign·√max(|dot|, 1e-6)), signal = pre_gamma·value·rsqrt(mean(value²)+eps),
// X_c += (gate + hc_scale_c)·signal.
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

// ---- Гейт внимания: o[t, h, :] ·= σ(gate[t, h, :]) и приведение ----
// a0 o [T, NH·V] F32; a1 gate [T, NH·V] (u2 — тип); a2 → out [T, NH·V] (u3 — тип).
// u0 T, u1 NH·V.
extern "C" __global__ void hy4_gate_mul(Hy4Args args) {
    const unsigned t = blockIdx.x, N = args.u[1];
    for (unsigned i = threadIdx.x; i < N; i += blockDim.x) {
        const size_t k = (size_t)t * N + i;
        st_any(args.a[2], k, args.u[3], CPF(0)[k] * sigm(ld_any(args.a[1], k, args.u[2])));
    }
}

// Поглощённые проекции MLA на декоде: по головам out[t,h,:] = x[t,h,:] · W[h]
// (W BF16 [NH, Din, Dout]; x, out — F32 со своими шагами по t и h). Общий
// батч-matmul на одну строку медленный; здесь вес читается один раз на все
// T ≤ 8 строк. Блок 32×8: варп — 64 соседних столбца (пары bf16), 8 варпов
// делят Din и сводятся в shared. Сетка (NH, Dout/64).
//   a0 x, a1 W, a2 out; u0 T, u1 NH, u2 Din, u3 Dout, u4 x_t, u5 x_h, u6 o_t, u7 o_h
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

// ── LTX-2.5: диффузионный видеодекодер (NADiffusionDecoder) ─────────────────
// Внимание по трёхмерной окрестности (семантика NATTEN): у токена (t,h,w) окно
// K = kt·kh·kw ключей, по каждой оси start = clamp(i − k/2, 0, L − k) — у края
// окно сдвигается внутрь, без масок и дополнения. Раскладка channels-last,
// токен = (t·H + h)·W + w; голова — 64 канала.

__device__ __forceinline__ float bf(const __nv_bfloat16* p) { return __bfloat162float(*p); }

// Подготовка q и k: RMS-норма по 64 каналам головы с весом, у q — множитель
// f[1] (0.125), затем RoPE по осям (t,h,w) = (16,24,24) каналов, пары —
// соседние каналы, угол = позиция / 10000^(2j/d).
//   a0 qkv [N, 3C] bf16 (q | k | v), a1 q_norm [64] f32, a2 k_norm [64] f32,
//   a3 q' [N, NH, 64] bf16, a4 k' [N, NH, 64] bf16
//   u0..2 T,H,W; u3 NH; f0 eps; f1 масштаб q.
extern "C" __global__ void ltx_na_prep(Hy4Args args) {
    const unsigned T = args.u[0], H = args.u[1], W = args.u[2], NH = args.u[3];
    const unsigned long long n = (unsigned long long)T * H * W;
    const unsigned long long id = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= n * NH * 2ull) return;
    const unsigned which = (unsigned)(id & 1ull);            // 0 — q, 1 — k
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

// Внимание по окрестности: варп на пару (токен, голова), дорожка — два канала.
// softmax(q·k) по окну с онлайн-нормировкой (масштаб 1), выход — взвешенное v.
// Буферы q', k', qkv — срез по времени: локальный кадр 0 = глобальный u9, всего
// кадров в ролике u10 (окно по времени зажимается по ролику, а не по срезу);
// запросы — локальные кадры [u11, u11 + u12), выход — только для них.
//   a0 q' [N,NH,64], a1 k' [N,NH,64], a2 qkv [N,3C] (v — третья треть),
//   a3 out [u12·H·W, C] bf16; u0..2 T(среза),H,W; u3 NH; u4..6 kt,kh,kw;
//   u7/u8 — сдвиг первой пары (запуск кусками, младшие/старшие 32 бита).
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

// ---- GPT-OSS: запись K и V в BF16 кэш ----
// a0 k [T, NKV*D] bf16; a1 v [T, NKV*D] bf16; a2 k_cache [CAP, NKV*D] bf16;
// a3 v_cache [CAP, NKV*D] bf16; a4 pos [T] i32; u0 T, u1 NKV*D, u2 CAP.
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

// ---- GPT-OSS: GQA внимание (head_dim=64) с online-softmax, окном и синками ----
// a0 q [T, NH, 64] bf16; a1 k_cache [CAP, NKV, 64] bf16; a2 v_cache [CAP, NKV, 64] bf16;
// a3 sinks [NH] f32; a4 pos [T] i32; a5 out [T, NH, 64] bf16.
// u0 T, u1 NH, u2 NKV, u3 CAP, u4 window (0 = full causal); f0 scale (1/sqrt(64)).
// Блок: 128 потоков (4 варпа × 32), каждый поток держит 2 элемента D=64.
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

// ---- GPT-OSS: роутер (logits + bias -> top-K -> softmax) ----
// a0 logits [T, E] f32; a1 bias [E] f32; a2 idx [T, K] u32; a3 w [T, K] f32.
// u0 T, u1 E (<= 256), u2 K (<= 16). Блок: 128 потоков.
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

// ---- GPT-OSS: смещение эксперта + SwiGLU-OAI ----
// a0 gu [pairs, 2*I] (u2==0 f16, u2==1 bf16); a1 bias [E, 2*I] bf16;
// a2 idx [pairs] u32; a3 out [pairs, I] (u2==0 f16, u2==1 bf16).
// u0 pairs, u1 I, u2 dtype_flag; f0 alpha (1.702), f1 limit (7.0).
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

// ---- GPT-OSS: down_bias + взвешенная сумма по K экспертам ----
// a0 dn [T*K, H] (u3==0 f16, u3==1 bf16); a1 bias [E, H] bf16;
// a2 idx [T*K] u32; a3 w [T*K] f32; a4 out [T, H] bf16.
// u0 T, u1 H, u2 K, u3 dtype_flag.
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
