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

// ---- GPT-OSS: in-place NeoX RoPE по GPU-позициям pos[T] (для CUDA-графов) ----
// a0 x [T, H, 64] bf16 (in-place); a1 cos [MAX, 32] f32; a2 sin [MAX, 32] f32; a3 pos [T] i32.
// u0 T, u1 H. Блок: 256 потоков (8 голов × 32 пары на блок).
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

// ---- GPT-OSS: scatter-add строк на GPU (префилл MoE без D2H) ----
// a0 acc [T, H] f32 (in-place); a1 vals [N, H] f32; a2 tok_ids [N] u32.
// u0 N, u1 H. Блок: 256 потоков.
extern "C" __global__ void gpt_oss_scatter_add(Hy4Args args) {
    const unsigned n = blockIdx.x;
    const unsigned d = blockIdx.y * blockDim.x + threadIdx.x;
    const unsigned H = args.u[1];
    if (d >= H) return;
    const unsigned tok = ((const unsigned*)args.a[2])[n];
    const float v = ((const float*)args.a[1])[(size_t)n * H + d];
    atomicAdd((float*)args.a[0] + (size_t)tok * H + d, v);
}

// ---- GPT-OSS: Tensor Core (mma.sync m16n8k16 BF16) FlashAttention-2 префилл с синками и SWA ----
// a0 q [T, NH, 64] bf16; a1 k_cache [CAP, NKV, 64] bf16; a2 v_cache [CAP, NKV, 64] bf16;
// a3 sinks [NH] f32; a4 pos [T] i32; a5 out [T, NH, 64] bf16.
// u0 T, u1 NH, u2 NKV, u3 CAP, u4 window (0 = full); f0 scale.
// Grid: (ceil(T/64), NH, 1), Block: 128 (4 варпа × 16 запросов = 64 запроса, тайл KV = 64).
__device__ __forceinline__ void mma_m16n8k16_bf16(
    float d[4], const unsigned int a[4], unsigned int b0, unsigned int b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ unsigned int pack_bf162(float a, float b) {
    __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *(const unsigned int*)&v;
}

__device__ __forceinline__ unsigned int pack_bf16_pair(__nv_bfloat16 a, __nv_bfloat16 b) {
    unsigned short x = *(const unsigned short*)&a;
    unsigned short y = *(const unsigned short*)&b;
    return (unsigned int)x | ((unsigned int)y << 16);
}

extern "C" __global__ void gpt_oss_gqa_prefill(Hy4Args args) {
    __shared__ __nv_bfloat16 sk[64][72];
    __shared__ __nv_bfloat16 sv[64][72];

    const unsigned T = args.u[0], NH = args.u[1], NKV = args.u[2], CAP = args.u[3], win = args.u[4];
    const unsigned h = blockIdx.y;
    const unsigned kv_h = h / (NH / NKV);
    const unsigned wid = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31u;
    const unsigned gid = lane >> 2;   // 0..7
    const unsigned tid = lane & 3u;   // 0..3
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

    // Загружаем Q [16, 64] в регистры (4 тайла K=16) один раз на весь цикл по KV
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
        // 128 потоков грузят 64 × 64 bf16 = 64 × 16 uint2 (8 итераций на поток)
        #pragma unroll
        for (int iter = 0; iter < 8; ++iter) {
            const int idx = iter * 128 + threadIdx.x; // 0..1023
            const int r = idx >> 4;                   // 0..63
            const int c4 = (idx & 15) << 2;           // 0, 4, ..., 60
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

        // 1. Q @ K^T -> s[8][4] в регистрах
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

        // 2. Маска + масштаб + максимум по строке (редукция по 4 потокам)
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

        // 3. Online softmax: перемасштабируем o_reg и пакуем P в BF16 для mma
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

        // 4. P @ V -> o_reg[8][4]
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

    // Финальная нормализация с учётом sink[h]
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

// ---- GPT-OSS: graph-safe gather строк [T] из таблицы [V, H] (BF16 или F16, без D2H) ----
// a0 table [V, H]; a1 ids [T] u32; a2 out [T, H]. u0 T, u1 H, u2 V.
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

// ---- GPT-OSS: Split-K GQA FlashDecoding для T=1 full-attention (8 Q-голов делят 1 KV-голову) ----
// a0 q [1, NH, 64] bf16; a1 k_cache [CAP, NKV, 64] bf16; a2 v_cache [CAP, NKV, 64] bf16;
// a3 pos [1] i32; a4 part_m [NH, S] f32; a5 part_l [NH, S] f32; a6 part_o [NH, S, 64] f32.
// u0 S (splits), u1 NH, u2 NKV, u3 CAP; f0 scale.
// Grid: (S, NKV, 1), Block: 256 (8 варпов = 8 Q-голов).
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

// ---- GPT-OSS: редукция S сплитов + sink[h] -> out [1, NH, 64] bf16 ----
// a0 part_m [NH, S] f32; a1 part_l [NH, S] f32; a2 part_o [NH, S, 64] f32;
// a3 sinks [NH] f32; a4 out [1, NH, 64] bf16. u0 S. Grid: (NH, 1, 1), Block: 32.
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

// ============================================================================
// Ling-3.2-Air (bailing_moe_v3_vl): KDA + Absorbed MLA + Group-TopK MoE 512/8
// ============================================================================

// ---- Ling32: causal depthwise conv1d (K=4, без bias) + SiLU + обновление state [C, 3] ----
// a0 x [T, C] bf16; a1 w [C, 4] bf16; a2 state [C, 3] bf16 (in-place); a3 out [T, C] bf16.
// u0 T, u1 C. Grid: (ceil(C/256), 1, 1), Block: 256.
extern "C" __global__ void ling32_conv1d_silu(Hy4Args args) {
    const unsigned c = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned T = args.u[0], C = args.u[1];
    if (c >= C) return;
    const __nv_bfloat16* X = (const __nv_bfloat16*)args.a[0];
    const __nv_bfloat16* W = (const __nv_bfloat16*)args.a[1] + (size_t)c * 4ull;
    __nv_bfloat16* S = (__nv_bfloat16*)args.a[2] + (size_t)c * 3ull;
    __nv_bfloat16* O = (__nv_bfloat16*)args.a[3];

    const float w0 = __bfloat162float(W[0]);
    const float w1 = __bfloat162float(W[1]);
    const float w2 = __bfloat162float(W[2]);
    const float w3 = __bfloat162float(W[3]);
    float s0 = __bfloat162float(S[0]);
    float s1 = __bfloat162float(S[1]);
    float s2 = __bfloat162float(S[2]);

    for (unsigned t = 0; t < T; ++t) {
        const float xt = __bfloat162float(X[(size_t)t * C + c]);
        const float v = w0 * s0 + w1 * s1 + w2 * s2 + w3 * xt;
        const float y = v / (1.0f + expf(-v));
        O[(size_t)t * C + c] = __float2bfloat16(y);
        s0 = s1;
        s1 = s2;
        s2 = xt;
    }
    S[0] = __float2bfloat16(s0);
    S[1] = __float2bfloat16(s1);
    S[2] = __float2bfloat16(s2);
}

// ---- Ling32: параллельная Conv1D K=4 + SiLU для префилла (T > 1) без гонки за state ----
// a0 x [T, C] bf16; a1 w [C, 4] bf16; a2 state [C, 3] bf16 (только чтение); a3 out [T, C] bf16.
// u0 T, u1 C. Grid: (ceil(C/256), ceil(T/32), 1), Block: 256.
extern "C" __global__ void ling32_conv1d_silu_prefill(Hy4Args args) {
    const unsigned c = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned T = args.u[0], C = args.u[1];
    if (c >= C) return;
    const unsigned t0 = blockIdx.y * 32u;
    const unsigned t1 = min(T, t0 + 32u);
    const __nv_bfloat16* X = (const __nv_bfloat16*)args.a[0];
    const __nv_bfloat16* W = (const __nv_bfloat16*)args.a[1] + (size_t)c * 4ull;
    const __nv_bfloat16* S = (const __nv_bfloat16*)args.a[2] + (size_t)c * 3ull;
    __nv_bfloat16* O = (__nv_bfloat16*)args.a[3];

    const float w0 = __bfloat162float(W[0]);
    const float w1 = __bfloat162float(W[1]);
    const float w2 = __bfloat162float(W[2]);
    const float w3 = __bfloat162float(W[3]);
    auto get_x = [&](int idx) -> float {
        if (idx < 0) return __bfloat162float(S[3 + idx]);
        return __bfloat162float(X[(size_t)idx * C + c]);
    };
    float s0 = get_x((int)t0 - 3);
    float s1 = get_x((int)t0 - 2);
    float s2 = get_x((int)t0 - 1);
    for (unsigned t = t0; t < t1; ++t) {
        const float xt = __bfloat162float(X[(size_t)t * C + c]);
        const float v = w0 * s0 + w1 * s1 + w2 * s2 + w3 * xt;
        O[(size_t)t * C + c] = __float2bfloat16(v / (1.0f + expf(-v)));
        s0 = s1;
        s1 = s2;
        s2 = xt;
    }
}

// ---- Ling32: обновление state [C, 3] после параллельной Conv1D префилла ----
// a0 x [T, C] bf16; a1 state [C, 3] bf16 (in-place). u0 T, u1 C. Grid: (ceil(C/256), 1, 1), Block: 256.
extern "C" __global__ void ling32_conv1d_state_put(Hy4Args args) {
    const unsigned c = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned T = args.u[0], C = args.u[1];
    if (c >= C) return;
    const __nv_bfloat16* X = (const __nv_bfloat16*)args.a[0];
    __nv_bfloat16* S = (__nv_bfloat16*)args.a[1] + (size_t)c * 3ull;
    const __nv_bfloat16 old1 = S[1], old2 = S[2];
    if (T >= 3u) {
        S[0] = X[(size_t)(T - 3u) * C + c];
        S[1] = X[(size_t)(T - 2u) * C + c];
        S[2] = X[(size_t)(T - 1u) * C + c];
    } else if (T == 2u) {
        S[0] = old2;
        S[1] = X[c];
        S[2] = X[(size_t)C + c];
    } else if (T == 1u) {
        S[0] = old1;
        S[1] = old2;
        S[2] = X[c];
    }
}

// ---- Ling32: KDA (Kimi Delta Attention) рекуррентный шаг для T>=1 (state в регистрах!) ----
// a0 q [T, H, 128] bf16; a1 k [T, H, 128] bf16; a2 v [T, H, 128] bf16;
// a3 g_in [T, H, 128] bf16; a4 beta_in [T, H] bf16; a5 A_log [H] f32;
// a6 dt_bias [H, 128] f32; a7 state [H, 128, 128] f32 (in-place); a8 out [T, H, 128] bf16.
// u0 T, u1 H; f0 lower_bound (-5.0), f1 q_scale (1/sqrt(128)).
// Grid: (4, H, 1), Block: 32 (каждый поток держит 1 столбец j=blockIdx.x*32+lane матрицы S[h, :, j] в регистрах!).
extern "C" __global__ void ling32_kda_step(Hy4Args args) {
    __shared__ float sq[128];
    __shared__ float sk[128];
    __shared__ float sdec[128];

    const unsigned j = blockIdx.x * 32u + threadIdx.x; // 0..127
    const unsigned h = blockIdx.y;
    const unsigned lane = threadIdx.x;
    const unsigned T = args.u[0], H = args.u[1];
    const float lower_bound = args.f[0];
    const float q_scale = args.f[1];

    const __nv_bfloat16* Q = (const __nv_bfloat16*)args.a[0];
    const __nv_bfloat16* K = (const __nv_bfloat16*)args.a[1];
    const __nv_bfloat16* V = (const __nv_bfloat16*)args.a[2];
    const __nv_bfloat16* G = (const __nv_bfloat16*)args.a[3];
    const __nv_bfloat16* B = (const __nv_bfloat16*)args.a[4];
    const float a_exp = expf(((const float*)args.a[5])[h]);
    const float* dt_bias = (const float*)args.a[6] + (size_t)h * 128ull;
    float* S_glob = (float*)args.a[7] + (size_t)h * 128ull * 128ull;
    __nv_bfloat16* O = (__nv_bfloat16*)args.a[8];

    // Загружаем столбец S[h, 0..128, j] один раз в регистры (100% coalesced по lane!)
    float sr[128];
    #pragma unroll
    for (int i = 0; i < 128; ++i) {
        sr[i] = S_glob[(size_t)i * 128ull + j];
    }

    for (unsigned t = 0; t < T; ++t) {
        const size_t base = ((size_t)t * H + h) * 128ull;
        // 32 потока грузят 128 элементов (по 4 на поток) и считают L2-норму q и k
        float qn = 0.0f, kn = 0.0f;
        float qv[4], kv[4];
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            const unsigned idx = m * 32u + lane;
            qv[m] = __bfloat162float(Q[base + idx]);
            kv[m] = __bfloat162float(K[base + idx]);
            qn += qv[m] * qv[m];
            kn += kv[m] * kv[m];
        }
        qn = rsqrtf(warp_sum(qn) + 1e-6f) * q_scale;
        kn = rsqrtf(warp_sum(kn) + 1e-6f);
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            const unsigned idx = m * 32u + lane;
            sq[idx] = qv[m] * qn;
            sk[idx] = kv[m] * kn;
            const float gi = __bfloat162float(G[base + idx]) + dt_bias[idx];
            const float g_log = lower_bound / (1.0f + expf(-a_exp * gi));
            sdec[idx] = expf(g_log);
        }
        __syncwarp();

        const float beta = 1.0f / (1.0f + expf(-__bfloat162float(B[(size_t)t * H + h])));
        const float vj = __bfloat162float(V[base + j]);

        float v_hat = 0.0f;
        #pragma unroll
        for (int i = 0; i < 128; ++i) {
            sr[i] *= sdec[i];
            v_hat += sk[i] * sr[i];
        }
        const float delta = beta * (vj - v_hat);
        float oj = 0.0f;
        #pragma unroll
        for (int i = 0; i < 128; ++i) {
            sr[i] += sk[i] * delta;
            oj += sq[i] * sr[i];
        }
        O[base + j] = __float2bfloat16(oj);
        __syncwarp();
    }

    // Сохраняем обновлённый столбец S[h, 0..128, j] обратно
    #pragma unroll
    for (int i = 0; i < 128; ++i) {
        S_glob[(size_t)i * 128ull + j] = sr[i];
    }
}

// ---- Ling32: FusedRMSNormGated (activation='sigmoid') для KDA ----
// a0 o [T, H, 128] bf16; a1 g [T, H, 128] bf16; a2 w [128] f32; a3 out [T, H, 128] bf16.
// u0 T, u1 H; f0 eps. Grid: (T, H, 1), Block: 128.
extern "C" __global__ void ling32_rmsnorm_gated_sigmoid(Hy4Args args) {
    __shared__ float sw[4];
    const unsigned t = blockIdx.x, h = blockIdx.y;
    const unsigned H = args.u[1];
    const unsigned d = threadIdx.x; // 0..127
    const unsigned wid = d >> 5;
    const unsigned lane = d & 31u;
    const size_t idx = ((size_t)t * H + h) * 128ull + d;

    const float ov = __bfloat162float(((const __nv_bfloat16*)args.a[0])[idx]);
    const float gv = __bfloat162float(((const __nv_bfloat16*)args.a[1])[idx]);
    const float wv = ((const float*)args.a[2])[d];

    float ss = warp_sum(ov * ov);
    if (lane == 0) sw[wid] = ss;
    __syncthreads();
    const float inv = rsqrtf((sw[0] + sw[1] + sw[2] + sw[3]) * (1.0f / 128.0f) + args.f[0]);
    const float sig = 1.0f / (1.0f + expf(-gv));
    ((__nv_bfloat16*)args.a[3])[idx] = __float2bfloat16(ov * inv * wv * sig);
}

// ---- Ling32: in-place pair-interleaved RoPE (rope_dim=64) по GPU-позициям pos[T] ----
// a0 x [T, H, stride] bf16 (in-place на срезе [col_off .. col_off + 64]);
// a1 cos_table [MAX_SEQ, 32] f32; a2 sin_table [MAX_SEQ, 32] f32; a3 pos [T] i32.
// u0 T, u1 H, u2 stride, u3 col_off. Grid: (T, ceil(H/8), 1), Block: 256 (8 голов × 32 пары).
extern "C" __global__ void ling32_mla_rope_interleave(Hy4Args args) {
    const unsigned t = blockIdx.x;
    const unsigned h = blockIdx.y * 8u + (threadIdx.x >> 5);
    const unsigned i = threadIdx.x & 31u; // пара (2i, 2i+1)
    const unsigned H = args.u[1], stride = args.u[2], col_off = args.u[3];
    if (h >= H) return;
    const int p = ((const int*)args.a[3])[t];
    const int ap = p < 0 ? -p : p;
    const float c = ((const float*)args.a[1])[(size_t)ap * 32ull + i];
    float s = ((const float*)args.a[2])[(size_t)ap * 32ull + i];
    if (p < 0) s = -s;
    __nv_bfloat16* row = (__nv_bfloat16*)args.a[0] + ((size_t)t * H + h) * stride + col_off;
    const float x0 = __bfloat162float(row[2u * i]);
    const float x1 = __bfloat162float(row[2u * i + 1u]);
    row[2u * i]      = __float2bfloat16(x0 * c - x1 * s);
    row[2u * i + 1u] = __float2bfloat16(x1 * c + x0 * s);
}

// ---- Ling32: 3D M-RoPE (video_rope layout: [H, W interleaved для 0..hw_dim, T для hw_dim..32]) ----
// a0 x [T, H, stride] bf16; a1 cos_table [max_seq, 32] f32; a2 sin_table [max_seq, 32] f32;
// a3 pos3 [3, T] i32 (строка 0 = T, строка 1 = H, строка 2 = W).
// u0 T, u1 H, u2 stride, u3 col_off, u4 hw_dim (= mrope_section[1] + mrope_section[2] = 24).
extern "C" __global__ void ling32_mla_mrope_interleave(Hy4Args args) {
    const unsigned t = blockIdx.x;
    const unsigned h = blockIdx.y * 8u + (threadIdx.x >> 5);
    const unsigned i = threadIdx.x & 31u;
    const unsigned T = args.u[0], H = args.u[1], stride = args.u[2], col_off = args.u[3], hw_dim = args.u[4];
    if (h >= H) return;
    const unsigned row_idx = (i < hw_dim) ? ((i & 1u) == 0u ? 1u : 2u) : 0u;
    const int p = ((const int*)args.a[3])[(size_t)row_idx * T + t];
    const int ap = p < 0 ? -p : p;
    const float c = ((const float*)args.a[1])[(size_t)ap * 32ull + i];
    float s = ((const float*)args.a[2])[(size_t)ap * 32ull + i];
    if (p < 0) s = -s;
    __nv_bfloat16* row = (__nv_bfloat16*)args.a[0] + ((size_t)t * H + h) * stride + col_off;
    const float x0 = __bfloat162float(row[2u * i]);
    const float x1 = __bfloat162float(row[2u * i + 1u]);
    row[2u * i]      = __float2bfloat16(x0 * c - x1 * s);
    row[2u * i + 1u] = __float2bfloat16(x1 * c + x0 * s);
}

// ---- Ling32: вставка строк эмбеддингов медиа `dst[dst_idx[n], :] = src[n, :]` (BF16) ----
// a0 dst [T, H] bf16; a1 src [N, H] bf16; a2 dst_idx [N] u32. u0 N, u1 H.
// Grid: (N, ceil(H/256), 1), Block: 256.
extern "C" __global__ void ling32_splice_rows_bf16(Hy4Args args) {
    const unsigned n = blockIdx.x;
    const unsigned d = blockIdx.y * 256u + threadIdx.x;
    const unsigned H = args.u[1];
    if (d >= H) return;
    const unsigned row = ((const unsigned*)args.a[2])[n];
    ((__nv_bfloat16*)args.a[0])[(size_t)row * H + d] = ((const __nv_bfloat16*)args.a[1])[(size_t)n * H + d];
}

// ---- Ling32: запись [c_kv_norm (512) || k_rot (64)] в сжатый KV-кэш [CAP, 576] bf16 ----
// a0 c_kv_norm [T, 512] bf16; a1 compressed_kv [T, 576] bf16 (k_rot в [512..576]);
// a2 kv_cache [CAP, 576] bf16; a3 pos [T] i32.
// u0 T, u1 CAP. Grid: (T, 1, 1), Block: 576? Нет: Block 256 (цикл по 576).
extern "C" __global__ void ling32_mla_kv_put(Hy4Args args) {
    const unsigned t = blockIdx.x;
    const unsigned CAP = args.u[1];
    const int p = ((const int*)args.a[3])[t];
    const unsigned slot = (unsigned)p % CAP;
    const __nv_bfloat16* ckv = (const __nv_bfloat16*)args.a[0] + (size_t)t * 512ull;
    const __nv_bfloat16* raw = (const __nv_bfloat16*)args.a[1] + (size_t)t * 576ull;
    __nv_bfloat16* dst = (__nv_bfloat16*)args.a[2] + (size_t)slot * 576ull;
    for (unsigned d = threadIdx.x; d < 576u; d += blockDim.x) {
        dst[d] = (d < 512u) ? ckv[d] : raw[d];
    }
}

// ---- Ling32: Absorbed MLA внимание для T>=1 (префилл и декод) по сжатому KV [CAP, 576] ----
// Для T=1 используем Split-K (`ling32_mla_splitk` + `ling32_mla_reduce`), для T>1 — `ling32_mla_prefill`.
// a0 q_abs [T, NH, 512] bf16; a1 q_raw [T, NH, 192] bf16 (q_rot в [128..192]);
// a2 kv_cache [CAP, 576] bf16; a3 pos [T] i32; a4 out_lat [T, NH, 512] bf16.
// u0 T, u1 NH, u2 CAP; f0 scale (1/sqrt(192)).
// Tensor Core Absorbed MLA (mma.sync.aligned.m16n8k16): 32 головы делят 1 загрузку KV[32][576].
// Grid: (T, ceil(NH/32), 1), Block: 256 (8 варпов: w_m=0..1 × 16 голов, w_o=0..3 × 128 вых. столбцов).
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
    const unsigned w_m = warp >> 2;  // 0..1 (16 голов на группу)
    const unsigned w_o = warp & 3u;  // 0..3 (4×8=32 KV для QK^T; 4×128=512 для PV)
    const unsigned gid = lane >> 2;  // 0..7
    const unsigned tid4 = lane & 3u; // 0..3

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
        // 1. Загрузка тайла KV [32, 576] BF16 в shared memory (2304 uint4 = 9 на поток)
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

        // 2. QK^T: [16, 576] @ [8, 576]^T -> s[4] (36 шагов m16n8k16)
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

        // 3. Online Softmax по строкам s_S[32][32] (8 потоков на голову × 4 столбца)
        {
            const unsigned row = tid >> 3;   // 0..31
            const unsigned sub = tid & 7u;   // 0..7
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

        // 4. Перемасштабирование O + P @ V ([16, 32] @ [32, 128]) через m16n8k16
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

    // Финальная нормализация и запись out_lat [T, NH, 512] BF16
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

// ---- Ling32: Tensor Core Split-K Absorbed MLA декод (T=1, 32 головы делят 1 загрузку KV!) ----
// a0 q_abs [1, NH, 512] bf16; a1 q_raw [1, NH, 192] bf16; a2 kv_cache [CAP, 576] bf16;
// a3 pos [1] i32; a4 part_m [NH, S] f32; a5 part_l [NH, S] f32; a6 part_o [NH, S, 512] f32.
// u0 S, u1 NH, u2 CAP; f0 scale.
// Grid: (S, ceil(NH/32), 1), Block: 256 (8 варпов: w_m=0..1 × 16 голов, w_o=0..3 × 128 вых. столбцов).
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
    const unsigned w_m = warp >> 2;  // 0..1 (16 голов на группу)
    const unsigned w_o = warp & 3u;  // 0..3 (4×8=32 KV для QK^T; 4×128=512 для PV)
    const unsigned gid = lane >> 2;  // 0..7
    const unsigned tid4 = lane & 3u; // 0..3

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
        // 1. Загрузка тайла KV [32, 576] BF16 в shared memory ОДИН раз на все 32 головы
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

        // 2. QK^T: [16, 576] @ [8, 576]^T -> s[4]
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

        // 3. Online Softmax по строкам s_S[32][32]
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

        // 4. Перемасштабирование O + P @ V ([16, 32] @ [32, 128])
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

    // Запись частичных (m, l, o) для каждого сплита sp и головы h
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

// ---- Ling32: редукция S сплитов MLA -> out_lat [1, NH, 512] bf16 ----
// a0 part_m [NH, S] f32; a1 part_l [NH, S] f32; a2 part_o [NH, S, 512] f32; a3 out [1, NH, 512] bf16.
// u0 S. Grid: (NH, 1, 1), Block: 128.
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

// ---- Ling32: head-wise sigmoid gate для MLA: out[t, h, d] *= sigmoid(gate[t, h]) ----
// a0 x [T, NH, 128] bf16 (in-place); a1 gate [T, NH] bf16.
// u0 T, u1 NH. Grid: (T, NH, 1), Block: 128.
extern "C" __global__ void ling32_mla_head_gate(Hy4Args args) {
    const unsigned t = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const unsigned NH = args.u[1];
    const float g = __bfloat162float(((const __nv_bfloat16*)args.a[1])[(size_t)t * NH + h]);
    const float sig = 1.0f / (1.0f + expf(-g));
    __nv_bfloat16* p = (__nv_bfloat16*)args.a[0] + ((size_t)t * NH + h) * 128ull + d;
    *p = __float2bfloat16(__bfloat162float(*p) * sig);
}

// ---- Ling32: групповой роутер (512 экспертов, 8 групп × 64, top-2/группа → top-4 группы → top-8) ----
// a0 logits [T, 512] f32; a1 expert_bias [512] f32; a2 out_idx [T*8] u32; a3 out_w [T*8] f32.
// u0 T, u1 E (512), u2 n_group (8), u3 topk_group (4), u4 K (8); f0 routed_scale (2.5).
// Grid: (T, 1, 1), Block: 256 (8 варпов × 32 потока; 1 варп на группу для E=512, NG=8).
extern "C" __global__ void ling32_router_group_topk(Hy4Args args) {
    __shared__ float s_raw[512];
    __shared__ float s_bias[512];
    __shared__ float s_grp[16];
    __shared__ int s_gmask[16];
    __shared__ float s_wmax[8];
    __shared__ unsigned s_widx[8];
    __shared__ unsigned s_chosen[16];
    __shared__ float s_craw[16];

    const unsigned t = blockIdx.x;
    const unsigned tid = threadIdx.x;
    const unsigned warp = tid >> 5;
    const unsigned lane = tid & 31u;
    const unsigned E = args.u[1];
    const unsigned NG = args.u[2], TG = args.u[3], K = args.u[4];
    const unsigned GSIZE = E / NG;
    const float rscale = args.f[0];

    const float* lg = (const float*)args.a[0] + (size_t)t * E;
    const float* eb = (const float*)args.a[1];

    // 1. Sigmoid + expert_bias параллельно всеми 256 потоками
    for (unsigned e = tid; e < E; e += 256u) {
        const float sc = 1.0f / (1.0f + expf(-lg[e]));
        s_raw[e] = sc;
        s_bias[e] = sc + eb[e];
    }
    __syncthreads();

    // 2. Top-2 по каждой группе: 1 варп на группу (быстро для NG <= 8)
    for (unsigned g = warp; g < NG; g += 8u) {
        const unsigned base = g * GSIZE;
        float b1 = -INFINITY, b2 = -INFINITY;
        for (unsigned i = lane; i < GSIZE; i += 32u) {
            const float v = s_bias[base + i];
            if (v > b1) { b2 = b1; b1 = v; }
            else if (v > b2) { b2 = v; }
        }
        // Варп-редукция пары (b1, b2)
        for (int off = 16; off > 0; off >>= 1) {
            const float o1 = __shfl_down_sync(0xffffffffu, b1, off);
            const float o2 = __shfl_down_sync(0xffffffffu, b2, off);
            if (o1 > b1) {
                b2 = fmaxf(b1, o2);
                b1 = o1;
            } else if (o1 > b2) {
                b2 = o1;
            }
        }
        if (lane == 0) {
            s_grp[g] = b1 + b2;
            s_gmask[g] = 0;
        }
    }
    __syncthreads();

    // 3. Выбор TG лучших групп (NG <= 16 — доли микросекунды в потоке 0)
    if (tid == 0) {
        for (unsigned pick = 0; pick < TG; ++pick) {
            float best = -INFINITY;
            int bi = 0;
            for (unsigned g = 0; g < NG; ++g) {
                if (!s_gmask[g] && s_grp[g] > best) { best = s_grp[g]; bi = (int)g; }
            }
            s_gmask[bi] = 1;
        }
    }
    __syncthreads();

    // 4. Маскирование невыбранных групп в s_bias
    for (unsigned e = tid; e < E; e += 256u) {
        const unsigned g = e / GSIZE;
        if (!s_gmask[g]) s_bias[e] = -INFINITY;
    }
    __syncthreads();

    // 5. Параллельный блочный top-K по всем 256 потокам (K=8)
    for (unsigned k = 0; k < K; ++k) {
        float best = -INFINITY;
        unsigned bi = E;
        for (unsigned e = tid; e < E; e += 256u) {
            const float v = s_bias[e];
            if (v > best || (v == best && e < bi)) { best = v; bi = e; }
        }
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, best, off);
            const unsigned oi = __shfl_down_sync(0xffffffffu, bi, off);
            if (ov > best || (ov == best && oi < bi)) { best = ov; bi = oi; }
        }
        if (lane == 0) {
            s_wmax[warp] = best;
            s_widx[warp] = bi;
        }
        __syncthreads();
        if (tid == 0) {
            float gb = -INFINITY;
            unsigned gi = 0;
            for (unsigned w = 0; w < 8u; ++w) {
                const float v = s_wmax[w];
                const unsigned idx = s_widx[w];
                if (v > gb || (v == gb && idx < gi)) { gb = v; gi = idx; }
            }
            s_chosen[k] = gi;
            s_craw[k] = s_raw[gi];
            s_bias[gi] = -INFINITY;
        }
        __syncthreads();
    }

    if (tid == 0) {
        float sum = 0.0f;
        for (unsigned k = 0; k < K; ++k) sum += s_craw[k];
        const float inv = rscale / (sum + 1e-20f);
        unsigned* o_idx = (unsigned*)args.a[2] + (size_t)t * K;
        float* o_w = (float*)args.a[3] + (size_t)t * K;
        for (unsigned k = 0; k < K; ++k) {
            o_idx[k] = s_chosen[k];
            o_w[k] = s_craw[k] * inv;
        }
    }
}

// ---- Ling32: батчевый BMM для Absorbed MLA (q_nope @ W_uk и o_lat @ W_uv^T) ----
// a0 x [T, NH, in_stride] bf16; a1 w [NH, N, K] bf16 (строки по K); a2 out [T, NH, N] bf16.
// u0 T, u1 NH, u2 N, u3 K (кратен 4, <= 512), u4 in_stride.
// Grid: (NH, ceil(N/4), T), Block: 128 (4 варпа, 1 варп на выходную координату n).
extern "C" __global__ void ling32_mla_bmm_bf16(Hy4Args args) {
    __shared__ float sx[512];
    const unsigned h = blockIdx.x;
    const unsigned n_base = blockIdx.y * 4u;
    const unsigned t = blockIdx.z;
    const unsigned tid = threadIdx.x;
    const unsigned warp = tid >> 5;
    const unsigned lane = tid & 31u;
    const unsigned NH = args.u[1], N = args.u[2], K = args.u[3], in_stride = args.u[4];

    const __nv_bfloat16* x_row = (const __nv_bfloat16*)args.a[0]
        + ((size_t)t * NH + h) * (size_t)in_stride;
    for (unsigned k = tid; k < K; k += 128u) {
        sx[k] = __bfloat162float(x_row[k]);
    }
    __syncthreads();

    const unsigned n = n_base + warp;
    if (n >= N) return;
    const __nv_bfloat16* w_row = (const __nv_bfloat16*)args.a[1]
        + ((size_t)h * N + n) * (size_t)K;

    float acc = 0.0f;
    for (unsigned k = lane * 4u; k < K; k += 128u) {
        const uint2 v = *(const uint2*)(w_row + k);
        const __nv_bfloat16* b = (const __nv_bfloat16*)&v;
        acc += sx[k + 0] * __bfloat162float(b[0])
             + sx[k + 1] * __bfloat162float(b[1])
             + sx[k + 2] * __bfloat162float(b[2])
             + sx[k + 3] * __bfloat162float(b[3]);
    }
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) {
        ((__nv_bfloat16*)args.a[2])[((size_t)t * NH + h) * (size_t)N + n] = __float2bfloat16(acc);
    }
}

// ---- Ling32: SwiGLU с по-экспертным alpha и ограничением swiglu_limit ----
// a0 gu [pairs, 2*I] (f16 если u2==0, bf16 если u2==1); a1 alpha [E] f32 (или 0 для плотных);
// a2 idx [pairs] u32 (или 0); a3 out [pairs, I] (того же типа).
// u0 pairs, u1 I, u2 is_bf16; f0 limit (0.0 = без ограничения).
// Grid: (pairs, ceil(I/256), 1), Block: 256.
extern "C" __global__ void ling32_swiglu_alpha_limit(Hy4Args args) {
    const unsigned p = blockIdx.x;
    const unsigned d = blockIdx.y * blockDim.x + threadIdx.x;
    const unsigned I = args.u[1], is_bf16 = args.u[2];
    if (d >= I) return;
    const float limit = args.f[0];
    float alpha = 1.0f;
    if (args.a[1] && args.a[2]) {
        const unsigned e = ((const unsigned*)args.a[2])[p];
        alpha = ((const float*)args.a[1])[e];
    }
    const size_t base = (size_t)p * (size_t)(2u * I);
    float g, u;
    if (is_bf16) {
        const __nv_bfloat16* src = (const __nv_bfloat16*)args.a[0];
        g = __bfloat162float(src[base + d]) * alpha;
        u = __bfloat162float(src[base + I + d]) * alpha;
    } else {
        const __half* src = (const __half*)args.a[0];
        g = __half2float(src[base + d]) * alpha;
        u = __half2float(src[base + I + d]) * alpha;
    }
    g = g / (1.0f + expf(-g));
    if (limit > 0.0f) {
        g = fminf(g, limit);
        u = fmaxf(-limit, fminf(limit, u));
    }
    const float y = g * u;
    if (is_bf16) {
        ((__nv_bfloat16*)args.a[3])[(size_t)p * I + d] = __float2bfloat16(y);
    } else {
        ((__half*)args.a[3])[(size_t)p * I + d] = __float2half(y);
    }
}

// ---- Ling32: взвешенная сумма down_proj [T*K, H] (F16 или BF16) * (w * alpha_dn[e]) -> [T, H] BF16 ----
// a0 dn [T*K, H] (f16 если u3==0, bf16 если u3==1); a1 alpha_dn [E] f32; a2 idx [T*K] u32; a3 w [T*K] f32; a4 out [T, H] bf16.
// u0 T, u1 K, u2 H, u3 is_bf16. Grid: (T, ceil(H/256), 1), Block: 256.
extern "C" __global__ void ling32_weighted_sum_alpha(Hy4Args args) {
    const unsigned t = blockIdx.x;
    const unsigned d = blockIdx.y * blockDim.x + threadIdx.x;
    const unsigned K = args.u[1], H = args.u[2], is_bf16 = args.u[3];
    if (d >= H) return;
    const float* ad = (const float*)args.a[1];
    const unsigned* idx = (const unsigned*)args.a[2];
    const float* w = (const float*)args.a[3];
    float acc = 0.0f;
    if (is_bf16) {
        const __nv_bfloat16* dn = (const __nv_bfloat16*)args.a[0];
        for (unsigned s = 0; s < K; ++s) {
            const unsigned p = t * K + s;
            const unsigned e = idx[p];
            acc += __bfloat162float(dn[(size_t)p * H + d]) * (w[p] * ad[e]);
        }
    } else {
        const __half* dn = (const __half*)args.a[0];
        for (unsigned s = 0; s < K; ++s) {
            const unsigned p = t * K + s;
            const unsigned e = idx[p];
            acc += __half2float(dn[(size_t)p * H + d]) * (w[p] * ad[e]);
        }
    }
    ((__nv_bfloat16*)args.a[4])[(size_t)t * H + d] = __float2bfloat16(acc);
}

// ---- Ling32: слитый scatter-add BF16 с весом: acc[tok_ids[n], d] += bf16(dn[n, d]) * w[n] ----
// a0 acc [T, H] f32 (in-place); a1 dn [N, H] bf16; a2 w [N] f32; a3 tok_ids [N] u32.
// u0 N, u1 H. Grid: (N, ceil(H/256), 1), Block: 256.
extern "C" __global__ void ling32_scatter_add_bf16_w(Hy4Args args) {
    const unsigned n = blockIdx.x;
    const unsigned d = blockIdx.y * blockDim.x + threadIdx.x;
    const unsigned H = args.u[1];
    if (d >= H) return;
    const unsigned tok = ((const unsigned*)args.a[3])[n];
    const float w = ((const float*)args.a[2])[n];
    const float v = __bfloat162float(((const __nv_bfloat16*)args.a[1])[(size_t)n * H + d]) * w;
    atomicAdd((float*)args.a[0] + (size_t)tok * H + d, v);
}
