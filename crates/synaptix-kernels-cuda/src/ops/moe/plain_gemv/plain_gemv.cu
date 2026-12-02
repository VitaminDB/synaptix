// Индексный GEMV по плотным (неквантованным) экспертам MoE: веса эксперта —
// отдельная матрица [N, K] того же типа, что активация (BF16 или F16), её
// адрес берётся из таблицы `w_table[e]`, номер эксперта пары — `idx[p]` на
// карте. Шаг декода MoE без выгрузок на хост — его захватывает CUDA-граф.
//
// Варп считает одну строку: 8 элементов на поток за загрузку (16 байт),
// накопление в f32, свёртка по варпу. K кратно 8, строки выровнены на 16 байт.
#include <cuda_fp16.h>
#include <cuda_bf16.h>

#define PG_WARPS 8

__device__ __forceinline__ float pg_f(__half v) { return __half2float(v); }
__device__ __forceinline__ float pg_f(__nv_bfloat16 v) { return __bfloat162float(v); }
__device__ __forceinline__ void pg_st(__half* p, float v) { *p = __float2half(v); }
__device__ __forceinline__ void pg_st(__nv_bfloat16* p, float v) { *p = __float2bfloat16(v); }

#define PG_ROWS 4

// Варп считает PG_ROWS строк сразу: кусок активации читается один раз,
// загрузки весов всех строк идут параллельно. acc[r] — свёрнутая по варпу сумма.
template <typename T>
__device__ __forceinline__ void pg_dot_rows(const T* __restrict__ w0, unsigned nrows, const T* __restrict__ x,
                                            unsigned K, unsigned lane, float* acc) {
    float s[PG_ROWS];
#pragma unroll
    for (int r = 0; r < PG_ROWS; ++r) s[r] = 0.f;
    for (unsigned c = lane * 8; c < K; c += 32 * 8) {
        const uint4 b = *reinterpret_cast<const uint4*>(x + c);
        uint4 a[PG_ROWS];
#pragma unroll
        for (int r = 0; r < PG_ROWS; ++r)
            a[r] = (r < (int)nrows) ? __ldg(reinterpret_cast<const uint4*>(w0 + (size_t)r * K + c)) : make_uint4(0, 0, 0, 0);
        const T* pb = reinterpret_cast<const T*>(&b);
#pragma unroll
        for (int r = 0; r < PG_ROWS; ++r) {
            const T* pa = reinterpret_cast<const T*>(&a[r]);
#pragma unroll
            for (int i = 0; i < 8; ++i) s[r] = fmaf(pg_f(pa[i]), pg_f(pb[i]), s[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < PG_ROWS; ++r) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) s[r] += __shfl_xor_sync(0xffffffffu, s[r], o);
        acc[r] = s[r];
    }
}

// out[p, row] = W_{idx[p]}[row, :] · x_p ;  x_p = xb[p] при rows_per_pair, иначе xb[0].
template <typename T>
__device__ __forceinline__ void pg_indexed(const unsigned long long* __restrict__ w_table, const unsigned* __restrict__ idx,
                                           const T* __restrict__ xb, T* __restrict__ out, unsigned N, unsigned K,
                                           unsigned experts, int rows_per_pair) {
    const unsigned p = blockIdx.y;
    const unsigned e = idx[p];
    const unsigned lane = threadIdx.x & 31;
    const unsigned row = (blockIdx.x * PG_WARPS + (threadIdx.x >> 5)) * PG_ROWS;
    if (e >= experts || row >= N) return;
    const unsigned nrows = min((unsigned)PG_ROWS, N - row);
    const T* w = reinterpret_cast<const T*>(w_table[e]) + (size_t)row * K;
    const T* x = xb + (rows_per_pair ? (size_t)p * K : 0);
    float acc[PG_ROWS];
    pg_dot_rows(w, nrows, x, K, lane, acc);
    if (lane < nrows) {
        float v = acc[0];
#pragma unroll
        for (int r = 1; r < PG_ROWS; ++r) v = (lane == (unsigned)r) ? acc[r] : v;
        pg_st(out + (size_t)p * N + row + lane, v);
    }
}

// acc[row] += Σ_p pw[p] · (W_{idx[p]}[row, :] · x_p) — пары внутри одного варпа, без атомиков.
template <typename T>
__device__ __forceinline__ void pg_indexed_acc(const unsigned long long* __restrict__ w_table, const unsigned* __restrict__ idx,
                                               const float* __restrict__ pw, const T* __restrict__ xb,
                                               float* __restrict__ accum, unsigned N, unsigned K, unsigned experts,
                                               unsigned pairs, int rows_per_pair) {
    const unsigned lane = threadIdx.x & 31;
    const unsigned row = (blockIdx.x * PG_WARPS + (threadIdx.x >> 5)) * PG_ROWS;
    if (row >= N) return;
    const unsigned nrows = min((unsigned)PG_ROWS, N - row);
    float tot[PG_ROWS];
#pragma unroll
    for (int r = 0; r < PG_ROWS; ++r) tot[r] = 0.f;
    for (unsigned p = 0; p < pairs; ++p) {
        const unsigned e = idx[p];
        if (e >= experts) continue;
        const T* w = reinterpret_cast<const T*>(w_table[e]) + (size_t)row * K;
        const T* x = xb + (rows_per_pair ? (size_t)p * K : 0);
        float a[PG_ROWS];
        pg_dot_rows(w, nrows, x, K, lane, a);
#pragma unroll
        for (int r = 0; r < PG_ROWS; ++r) tot[r] = fmaf(pw[p], a[r], tot[r]);
    }
    if (lane < nrows) {
        float v = tot[0];
#pragma unroll
        for (int r = 1; r < PG_ROWS; ++r) v = (lane == (unsigned)r) ? tot[r] : v;
        accum[row + lane] += v;
    }
}

#define PG_ENTRY(SUF, T)                                                                                       \
    extern "C" __global__ void plain_gemv_indexed_##SUF(const unsigned long long* __restrict__ w_table,        \
                                                        const unsigned* __restrict__ idx, const T* __restrict__ xb, \
                                                        T* __restrict__ out, unsigned N, unsigned K,          \
                                                        unsigned experts, int rows_per_pair) {                 \
        pg_indexed<T>(w_table, idx, xb, out, N, K, experts, rows_per_pair);                                    \
    }                                                                                                          \
    extern "C" __global__ void plain_gemv_indexed_acc_##SUF(                                                   \
        const unsigned long long* __restrict__ w_table, const unsigned* __restrict__ idx,                      \
        const float* __restrict__ pw, const T* __restrict__ xb, float* __restrict__ acc, unsigned N, unsigned K, \
        unsigned experts, unsigned pairs, int rows_per_pair) {                                                 \
        pg_indexed_acc<T>(w_table, idx, pw, xb, acc, N, K, experts, pairs, rows_per_pair);                     \
    }

PG_ENTRY(bf16, __nv_bfloat16)
PG_ENTRY(f16, __half)
