// Слитое внимание с разложенной относительной позицией (SAM / ViTDet, MViTv2):
//   O = softmax(scale · Q·Kᵀ + B) · V,   B[q, k] = rel_h[q, k / S] + rel_w[q, k % S],
// где ключи лежат сеткой S×S (k = kh·S + kw). Q, K, V — BF16 [G, N, 64],
// rel_h / rel_w — F32 [G, N, S], O — BF16 [G, N, 64]. Матрица оценок не
// материализуется: FlashAttention-2 на mma.sync m16n8k16 (BF16 → F32),
// онлайн-softmax в регистрах. Блок — 4 варпа × 16 запросов, тайл ключей 64.
#include <cuda_bf16.h>

#define AR_D 64
#define AR_BQ 64
#define AR_BK 64
#define AR_NEG_INF (__int_as_float(0xFF800000))

__device__ __forceinline__ unsigned ar_pack(float lo, float hi) {
  __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<unsigned*>(&v);
}

__device__ __forceinline__ void ar_mma(float* c, const unsigned* a, unsigned b0, unsigned b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

extern "C" __global__ void __launch_bounds__(128) attn_relpos_bf16(
    const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V, const float* __restrict__ RH, const float* __restrict__ RW,
    __nv_bfloat16* __restrict__ O, int N, int S, float scale) {
  __shared__ __align__(16) __nv_bfloat16 ks[AR_BK][AR_D + 8];
  __shared__ __align__(16) __nv_bfloat16 vs[AR_BK][AR_D + 8];

  const int g_idx = blockIdx.y;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int g = lane >> 2, t = lane & 3;
  const long base = (long)g_idx * N * AR_D;
  const long rbase = (long)g_idx * N * S;
  const int q0 = blockIdx.x * AR_BQ + warp * 16;
  const int qa = q0 + g, qb = q0 + g + 8;
  const bool va = qa < N, vb = qb < N;

  // Фрагменты Q (A-операнд), 4 куска по 16 по размерности головы.
  unsigned qf[4][4];
#pragma unroll
  for (int kc = 0; kc < 4; kc++) {
    const int c = kc * 16 + 2 * t;
    const unsigned z = 0u;
    qf[kc][0] = va ? *reinterpret_cast<const unsigned*>(Q + base + (long)qa * AR_D + c) : z;
    qf[kc][1] = vb ? *reinterpret_cast<const unsigned*>(Q + base + (long)qb * AR_D + c) : z;
    qf[kc][2] = va ? *reinterpret_cast<const unsigned*>(Q + base + (long)qa * AR_D + c + 8) : z;
    qf[kc][3] = vb ? *reinterpret_cast<const unsigned*>(Q + base + (long)qb * AR_D + c + 8) : z;
  }

  float o[8][4];
#pragma unroll
  for (int i = 0; i < 8; i++) { o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f; }
  float m_a = AR_NEG_INF, m_b = AR_NEG_INF, l_a = 0.f, l_b = 0.f;
  const float* rh_a = RH + rbase + (long)(va ? qa : 0) * S;
  const float* rw_a = RW + rbase + (long)(va ? qa : 0) * S;
  const float* rh_b = RH + rbase + (long)(vb ? qb : 0) * S;
  const float* rw_b = RW + rbase + (long)(vb ? qb : 0) * S;

  for (int k0 = 0; k0 < N; k0 += AR_BK) {
    __syncthreads();
    // Тайл K и V в общую память: 64 ключа × 64 элемента, по 16 байт на загрузку.
    for (int i = threadIdx.x; i < AR_BK * (AR_D / 8); i += blockDim.x) {
      const int r = i / (AR_D / 8), c = (i % (AR_D / 8)) * 8;
      uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
      if (k0 + r < N) {
        kv = *reinterpret_cast<const uint4*>(K + base + (long)(k0 + r) * AR_D + c);
        vv = *reinterpret_cast<const uint4*>(V + base + (long)(k0 + r) * AR_D + c);
      }
      *reinterpret_cast<uint4*>(&ks[r][c]) = kv;
      *reinterpret_cast<uint4*>(&vs[r][c]) = vv;
    }
    __syncthreads();

    // S = Q·Kᵀ: 8 тайлов по 8 ключей.
    float s[8][4];
#pragma unroll
    for (int j = 0; j < 8; j++) {
      s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.f;
#pragma unroll
      for (int kc = 0; kc < 4; kc++) {
        const unsigned b0 = *reinterpret_cast<const unsigned*>(&ks[j * 8 + g][kc * 16 + 2 * t]);
        const unsigned b1 = *reinterpret_cast<const unsigned*>(&ks[j * 8 + g][kc * 16 + 2 * t + 8]);
        ar_mma(s[j], qf[kc], b0, b1);
      }
    }
    // Масштаб, смещение относительной позиции, маска хвоста.
    float mx_a = m_a, mx_b = m_b;
#pragma unroll
    for (int j = 0; j < 8; j++) {
#pragma unroll
      for (int e = 0; e < 2; e++) {
        const int key = k0 + j * 8 + 2 * t + e;
        if (key < N) {
          const int kh = key / S, kw = key - kh * S;
          s[j][e] = s[j][e] * scale + __ldg(rh_a + kh) + __ldg(rw_a + kw);
          s[j][2 + e] = s[j][2 + e] * scale + __ldg(rh_b + kh) + __ldg(rw_b + kw);
        } else {
          s[j][e] = AR_NEG_INF;
          s[j][2 + e] = AR_NEG_INF;
        }
        mx_a = fmaxf(mx_a, s[j][e]);
        mx_b = fmaxf(mx_b, s[j][2 + e]);
      }
    }
#pragma unroll
    for (int off = 1; off < 4; off <<= 1) {
      mx_a = fmaxf(mx_a, __shfl_xor_sync(0xffffffffu, mx_a, off));
      mx_b = fmaxf(mx_b, __shfl_xor_sync(0xffffffffu, mx_b, off));
    }
    const float ca = (m_a == AR_NEG_INF) ? 0.f : __expf(m_a - mx_a);
    const float cb = (m_b == AR_NEG_INF) ? 0.f : __expf(m_b - mx_b);
    m_a = mx_a;
    m_b = mx_b;
    float sum_a = 0.f, sum_b = 0.f;
#pragma unroll
    for (int j = 0; j < 8; j++) {
#pragma unroll
      for (int e = 0; e < 2; e++) {
        const float pa = (s[j][e] == AR_NEG_INF) ? 0.f : __expf(s[j][e] - m_a);
        const float pb = (s[j][2 + e] == AR_NEG_INF) ? 0.f : __expf(s[j][2 + e] - m_b);
        s[j][e] = pa;
        s[j][2 + e] = pb;
        sum_a += pa;
        sum_b += pb;
      }
    }
    l_a = l_a * ca + sum_a;
    l_b = l_b * cb + sum_b;
#pragma unroll
    for (int i = 0; i < 8; i++) {
      o[i][0] *= ca; o[i][1] *= ca;
      o[i][2] *= cb; o[i][3] *= cb;
    }
    // O += P·V: P из C-фрагментов двух соседних тайлов → A-фрагмент m16k16.
#pragma unroll
    for (int kk = 0; kk < 4; kk++) {
      unsigned pf[4];
      pf[0] = ar_pack(s[2 * kk][0], s[2 * kk][1]);
      pf[1] = ar_pack(s[2 * kk][2], s[2 * kk][3]);
      pf[2] = ar_pack(s[2 * kk + 1][0], s[2 * kk + 1][1]);
      pf[3] = ar_pack(s[2 * kk + 1][2], s[2 * kk + 1][3]);
      const int kr = kk * 16 + 2 * t;
#pragma unroll
      for (int d = 0; d < 8; d++) {
        const int col = d * 8 + g;
        __nv_bfloat162 b0v, b1v;
        b0v.x = vs[kr][col];
        b0v.y = vs[kr + 1][col];
        b1v.x = vs[kr + 8][col];
        b1v.y = vs[kr + 9][col];
        ar_mma(o[d], pf, *reinterpret_cast<unsigned*>(&b0v), *reinterpret_cast<unsigned*>(&b1v));
      }
    }
  }

  // Строчные суммы — по четвёрке потоков строки.
#pragma unroll
  for (int off = 1; off < 4; off <<= 1) {
    l_a += __shfl_xor_sync(0xffffffffu, l_a, off);
    l_b += __shfl_xor_sync(0xffffffffu, l_b, off);
  }
  const float ia = l_a > 0.f ? 1.f / l_a : 0.f;
  const float ib = l_b > 0.f ? 1.f / l_b : 0.f;
#pragma unroll
  for (int d = 0; d < 8; d++) {
    const int c = d * 8 + 2 * t;
    if (va) *reinterpret_cast<__nv_bfloat162*>(O + base + (long)qa * AR_D + c) = __floats2bfloat162_rn(o[d][0] * ia, o[d][1] * ia);
    if (vb) *reinterpret_cast<__nv_bfloat162*>(O + base + (long)qb * AR_D + c) = __floats2bfloat162_rn(o[d][2] * ib, o[d][3] * ib);
  }
}
