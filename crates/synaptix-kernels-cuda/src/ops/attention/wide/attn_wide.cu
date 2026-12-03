// Внимание с одной широкой головой (VAE SD/FLUX: mid-блок, d = 512):
//   O = softmax(scale · Q·Kᵀ) · V,  Q, K, V, O — BF16 [B, N, 512] подряд.
// FlashAttention-2 на mma.sync m16n8k16 (BF16 → F32) без матрицы оценок.
// Блок — 4 варпа × 16 запросов; выход делится по столбцам на две половины по
// 256 (blockIdx.y): аккумулятор 16×256 на варп помещается в регистры, а Q·Kᵀ на
// полной глубине 512 считается в каждой половине. Q и тайлы K (16 ключей: блоку на sm_120 доступно ≤ 99 КБ) и
// V (16 × 256) — в динамической общей памяти.
#include <cuda_bf16.h>

#define AW_D 512
#define AW_DV 256
#define AW_BQ 64
#define AW_BK 16
#define AW_QS (AW_D + 8)
#define AW_VS (AW_DV + 8)
#define AW_NEG_INF (__int_as_float(0xFF800000))

__device__ __forceinline__ unsigned aw_pack(float lo, float hi) {
  __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<unsigned*>(&v);
}

__device__ __forceinline__ void aw_mma(float* c, const unsigned* a, unsigned b0, unsigned b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

extern "C" __global__ void __launch_bounds__(128) attn_wide_bf16(
    const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V, __nv_bfloat16* __restrict__ O, int N, float scale) {
  extern __shared__ __align__(16) unsigned char aw_smem[];
  __nv_bfloat16* qs = reinterpret_cast<__nv_bfloat16*>(aw_smem);
  __nv_bfloat16* ks = qs + AW_BQ * AW_QS;
  __nv_bfloat16* vs = ks + AW_BK * AW_QS;

  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int g = lane >> 2, t = lane & 3;
  const long base = (long)blockIdx.z * N * AW_D;
  const int dv0 = blockIdx.y * AW_DV;
  const int qblk = blockIdx.x * AW_BQ;

  for (int i = threadIdx.x; i < AW_BQ * (AW_D / 8); i += blockDim.x) {
    const int r = i / (AW_D / 8), c = (i % (AW_D / 8)) * 8;
    uint4 v = make_uint4(0, 0, 0, 0);
    if (qblk + r < N) v = *reinterpret_cast<const uint4*>(Q + base + (long)(qblk + r) * AW_D + c);
    *reinterpret_cast<uint4*>(qs + r * AW_QS + c) = v;
  }

  const int qa = qblk + warp * 16 + g, qb = qa + 8;
  const __nv_bfloat16* qra = qs + (warp * 16 + g) * AW_QS;
  const __nv_bfloat16* qrb = qra + 8 * AW_QS;

  float o[AW_DV / 8][4];
#pragma unroll
  for (int i = 0; i < AW_DV / 8; i++) { o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f; }
  float m_a = AW_NEG_INF, m_b = AW_NEG_INF, l_a = 0.f, l_b = 0.f;

  for (int k0 = 0; k0 < N; k0 += AW_BK) {
    __syncthreads();
    for (int i = threadIdx.x; i < AW_BK * (AW_D / 8); i += blockDim.x) {
      const int r = i / (AW_D / 8), c = (i % (AW_D / 8)) * 8;
      uint4 v = make_uint4(0, 0, 0, 0);
      if (k0 + r < N) v = *reinterpret_cast<const uint4*>(K + base + (long)(k0 + r) * AW_D + c);
      *reinterpret_cast<uint4*>(ks + r * AW_QS + c) = v;
    }
    for (int i = threadIdx.x; i < AW_BK * (AW_DV / 8); i += blockDim.x) {
      const int r = i / (AW_DV / 8), c = (i % (AW_DV / 8)) * 8;
      uint4 v = make_uint4(0, 0, 0, 0);
      if (k0 + r < N) v = *reinterpret_cast<const uint4*>(V + base + (long)(k0 + r) * AW_D + dv0 + c);
      *reinterpret_cast<uint4*>(vs + r * AW_VS + c) = v;
    }
    __syncthreads();

    float s[AW_BK / 8][4];
#pragma unroll
    for (int j = 0; j < AW_BK / 8; j++) s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.f;
#pragma unroll 4
    for (int kc = 0; kc < AW_D / 16; kc++) {
      const int c = kc * 16 + 2 * t;
      unsigned a[4];
      a[0] = *reinterpret_cast<const unsigned*>(qra + c);
      a[1] = *reinterpret_cast<const unsigned*>(qrb + c);
      a[2] = *reinterpret_cast<const unsigned*>(qra + c + 8);
      a[3] = *reinterpret_cast<const unsigned*>(qrb + c + 8);
#pragma unroll
      for (int j = 0; j < AW_BK / 8; j++) {
        const __nv_bfloat16* kr = ks + (j * 8 + g) * AW_QS + c;
        aw_mma(s[j], a, *reinterpret_cast<const unsigned*>(kr), *reinterpret_cast<const unsigned*>(kr + 8));
      }
    }
    float mx_a = m_a, mx_b = m_b;
#pragma unroll
    for (int j = 0; j < AW_BK / 8; j++) {
#pragma unroll
      for (int e = 0; e < 2; e++) {
        const bool ok = k0 + j * 8 + 2 * t + e < N;
        s[j][e] = ok ? s[j][e] * scale : AW_NEG_INF;
        s[j][2 + e] = ok ? s[j][2 + e] * scale : AW_NEG_INF;
        mx_a = fmaxf(mx_a, s[j][e]);
        mx_b = fmaxf(mx_b, s[j][2 + e]);
      }
    }
#pragma unroll
    for (int off = 1; off < 4; off <<= 1) {
      mx_a = fmaxf(mx_a, __shfl_xor_sync(0xffffffffu, mx_a, off));
      mx_b = fmaxf(mx_b, __shfl_xor_sync(0xffffffffu, mx_b, off));
    }
    const float ca = (m_a == AW_NEG_INF) ? 0.f : __expf(m_a - mx_a);
    const float cb = (m_b == AW_NEG_INF) ? 0.f : __expf(m_b - mx_b);
    m_a = mx_a;
    m_b = mx_b;
    float sum_a = 0.f, sum_b = 0.f;
#pragma unroll
    for (int j = 0; j < AW_BK / 8; j++) {
#pragma unroll
      for (int e = 0; e < 2; e++) {
        const float pa = (s[j][e] == AW_NEG_INF) ? 0.f : __expf(s[j][e] - m_a);
        const float pb = (s[j][2 + e] == AW_NEG_INF) ? 0.f : __expf(s[j][2 + e] - m_b);
        s[j][e] = pa;
        s[j][2 + e] = pb;
        sum_a += pa;
        sum_b += pb;
      }
    }
    l_a = l_a * ca + sum_a;
    l_b = l_b * cb + sum_b;
#pragma unroll
    for (int i = 0; i < AW_DV / 8; i++) {
      o[i][0] *= ca; o[i][1] *= ca;
      o[i][2] *= cb; o[i][3] *= cb;
    }
#pragma unroll
    for (int kk = 0; kk < AW_BK / 16; kk++) {
      unsigned pf[4];
      pf[0] = aw_pack(s[2 * kk][0], s[2 * kk][1]);
      pf[1] = aw_pack(s[2 * kk][2], s[2 * kk][3]);
      pf[2] = aw_pack(s[2 * kk + 1][0], s[2 * kk + 1][1]);
      pf[3] = aw_pack(s[2 * kk + 1][2], s[2 * kk + 1][3]);
      const __nv_bfloat16* v0 = vs + (kk * 16 + 2 * t) * AW_VS;
#pragma unroll
      for (int d = 0; d < AW_DV / 8; d++) {
        const int col = d * 8 + g;
        __nv_bfloat162 b0v, b1v;
        b0v.x = v0[col];
        b0v.y = v0[AW_VS + col];
        b1v.x = v0[8 * AW_VS + col];
        b1v.y = v0[9 * AW_VS + col];
        aw_mma(o[d], pf, *reinterpret_cast<unsigned*>(&b0v), *reinterpret_cast<unsigned*>(&b1v));
      }
    }
  }
#pragma unroll
  for (int off = 1; off < 4; off <<= 1) {
    l_a += __shfl_xor_sync(0xffffffffu, l_a, off);
    l_b += __shfl_xor_sync(0xffffffffu, l_b, off);
  }
  const float ia = l_a > 0.f ? 1.f / l_a : 0.f;
  const float ib = l_b > 0.f ? 1.f / l_b : 0.f;
#pragma unroll
  for (int d = 0; d < AW_DV / 8; d++) {
    const int c = dv0 + d * 8 + 2 * t;
    if (qa < N) *reinterpret_cast<__nv_bfloat162*>(O + base + (long)qa * AW_D + c) = __floats2bfloat162_rn(o[d][0] * ia, o[d][1] * ia);
    if (qb < N) *reinterpret_cast<__nv_bfloat162*>(O + base + (long)qb * AW_D + c) = __floats2bfloat162_rn(o[d][2] * ib, o[d][3] * ib);
  }
}
