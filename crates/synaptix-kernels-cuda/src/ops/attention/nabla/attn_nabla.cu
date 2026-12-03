// Разреженное по блокам внимание NABLA (Kandinsky 5/6): токены идут блоками по
// 64 (8×8 в кадре), для каждой пары (голова, блок запросов) задан список блоков
// ключей. Q/K/V/O — BF16 `[S, H·64]` (строка токена — все головы подряд, как
// выход проекции), S кратно 64.
//
// nabla_select_f32: по карте `P[h, i, j]` (softmax средних q/k блоков по j, F32)
// оставляет блок j, если накопленная сумма по возрастанию (при равенстве — по
// индексу) на нём достигает `1 − thr` (как `cumsum(sort(p)) ≥ 1 − thr`), либо j
// в окне STA вокруг i: |Δt| ≤ wt, |Δh| ≤ wh, |Δw| ≤ ww по
// сетке блоков (t, hb, wb) размера `nt × nh × nw`. Пишет список и число блоков.
//
// attn_nabla_bf16: FlashAttention-2 на mma.sync m16n8k16 (BF16 → F32), блок —
// 4 варпа × 16 запросов, тайл K/V — один блок из списка.
#include <cuda_bf16.h>

#define AN_D 64
#define AN_B 64
#define AN_NEG_INF (__int_as_float(0xFF800000))

// Сортировка строки по возрастанию (битонная, ключ — (p, индекс)), префиксная
// сумма отсортированных значений, флаг «оставить» — обратно по индексу.
// `np2` — степень двойки ≥ nb; общая память: np2 × (float + int) + nb байт флагов.
extern "C" __global__ void __launch_bounds__(512) nabla_select_f32(const float* __restrict__ P, int* __restrict__ list,
                                                                  int* __restrict__ count, int nb, int np2, int nt, int nh,
                                                                  int nw, int wt, int wh, int ww, float thr) {
  extern __shared__ unsigned char an_sm[];
  float* key = reinterpret_cast<float*>(an_sm);
  int* idx = reinterpret_cast<int*>(key + np2);
  unsigned char* keep = reinterpret_cast<unsigned char*>(idx + np2);
  __shared__ float s_carry;
  const int h = blockIdx.y, i = blockIdx.x;
  const float* row = P + ((long)h * nb + i) * nb;
  for (int j = threadIdx.x; j < np2; j += blockDim.x) {
    key[j] = j < nb ? row[j] : __int_as_float(0x7f800000);
    idx[j] = j;
  }
  if (threadIdx.x == 0) s_carry = 0.f;
  __syncthreads();
  for (int k = 2; k <= np2; k <<= 1) {
    for (int jj = k >> 1; jj > 0; jj >>= 1) {
      for (int x = threadIdx.x; x < np2; x += blockDim.x) {
        const int y = x ^ jj;
        if (y > x) {
          const bool up = (x & k) == 0;
          const float kx = key[x], ky = key[y];
          const int ix = idx[x], iy = idx[y];
          const bool gt = kx > ky || (kx == ky && ix > iy);
          if (gt == up) { key[x] = ky; key[y] = kx; idx[x] = iy; idx[y] = ix; }
        }
      }
      __syncthreads();
    }
  }
  // Префиксная сумма по отсортированным: куски по blockDim, перенос между кусками.
  const float lim = 1.f - thr;
  __shared__ float scan[512];
  for (int base = 0; base < nb; base += blockDim.x) {
    const int j = base + threadIdx.x;
    float v = j < nb ? key[j] : 0.f;
    scan[threadIdx.x] = v;
    __syncthreads();
    for (int off = 1; off < blockDim.x; off <<= 1) {
      const float add = threadIdx.x >= off ? scan[threadIdx.x - off] : 0.f;
      __syncthreads();
      scan[threadIdx.x] += add;
      __syncthreads();
    }
    if (j < nb) keep[idx[j]] = (s_carry + scan[threadIdx.x]) >= lim;
    __syncthreads();
    if (threadIdx.x == blockDim.x - 1) s_carry += scan[threadIdx.x];
    __syncthreads();
  }
  const int hw = nh * nw;
  const int it = i / hw, ih = (i % hw) / nw, iw = i % nw;
  int* out = list + ((long)h * nb + i) * nb;
  for (int j = threadIdx.x; j < nb; j += blockDim.x) {
    const int jt = j / hw, jh = (j % hw) / nw, jw = j % nw;
    const bool sta = abs(jt - it) <= wt && abs(jh - ih) <= wh && abs(jw - iw) <= ww;
    keep[j] = keep[j] || sta;
  }
  __syncthreads();
  // Список — по возрастанию номера блока (детерминированный порядок суммирования).
  if (threadIdx.x < 32) {
    const int lane = threadIdx.x;
    int cnt = 0;
    for (int base = 0; base < nb; base += 32) {
      const int j = base + lane;
      const bool f = j < nb && keep[j];
      const unsigned m = __ballot_sync(0xffffffffu, f);
      if (f) out[cnt + __popc(m & ((1u << lane) - 1u))] = j;
      cnt += __popc(m);
    }
    if (lane == 0) count[h * nb + i] = cnt;
  }
}

__device__ __forceinline__ unsigned an_pack(float lo, float hi) {
  __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<unsigned*>(&v);
}

__device__ __forceinline__ void an_mma(float* c, const unsigned* a, unsigned b0, unsigned b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

extern "C" __global__ void __launch_bounds__(128) attn_nabla_bf16(
    const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ K, const __nv_bfloat16* __restrict__ V,
    __nv_bfloat16* __restrict__ O, const int* __restrict__ list, const int* __restrict__ count, int nb, int H, float scale) {
  __shared__ __align__(16) __nv_bfloat16 ks[AN_B][AN_D + 8];
  __shared__ __align__(16) __nv_bfloat16 vs[AN_B][AN_D + 8];
  const int qblk = blockIdx.x, h = blockIdx.y;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int g = lane >> 2, t = lane & 3;
  const long ld = (long)H * AN_D;
  const long hoff = (long)h * AN_D;
  const int qa = qblk * AN_B + warp * 16 + g, qb = qa + 8;

  unsigned qf[4][4];
#pragma unroll
  for (int kc = 0; kc < 4; kc++) {
    const int c = kc * 16 + 2 * t;
    qf[kc][0] = *reinterpret_cast<const unsigned*>(Q + qa * ld + hoff + c);
    qf[kc][1] = *reinterpret_cast<const unsigned*>(Q + qb * ld + hoff + c);
    qf[kc][2] = *reinterpret_cast<const unsigned*>(Q + qa * ld + hoff + c + 8);
    qf[kc][3] = *reinterpret_cast<const unsigned*>(Q + qb * ld + hoff + c + 8);
  }
  float o[8][4];
#pragma unroll
  for (int i = 0; i < 8; i++) { o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f; }
  float m_a = AN_NEG_INF, m_b = AN_NEG_INF, l_a = 0.f, l_b = 0.f;
  const int* lst = list + ((long)h * nb + qblk) * nb;
  const int n = count[h * nb + qblk];

  for (int li = 0; li < n; li++) {
    const long k0 = (long)lst[li] * AN_B;
    __syncthreads();
    for (int i = threadIdx.x; i < AN_B * (AN_D / 8); i += blockDim.x) {
      const int r = i / (AN_D / 8), c = (i % (AN_D / 8)) * 8;
      *reinterpret_cast<uint4*>(&ks[r][c]) = *reinterpret_cast<const uint4*>(K + (k0 + r) * ld + hoff + c);
      *reinterpret_cast<uint4*>(&vs[r][c]) = *reinterpret_cast<const uint4*>(V + (k0 + r) * ld + hoff + c);
    }
    __syncthreads();
    float s[8][4];
#pragma unroll
    for (int j = 0; j < 8; j++) {
      s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.f;
#pragma unroll
      for (int kc = 0; kc < 4; kc++) {
        const unsigned b0 = *reinterpret_cast<const unsigned*>(&ks[j * 8 + g][kc * 16 + 2 * t]);
        const unsigned b1 = *reinterpret_cast<const unsigned*>(&ks[j * 8 + g][kc * 16 + 2 * t + 8]);
        an_mma(s[j], qf[kc], b0, b1);
      }
    }
    float mx_a = m_a, mx_b = m_b;
#pragma unroll
    for (int j = 0; j < 8; j++) {
#pragma unroll
      for (int e = 0; e < 2; e++) {
        s[j][e] *= scale;
        s[j][2 + e] *= scale;
        mx_a = fmaxf(mx_a, s[j][e]);
        mx_b = fmaxf(mx_b, s[j][2 + e]);
      }
    }
#pragma unroll
    for (int off = 1; off < 4; off <<= 1) {
      mx_a = fmaxf(mx_a, __shfl_xor_sync(0xffffffffu, mx_a, off));
      mx_b = fmaxf(mx_b, __shfl_xor_sync(0xffffffffu, mx_b, off));
    }
    const float ca = (m_a == AN_NEG_INF) ? 0.f : __expf(m_a - mx_a);
    const float cb = (m_b == AN_NEG_INF) ? 0.f : __expf(m_b - mx_b);
    m_a = mx_a;
    m_b = mx_b;
    float sum_a = 0.f, sum_b = 0.f;
#pragma unroll
    for (int j = 0; j < 8; j++) {
#pragma unroll
      for (int e = 0; e < 2; e++) {
        const float pa = __expf(s[j][e] - m_a);
        const float pb = __expf(s[j][2 + e] - m_b);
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
#pragma unroll
    for (int kk = 0; kk < 4; kk++) {
      unsigned pf[4];
      pf[0] = an_pack(s[2 * kk][0], s[2 * kk][1]);
      pf[1] = an_pack(s[2 * kk][2], s[2 * kk][3]);
      pf[2] = an_pack(s[2 * kk + 1][0], s[2 * kk + 1][1]);
      pf[3] = an_pack(s[2 * kk + 1][2], s[2 * kk + 1][3]);
      const int kr = kk * 16 + 2 * t;
#pragma unroll
      for (int d = 0; d < 8; d++) {
        const int col = d * 8 + g;
        __nv_bfloat162 b0v, b1v;
        b0v.x = vs[kr][col];
        b0v.y = vs[kr + 1][col];
        b1v.x = vs[kr + 8][col];
        b1v.y = vs[kr + 9][col];
        an_mma(o[d], pf, *reinterpret_cast<unsigned*>(&b0v), *reinterpret_cast<unsigned*>(&b1v));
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
  for (int d = 0; d < 8; d++) {
    const int c = d * 8 + 2 * t;
    *reinterpret_cast<__nv_bfloat162*>(O + qa * ld + hoff + c) = __floats2bfloat162_rn(o[d][0] * ia, o[d][1] * ia);
    *reinterpret_cast<__nv_bfloat162*>(O + qb * ld + hoff + c) = __floats2bfloat162_rn(o[d][2] * ib, o[d][3] * ib);
  }
}
