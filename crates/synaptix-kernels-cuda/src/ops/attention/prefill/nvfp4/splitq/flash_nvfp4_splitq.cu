#include <cuda_fp16.h>
#include <cuda_bf16.h>

#define FM4_NEG_INF (__int_as_float(0xFF800000))
#define FM4_LOG2E 1.4426950408889634f

#define FM4_BM 64
#define FM4_BN 32
#define FM4_WARPS 4

__device__ __forceinline__ bool fm4_is_finite(float x) {
  return (__float_as_int(x) & 0x7F800000) != 0x7F800000;
}

__device__ __forceinline__ unsigned int fm4_pack2(float a, float b, __half) {
  unsigned int u;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(u) : "f"(b), "f"(a));
  return u;
}
__device__ __forceinline__ unsigned int fm4_pack2(float a, float b, __nv_bfloat16) {
  unsigned int u;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(u) : "f"(b), "f"(a));
  return u;
}
__device__ __forceinline__ float fm4_exp2(float x) {
  float y;
  asm("ex2.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ float fm4_e4m3(unsigned char b) {
  unsigned short hb = (unsigned short)(((b & 0x80u) << 8) | ((b & 0x7Fu) << 7));
  return __half2float(__ushort_as_half(hb)) * 256.0f;
}

template <typename T>
__device__ __forceinline__ void fm4_dequant4(unsigned int u16, float sc, unsigned int& out0, unsigned int& out1);

template <>
__device__ __forceinline__ void fm4_dequant4<__nv_bfloat16>(
    unsigned int u16, float sc, unsigned int& out0, unsigned int& out1) {
  unsigned int sel = u16 & 0x7777u;
  unsigned int hi4 = __byte_perm(0x3F3F3F00u, 0x40404040u, sel);
  unsigned int lo4 = __byte_perm(0xC0800000u, 0xC0804000u, sel);
  unsigned int p0 = __byte_perm(lo4, hi4, 0x5140u) | ((u16 & 0x8u) << 12) | ((u16 & 0x80u) << 24);
  unsigned int p1 = __byte_perm(lo4, hi4, 0x7362u) | ((u16 & 0x800u) << 4) | ((u16 & 0x8000u) << 16);
  unsigned int sc_u = (__float_as_uint(sc) >> 16) & 0xFFFFu;
  sc_u |= sc_u << 16;
  __nv_bfloat162 sc2 = *reinterpret_cast<const __nv_bfloat162*>(&sc_u);
  __nv_bfloat162 r0 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&p0), sc2);
  __nv_bfloat162 r1 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&p1), sc2);
  out0 = *reinterpret_cast<const unsigned int*>(&r0);
  out1 = *reinterpret_cast<const unsigned int*>(&r1);
}

template <>
__device__ __forceinline__ void fm4_dequant4<__half>(
    unsigned int u16, float sc, unsigned int& out0, unsigned int& out1) {
  unsigned int sel = u16 & 0x7777u;
  unsigned int hi4 = __byte_perm(0x3E3C3800u, 0x46444240u, sel);
  unsigned int p0 = __byte_perm(0u, hi4, 0x5040u) | ((u16 & 0x8u) << 12) | ((u16 & 0x80u) << 24);
  unsigned int p1 = __byte_perm(0u, hi4, 0x7060u) | ((u16 & 0x800u) << 4) | ((u16 & 0x8000u) << 16);
  __half2 sc2 = __float2half2_rn(sc);
  __half2 r0 = __hmul2(*reinterpret_cast<const __half2*>(&p0), sc2);
  __half2 r1 = __hmul2(*reinterpret_cast<const __half2*>(&p1), sc2);
  out0 = *reinterpret_cast<const unsigned int*>(&r0);
  out1 = *reinterpret_cast<const unsigned int*>(&r1);
}

template <typename T>
__device__ __forceinline__ void fm4_mma16x8x16(
    float& d0, float& d1, float& d2, float& d3,
    unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
    unsigned int b0, unsigned int b1,
    float c0, float c1, float c2, float c3);

template <>
__device__ __forceinline__ void fm4_mma16x8x16<__half>(
    float& d0, float& d1, float& d2, float& d3,
    unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
    unsigned int b0, unsigned int b1,
    float c0, float c1, float c2, float c3) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
      : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
        "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

template <>
__device__ __forceinline__ void fm4_mma16x8x16<__nv_bfloat16>(
    float& d0, float& d1, float& d2, float& d3,
    unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
    unsigned int b0, unsigned int b1,
    float c0, float c1, float c2, float c3) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
      : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
        "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

__device__ __forceinline__ unsigned int fm4_smem_ptr(const void* ptr) {
  unsigned int smem_ptr;
  asm("{ .reg .u64 smem_ptr; cvta.to.shared.u64 smem_ptr, %1;"
      " cvt.u32.u64 %0, smem_ptr; }"
      : "=r"(smem_ptr) : "l"(ptr));
  return smem_ptr;
}

__device__ __forceinline__ void fm4_ldmatrix_x4(
    unsigned int& r0, unsigned int& r1, unsigned int& r2, unsigned int& r3,
    unsigned int addr) {
  asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void fm4_ldmatrix_x4_trans(
    unsigned int& r0, unsigned int& r1, unsigned int& r2, unsigned int& r3,
    unsigned int addr) {
  asm volatile("ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void fm4_cp16(void* dst, const void* src, int src_bytes) {
  unsigned int d = fm4_smem_ptr(dst);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(d), "l"(src), "r"(src_bytes));
}

__device__ __forceinline__ void fm4_cp4(void* dst, const void* src, int src_bytes) {
  unsigned int d = fm4_smem_ptr(dst);
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(d), "l"(src), "r"(src_bytes));
}

__device__ __forceinline__ void fm4_cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void fm4_cp_wait_all() { asm volatile("cp.async.wait_all;\n" ::); }

template <int HD>
__device__ __forceinline__ int fm4_sw(int r, int c) {
  return r * (HD * 2) + ((c ^ (r & 7)) << 4);
}

template <typename T, int HD>
__device__ __forceinline__ void flash_nvfp4_splitq_impl(
    const T* __restrict__ q,
    const unsigned char* __restrict__ k, const unsigned char* __restrict__ v,
    const unsigned char* __restrict__ k_scale, const unsigned char* __restrict__ v_scale,
    T* __restrict__ out, float scale,
    int B, int NH, int NKV, int Tq, int Tkv, int causal, int t_stride)
{
  constexpr int BM = FM4_BM, BN = FM4_BN, WARPS = FM4_WARPS;
  constexpr int THREADS = WARPS * 32;
  constexpr int K_STEPS = HD / 16;
  constexpr int SN_TILES = BN / 8;
  constexpr int ON_TILES = HD / 8;
  constexpr int PV_KSTEPS = BN / 16;
  constexpr int HD_HALF = HD / 2;
  constexpr int NB = HD / 16;
  constexpr int PACK_CH_PER_ROW = HD_HALF / 16;
  constexpr int RAW_CH = BN * PACK_CH_PER_ROW;
  constexpr int RAW_PASSES = RAW_CH / THREADS;
  constexpr int SC_CH = BN * NB / 4;
  constexpr int FILL_PASSES = (BN * NB) / THREADS;

  int n_rep = NH / NKV;
  unsigned int g = blockIdx.x;
  unsigned int q_tile = blockIdx.y;
  unsigned int b_kv = blockIdx.z;
  unsigned int b = b_kv / NKV;
  unsigned int kv_h = b_kv % NKV;
  unsigned int h = kv_h * (unsigned int)n_rep + g;
  unsigned int tid = threadIdx.x;
  int warp_id = (int)(tid >> 5);
  int lane = (int)(tid & 31);

  if ((int)b >= B || (int)g >= n_rep) return;
  unsigned int q_base = q_tile * BM;
  if ((int)q_base >= Tq) return;
  int q_count = (int)((Tq - (int)q_base) < BM ? (Tq - (int)q_base) : BM);

  int q_pos_base = (Tkv >= Tq) ? (Tkv - Tq) : 0;

  long kv_stride = (t_stride > 0) ? (long)t_stride : (long)Tkv;
  size_t kv_row_base = ((size_t)b * NKV + kv_h) * (size_t)kv_stride;
  size_t q_base_offset = ((size_t)b * NH + h) * (size_t)Tq * HD;

  extern __shared__ __align__(16) unsigned char smem[];
  unsigned char* kf = smem;
  unsigned char* vf = kf + BN * HD * 2;
  unsigned char* k4 = vf + BN * HD * 2;
  unsigned char* v4 = k4 + BN * HD_HALF;
  unsigned char* ks4 = v4 + BN * HD_HALF;
  unsigned char* vs4 = ks4 + BN * NB;

  unsigned int q_frag[K_STEPS][4];
  {
    int row_lo = warp_id * 16 + lane / 4;
    int row_hi = row_lo + 8;
    int col_lo = (lane % 4) * 2;
    int col_hi = col_lo + 8;
    size_t off_lo = q_base_offset + (size_t)(q_base + row_lo) * HD;
    size_t off_hi = q_base_offset + (size_t)(q_base + row_hi) * HD;
    bool lo_ok = row_lo < q_count;
    bool hi_ok = row_hi < q_count;
    #pragma unroll
    for (int ks = 0; ks < K_STEPS; ++ks) {
      int base_k = ks * 16;
      q_frag[ks][0] = lo_ok ? *(const unsigned int*)(q + off_lo + base_k + col_lo) : 0u;
      q_frag[ks][1] = hi_ok ? *(const unsigned int*)(q + off_hi + base_k + col_lo) : 0u;
      q_frag[ks][2] = lo_ok ? *(const unsigned int*)(q + off_lo + base_k + col_hi) : 0u;
      q_frag[ks][3] = hi_ok ? *(const unsigned int*)(q + off_hi + base_k + col_hi) : 0u;
    }
  }

  float o_acc[ON_TILES][4];
  #pragma unroll
  for (int n = 0; n < ON_TILES; ++n) {
    o_acc[n][0] = 0.0f; o_acc[n][1] = 0.0f; o_acc[n][2] = 0.0f; o_acc[n][3] = 0.0f;
  }
  float m_lo = FM4_NEG_INF, m_hi = FM4_NEG_INF;
  float l_lo = 0.0f, l_hi = 0.0f;

  int wrow_lo = warp_id * 16 + lane / 4;
  int wrow_hi = wrow_lo + 8;
  int q_pos_lo = q_pos_base + (int)q_base + wrow_lo;
  int q_pos_hi = q_pos_base + (int)q_base + wrow_hi;

  const float sc2 = scale * FM4_LOG2E;

  auto issue_raw = [&](int kv_block_idx) {
    int t0 = kv_block_idx * BN;
    #pragma unroll
    for (int pass = 0; pass < RAW_PASSES; ++pass) {
      int ch = pass * THREADS + (int)tid;
      int r = ch / PACK_CH_PER_ROW;
      int c = (ch % PACK_CH_PER_ROW) * 16;
      int t = t0 + r;
      bool ok = t < Tkv;
      size_t go = (kv_row_base + (size_t)(ok ? t : 0)) * HD_HALF + c;
      fm4_cp16(k4 + r * HD_HALF + c, k + go, ok ? 16 : 0);
      fm4_cp16(v4 + r * HD_HALF + c, v + go, ok ? 16 : 0);
    }
    for (int ch = (int)tid; ch < 2 * SC_CH; ch += THREADS) {
      bool is_v = ch >= SC_CH;
      int cc = is_v ? ch - SC_CH : ch;
      int byte = cc * 4;
      int r = byte / NB;
      int t = t0 + r;
      bool ok = t < Tkv;
      size_t go = (kv_row_base + (size_t)(ok ? t : 0)) * NB + (byte % NB);
      if (is_v) fm4_cp4(vs4 + byte, v_scale + go, ok ? 4 : 0);
      else fm4_cp4(ks4 + byte, k_scale + go, ok ? 4 : 0);
    }
    fm4_cp_commit();
  };

  auto dequant = [&]() {
    #pragma unroll
    for (int pass = 0; pass < FILL_PASSES; ++pass) {
      int ch = pass * THREADS + (int)tid;
      int r = ch / NB;
      int cidx = ch % NB;
      #pragma unroll
      for (int kvsel = 0; kvsel < 2; ++kvsel) {
        const unsigned char* src = kvsel ? v4 : k4;
        const unsigned char* ssc = kvsel ? vs4 : ks4;
        unsigned char* dst = kvsel ? vf : kf;
        uint2 w = *reinterpret_cast<const uint2*>(src + r * HD_HALF + cidx * 8);
        float sc = fm4_e4m3(ssc[r * NB + cidx]);
        unsigned int pk[8];
        fm4_dequant4<T>(w.x & 0xFFFFu, sc, pk[0], pk[1]);
        fm4_dequant4<T>(w.x >> 16, sc, pk[2], pk[3]);
        fm4_dequant4<T>(w.y & 0xFFFFu, sc, pk[4], pk[5]);
        fm4_dequant4<T>(w.y >> 16, sc, pk[6], pk[7]);
        *reinterpret_cast<uint4*>(dst + fm4_sw<HD>(r, cidx * 2)) = make_uint4(pk[0], pk[1], pk[2], pk[3]);
        *reinterpret_cast<uint4*>(dst + fm4_sw<HD>(r, cidx * 2 + 1)) = make_uint4(pk[4], pk[5], pk[6], pk[7]);
      }
    }
  };

  int n_kv_blocks = (Tkv + BN - 1) / BN;
  if (causal) {
    int kv_hi = q_pos_base + (int)q_base + BM;
    int blocks_needed = (kv_hi + BN - 1) / BN;
    if (blocks_needed < n_kv_blocks) n_kv_blocks = blocks_needed;
  }

  issue_raw(0);
  fm4_cp_wait_all();
  __syncthreads();
  dequant();
  __syncthreads();
  if (n_kv_blocks > 1) issue_raw(1);

  const unsigned int kf_s = fm4_smem_ptr(kf);
  const unsigned int vf_s = fm4_smem_ptr(vf);

  for (int kv_block = 0; kv_block < n_kv_blocks; ++kv_block) {
    int kv_base_local = kv_block * BN;
    int rem = Tkv - kv_base_local;
    int kv_count_local = rem < BN ? rem : BN;

    float s_frag[SN_TILES][4];
    #pragma unroll
    for (int n = 0; n < SN_TILES; ++n) {
      s_frag[n][0] = 0.0f; s_frag[n][1] = 0.0f; s_frag[n][2] = 0.0f; s_frag[n][3] = 0.0f;
    }
    {
      constexpr int QK_ITERS = SN_TILES * (K_STEPS / 2);
      auto kb_addr = [&](int i) {
        int n = i % SN_TILES;
        int kp = i / SN_TILES;
        int r = n * 8 + (lane & 7);
        int c = kp * 4 + ((lane >> 3) & 3);
        return kf_s + (unsigned)fm4_sw<HD>(r, c);
      };
      unsigned int kb[2][4];
      fm4_ldmatrix_x4(kb[0][0], kb[0][1], kb[0][2], kb[0][3], kb_addr(0));
      #pragma unroll
      for (int i = 0; i < QK_ITERS; ++i) {
        int cur = i & 1;
        if (i + 1 < QK_ITERS) {
          fm4_ldmatrix_x4(kb[cur ^ 1][0], kb[cur ^ 1][1], kb[cur ^ 1][2], kb[cur ^ 1][3], kb_addr(i + 1));
        }
        int n = i % SN_TILES;
        int kp = i / SN_TILES;
        fm4_mma16x8x16<T>(s_frag[n][0], s_frag[n][1], s_frag[n][2], s_frag[n][3],
            q_frag[2 * kp][0], q_frag[2 * kp][1], q_frag[2 * kp][2], q_frag[2 * kp][3],
            kb[cur][0], kb[cur][1], s_frag[n][0], s_frag[n][1], s_frag[n][2], s_frag[n][3]);
        fm4_mma16x8x16<T>(s_frag[n][0], s_frag[n][1], s_frag[n][2], s_frag[n][3],
            q_frag[2 * kp + 1][0], q_frag[2 * kp + 1][1], q_frag[2 * kp + 1][2], q_frag[2 * kp + 1][3],
            kb[cur][2], kb[cur][3], s_frag[n][0], s_frag[n][1], s_frag[n][2], s_frag[n][3]);
      }
    }

    bool full_tile = (kv_count_local == BN) && (q_count == BM)
        && (!causal || kv_base_local + BN - 1 <= q_pos_base + (int)q_base + warp_id * 16);
    float exp_mul = full_tile ? sc2 : 1.0f;
    if (!full_tile) {
      int col_base = (lane % 4) * 2;
      #pragma unroll
      for (int n = 0; n < SN_TILES; ++n) {
        int c0 = n * 8 + col_base;
        int c1 = c0 + 1;
        auto msk = [&](float s, int q_row_idx, int q_pos, int kv_c) {
          if (q_row_idx >= q_count) return FM4_NEG_INF;
          if (kv_c >= kv_count_local) return FM4_NEG_INF;
          if (causal && kv_c + kv_base_local > q_pos) return FM4_NEG_INF;
          return s * sc2;
        };
        s_frag[n][0] = msk(s_frag[n][0], wrow_lo, q_pos_lo, c0);
        s_frag[n][1] = msk(s_frag[n][1], wrow_lo, q_pos_lo, c1);
        s_frag[n][2] = msk(s_frag[n][2], wrow_hi, q_pos_hi, c0);
        s_frag[n][3] = msk(s_frag[n][3], wrow_hi, q_pos_hi, c1);
      }
    }

    float bm_lo = FM4_NEG_INF, bm_hi = FM4_NEG_INF;
    #pragma unroll
    for (int n = 0; n < SN_TILES; ++n) {
      bm_lo = fmaxf(bm_lo, fmaxf(s_frag[n][0], s_frag[n][1]));
      bm_hi = fmaxf(bm_hi, fmaxf(s_frag[n][2], s_frag[n][3]));
    }
    bm_lo = fmaxf(bm_lo, __shfl_xor_sync(0xffffffffu, bm_lo, 1));
    bm_lo = fmaxf(bm_lo, __shfl_xor_sync(0xffffffffu, bm_lo, 2));
    bm_hi = fmaxf(bm_hi, __shfl_xor_sync(0xffffffffu, bm_hi, 1));
    bm_hi = fmaxf(bm_hi, __shfl_xor_sync(0xffffffffu, bm_hi, 2));
    bm_lo *= exp_mul;
    bm_hi *= exp_mul;

    float mn_lo = fmaxf(m_lo, bm_lo);
    float mn_hi = fmaxf(m_hi, bm_hi);
    float alpha_lo = !fm4_is_finite(m_lo) ? 0.0f : (!fm4_is_finite(mn_lo) ? 1.0f : fm4_exp2(m_lo - mn_lo));
    float alpha_hi = !fm4_is_finite(m_hi) ? 0.0f : (!fm4_is_finite(mn_hi) ? 1.0f : fm4_exp2(m_hi - mn_hi));

    float rs_lo = 0.0f, rs_hi = 0.0f;
    if (full_tile) {
      #pragma unroll
      for (int n = 0; n < SN_TILES; ++n) {
        float p0 = fm4_exp2(fmaf(s_frag[n][0], exp_mul, -mn_lo));
        float p1 = fm4_exp2(fmaf(s_frag[n][1], exp_mul, -mn_lo));
        float p2 = fm4_exp2(fmaf(s_frag[n][2], exp_mul, -mn_hi));
        float p3 = fm4_exp2(fmaf(s_frag[n][3], exp_mul, -mn_hi));
        s_frag[n][0] = p0; s_frag[n][1] = p1; s_frag[n][2] = p2; s_frag[n][3] = p3;
        rs_lo += p0 + p1;
        rs_hi += p2 + p3;
      }
    } else {
      #pragma unroll
      for (int n = 0; n < SN_TILES; ++n) {
        float p0 = (!fm4_is_finite(mn_lo) || s_frag[n][0] == FM4_NEG_INF) ? 0.0f : fm4_exp2(fmaf(s_frag[n][0], exp_mul, -mn_lo));
        float p1 = (!fm4_is_finite(mn_lo) || s_frag[n][1] == FM4_NEG_INF) ? 0.0f : fm4_exp2(fmaf(s_frag[n][1], exp_mul, -mn_lo));
        float p2 = (!fm4_is_finite(mn_hi) || s_frag[n][2] == FM4_NEG_INF) ? 0.0f : fm4_exp2(fmaf(s_frag[n][2], exp_mul, -mn_hi));
        float p3 = (!fm4_is_finite(mn_hi) || s_frag[n][3] == FM4_NEG_INF) ? 0.0f : fm4_exp2(fmaf(s_frag[n][3], exp_mul, -mn_hi));
        s_frag[n][0] = p0; s_frag[n][1] = p1; s_frag[n][2] = p2; s_frag[n][3] = p3;
        rs_lo += p0 + p1;
        rs_hi += p2 + p3;
      }
    }
    rs_lo += __shfl_xor_sync(0xffffffffu, rs_lo, 1);
    rs_lo += __shfl_xor_sync(0xffffffffu, rs_lo, 2);
    rs_hi += __shfl_xor_sync(0xffffffffu, rs_hi, 1);
    rs_hi += __shfl_xor_sync(0xffffffffu, rs_hi, 2);

    m_lo = mn_lo; m_hi = mn_hi;
    l_lo = l_lo * alpha_lo + rs_lo;
    l_hi = l_hi * alpha_hi + rs_hi;

    if (!__all_sync(0xffffffffu, alpha_lo == 1.0f && alpha_hi == 1.0f)) {
      #pragma unroll
      for (int n = 0; n < ON_TILES; ++n) {
        o_acc[n][0] *= alpha_lo; o_acc[n][1] *= alpha_lo;
        o_acc[n][2] *= alpha_hi; o_acc[n][3] *= alpha_hi;
      }
    }

    {
      constexpr int PV_NP = ON_TILES / 2;
      unsigned int pa[PV_KSTEPS][4];
      #pragma unroll
      for (int kk = 0; kk < PV_KSTEPS; ++kk) {
        pa[kk][0] = fm4_pack2(s_frag[2 * kk][0], s_frag[2 * kk][1], T{});
        pa[kk][1] = fm4_pack2(s_frag[2 * kk][2], s_frag[2 * kk][3], T{});
        pa[kk][2] = fm4_pack2(s_frag[2 * kk + 1][0], s_frag[2 * kk + 1][1], T{});
        pa[kk][3] = fm4_pack2(s_frag[2 * kk + 1][2], s_frag[2 * kk + 1][3], T{});
      }
      #pragma unroll
      for (int kk = 0; kk < PV_KSTEPS; ++kk) {
        #pragma unroll
        for (int np = 0; np < PV_NP; ++np) {
          unsigned int vb[4];
          int r = kk * 16 + (lane & 15);
          int c = np * 2 + ((lane >> 4) & 1);
          fm4_ldmatrix_x4_trans(vb[0], vb[1], vb[2], vb[3], vf_s + (unsigned)fm4_sw<HD>(r, c));
          fm4_mma16x8x16<T>(
              o_acc[2 * np][0], o_acc[2 * np][1], o_acc[2 * np][2], o_acc[2 * np][3],
              pa[kk][0], pa[kk][1], pa[kk][2], pa[kk][3], vb[0], vb[1],
              o_acc[2 * np][0], o_acc[2 * np][1], o_acc[2 * np][2], o_acc[2 * np][3]);
          fm4_mma16x8x16<T>(
              o_acc[2 * np + 1][0], o_acc[2 * np + 1][1], o_acc[2 * np + 1][2], o_acc[2 * np + 1][3],
              pa[kk][0], pa[kk][1], pa[kk][2], pa[kk][3], vb[2], vb[3],
              o_acc[2 * np + 1][0], o_acc[2 * np + 1][1], o_acc[2 * np + 1][2], o_acc[2 * np + 1][3]);
        }
      }
    }

    if (kv_block + 1 < n_kv_blocks) {
      fm4_cp_wait_all();
      __syncthreads();
      dequant();
      __syncthreads();
      if (kv_block + 2 < n_kv_blocks) issue_raw(kv_block + 2);
    }
  }

  {
    int col_lo = (lane % 4) * 2;
    float inv_lo = (l_lo > 0.0f) ? 1.0f / l_lo : 0.0f;
    float inv_hi = (l_hi > 0.0f) ? 1.0f / l_hi : 0.0f;
    bool lo_valid = wrow_lo < q_count;
    bool hi_valid = wrow_hi < q_count;
    #pragma unroll
    for (int n = 0; n < ON_TILES; ++n) {
      int d_lo = n * 8 + col_lo;
      if (lo_valid) {
        size_t off = q_base_offset + (size_t)(q_base + wrow_lo) * HD + d_lo;
        *reinterpret_cast<unsigned int*>(&out[off]) = fm4_pack2(o_acc[n][0] * inv_lo, o_acc[n][1] * inv_lo, T{});
      }
      if (hi_valid) {
        size_t off = q_base_offset + (size_t)(q_base + wrow_hi) * HD + d_lo;
        *reinterpret_cast<unsigned int*>(&out[off]) = fm4_pack2(o_acc[n][2] * inv_hi, o_acc[n][3] * inv_hi, T{});
      }
    }
  }
}

extern "C" {
__global__ void __launch_bounds__(128, 2) flash_nvfp4_splitq_f16_hd128(
    const __half* q, const unsigned char* k, const unsigned char* v,
    const unsigned char* k_scale, const unsigned char* v_scale, __half* out, float scale,
    int B, int NH, int NKV, int Tq, int Tkv, int causal, int t_stride) {
  flash_nvfp4_splitq_impl<__half, 128>(q, k, v, k_scale, v_scale, out, scale,
      B, NH, NKV, Tq, Tkv, causal, t_stride);
}
__global__ void __launch_bounds__(128, 2) flash_nvfp4_splitq_bf16_hd128(
    const __nv_bfloat16* q, const unsigned char* k, const unsigned char* v,
    const unsigned char* k_scale, const unsigned char* v_scale, __nv_bfloat16* out, float scale,
    int B, int NH, int NKV, int Tq, int Tkv, int causal, int t_stride) {
  flash_nvfp4_splitq_impl<__nv_bfloat16, 128>(q, k, v, k_scale, v_scale, out, scale,
      B, NH, NKV, Tq, Tkv, causal, t_stride);
}
}
