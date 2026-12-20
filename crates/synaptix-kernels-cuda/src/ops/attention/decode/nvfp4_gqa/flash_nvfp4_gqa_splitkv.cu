#include <cuda_fp16.h>
#include <cuda_bf16.h>

#define FG4_NEG_INF (__int_as_float(0xFF800000))
#define FG4_LOG2E 1.4426950408889634f
#define FG4_BN 64
#define FG4_HD 128
#define FG4_SPLIT_MAX 128

__device__ __forceinline__ bool fg4_is_finite(float x) {
  return (__float_as_int(x) & 0x7F800000) != 0x7F800000;
}

__device__ __forceinline__ unsigned int fg4_pack2(float a, float b, __half) {
  unsigned int u;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(u) : "f"(b), "f"(a));
  return u;
}

__device__ __forceinline__ unsigned int fg4_pack2(float a, float b, __nv_bfloat16) {
  unsigned int u;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(u) : "f"(b), "f"(a));
  return u;
}

__device__ __forceinline__ void fg4_st(__half* p, float v) { *p = __float2half(v); }
__device__ __forceinline__ void fg4_st(__nv_bfloat16* p, float v) { *p = __float2bfloat16(v); }

__device__ __forceinline__ float fg4_exp2(float x) {
  float y;
  asm("ex2.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ float fg4_e4m3(unsigned char b) {
  unsigned short hb = (unsigned short)(((b & 0x80u) << 8) | ((b & 0x7Fu) << 7));
  return __half2float(__ushort_as_half(hb)) * 256.0f;
}

template <typename T>
__device__ __forceinline__ void fg4_dequant4(unsigned int u16, float sc, unsigned int& out0, unsigned int& out1);

template <>
__device__ __forceinline__ void fg4_dequant4<__nv_bfloat16>(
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
__device__ __forceinline__ void fg4_dequant4<__half>(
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
__device__ __forceinline__ void fg4_mma16x8x16(
    float& d0, float& d1, float& d2, float& d3,
    unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
    unsigned int b0, unsigned int b1,
    float c0, float c1, float c2, float c3);

template <>
__device__ __forceinline__ void fg4_mma16x8x16<__half>(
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
__device__ __forceinline__ void fg4_mma16x8x16<__nv_bfloat16>(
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

__device__ __forceinline__ unsigned int fg4_smem_ptr(const void* ptr) {
  unsigned int smem_ptr;
  asm("{ .reg .u64 smem_ptr; cvta.to.shared.u64 smem_ptr, %1;"
      " cvt.u32.u64 %0, smem_ptr; }"
      : "=r"(smem_ptr) : "l"(ptr));
  return smem_ptr;
}

__device__ __forceinline__ void fg4_ldmatrix_x4(
    unsigned int& r0, unsigned int& r1, unsigned int& r2, unsigned int& r3,
    unsigned int addr) {
  asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void fg4_ldmatrix_x4_trans(
    unsigned int& r0, unsigned int& r1, unsigned int& r2, unsigned int& r3,
    unsigned int addr) {
  asm volatile("ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void fg4_cp16(void* dst, const void* src, int src_bytes) {
  unsigned int d = fg4_smem_ptr(dst);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(d), "l"(src), "r"(src_bytes));
}

__device__ __forceinline__ void fg4_cp4(void* dst, const void* src, int src_bytes) {
  unsigned int d = fg4_smem_ptr(dst);
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(d), "l"(src), "r"(src_bytes));
}

__device__ __forceinline__ void fg4_cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void fg4_cp_wait_all() { asm volatile("cp.async.wait_all;\n" ::); }

template <int HD>
__device__ __forceinline__ int fg4_sw(int r, int c) {
  return r * (HD * 2) + ((c ^ (r & 7)) << 4);
}

template <typename T, int BM, int WARPS>
__device__ __forceinline__ void flash_nvfp4_gqa_split_impl(
    const T* __restrict__ q,
    const unsigned char* __restrict__ k, const unsigned char* __restrict__ v,
    const unsigned char* __restrict__ k_scale, const unsigned char* __restrict__ v_scale,
    T* __restrict__ out,
    float* __restrict__ part_m, float* __restrict__ part_l, float* __restrict__ part_acc,
    float scale,
    int B, int NH, int NKV, int Tq, int Tkv, int causal, int t_stride, int split_k)
{
  constexpr int HD = FG4_HD;
  constexpr int BN = FG4_BN;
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

  int split_id = (int)blockIdx.x;
  int m_tile = (int)blockIdx.y;
  int b_kv = (int)blockIdx.z;
  int b = b_kv / NKV;
  int kv_h = b_kv % NKV;
  if (b >= B || split_id >= split_k) return;

  int n_rep = NH / NKV;
  int M_total = n_rep * Tq;
  int m_base = m_tile * BM;
  if (m_base >= M_total) return;

  int tid = (int)threadIdx.x;
  int warp_id = tid >> 5;
  int lane = tid & 31;

  int warp_m0 = m_base + warp_id * 16;
  int row_lo = warp_id * 16 + (lane >> 2);
  int row_hi = row_lo + 8;
  int m_lo = m_base + row_lo;
  int m_hi = m_base + row_hi;
  bool lo_ok = m_lo < M_total;
  bool hi_ok = m_hi < M_total;

  int ti_lo = lo_ok ? (m_lo / n_rep) : 0;
  int g_lo = lo_ok ? (m_lo % n_rep) : 0;
  int h_lo = kv_h * n_rep + g_lo;
  int ti_hi = hi_ok ? (m_hi / n_rep) : 0;
  int g_hi = hi_ok ? (m_hi % n_rep) : 0;
  int h_hi = kv_h * n_rep + g_hi;

  size_t q_off_lo = (((size_t)b * NH + h_lo) * Tq + ti_lo) * HD;
  size_t q_off_hi = (((size_t)b * NH + h_hi) * Tq + ti_hi) * HD;

  int q_pos_base = (Tkv >= Tq) ? (Tkv - Tq) : 0;
  int q_pos_lo = q_pos_base + ti_lo;
  int q_pos_hi = q_pos_base + ti_hi;

  int m_max_in_blk = (m_base + BM - 1 < M_total) ? (m_base + BM - 1) : (M_total - 1);
  int ti_max = m_max_in_blk / n_rep;
  int kv_hi_limit = causal ? ((q_pos_base + ti_max + 1 < Tkv) ? (q_pos_base + ti_max + 1) : Tkv) : Tkv;

  int seg = ((Tkv + split_k - 1) / split_k + (BN - 1)) & ~(BN - 1);
  int kv_start = split_id * seg;
  int kv_end_unb = kv_start + seg;
  int kv_end = (kv_end_unb < kv_hi_limit) ? kv_end_unb : kv_hi_limit;

  int col_lo = (lane & 3) * 2;
  if (kv_start >= kv_end) {
    if (split_k > 1) {
      if ((lane & 3) == 0) {
        if (lo_ok) {
          size_t pi = (((size_t)b * NH + h_lo) * Tq + ti_lo) * split_k + split_id;
          part_m[pi] = FG4_NEG_INF;
          part_l[pi] = 0.0f;
        }
        if (hi_ok) {
          size_t pi = (((size_t)b * NH + h_hi) * Tq + ti_hi) * split_k + split_id;
          part_m[pi] = FG4_NEG_INF;
          part_l[pi] = 0.0f;
        }
      }
    } else {
      #pragma unroll
      for (int n = 0; n < ON_TILES; ++n) {
        int d_lo = n * 8 + col_lo;
        if (lo_ok) *reinterpret_cast<unsigned int*>(&out[q_off_lo + d_lo]) = 0u;
        if (hi_ok) *reinterpret_cast<unsigned int*>(&out[q_off_hi + d_lo]) = 0u;
      }
    }
    return;
  }

  long kv_stride = (t_stride > 0) ? (long)t_stride : (long)Tkv;
  size_t kv_row_base = ((size_t)b * NKV + kv_h) * (size_t)kv_stride;

  extern __shared__ __align__(16) unsigned char smem[];
  unsigned char* kf = smem;
  unsigned char* vf = kf + BN * HD * 2;
  unsigned char* k4 = vf + BN * HD * 2;
  unsigned char* v4 = k4 + BN * HD_HALF;
  unsigned char* ks4 = v4 + BN * HD_HALF;
  unsigned char* vs4 = ks4 + BN * NB;

  unsigned int q_frag[K_STEPS][4];
  {
    int col_hi = col_lo + 8;
    #pragma unroll
    for (int ks = 0; ks < K_STEPS; ++ks) {
      int base_k = ks * 16;
      q_frag[ks][0] = lo_ok ? *reinterpret_cast<const unsigned int*>(q + q_off_lo + base_k + col_lo) : 0u;
      q_frag[ks][1] = hi_ok ? *reinterpret_cast<const unsigned int*>(q + q_off_hi + base_k + col_lo) : 0u;
      q_frag[ks][2] = lo_ok ? *reinterpret_cast<const unsigned int*>(q + q_off_lo + base_k + col_hi) : 0u;
      q_frag[ks][3] = hi_ok ? *reinterpret_cast<const unsigned int*>(q + q_off_hi + base_k + col_hi) : 0u;
    }
  }

  float o_acc[ON_TILES][4];
  #pragma unroll
  for (int n = 0; n < ON_TILES; ++n) {
    o_acc[n][0] = 0.0f; o_acc[n][1] = 0.0f; o_acc[n][2] = 0.0f; o_acc[n][3] = 0.0f;
  }
  float m_lo_val = FG4_NEG_INF, m_hi_val = FG4_NEG_INF;
  float l_lo = 0.0f, l_hi = 0.0f;

  const float sc2 = scale * FG4_LOG2E;
  bool warp_active = warp_m0 < M_total;
  bool warp_all_valid = (warp_m0 + 15) < M_total;
  int warp_min_qpos = q_pos_base + (warp_m0 / n_rep);

  auto issue_raw = [&](int t0) {
    #pragma unroll
    for (int pass = 0; pass < RAW_PASSES; ++pass) {
      int ch = pass * THREADS + tid;
      int r = ch / PACK_CH_PER_ROW;
      int c = (ch % PACK_CH_PER_ROW) * 16;
      int t = t0 + r;
      bool ok = t < kv_end;
      size_t go = (kv_row_base + (size_t)(ok ? t : 0)) * HD_HALF + c;
      fg4_cp16(k4 + r * HD_HALF + c, k + go, ok ? 16 : 0);
      fg4_cp16(v4 + r * HD_HALF + c, v + go, ok ? 16 : 0);
    }
    #pragma unroll
    for (int ch = tid; ch < 2 * SC_CH; ch += THREADS) {
      bool is_v = ch >= SC_CH;
      int cc = is_v ? (ch - SC_CH) : ch;
      int byte = cc * 4;
      int r = byte / NB;
      int t = t0 + r;
      bool ok = t < kv_end;
      size_t go = (kv_row_base + (size_t)(ok ? t : 0)) * NB + (byte % NB);
      if (is_v) fg4_cp4(vs4 + byte, v_scale + go, ok ? 4 : 0);
      else fg4_cp4(ks4 + byte, k_scale + go, ok ? 4 : 0);
    }
    fg4_cp_commit();
  };

  auto dequant = [&]() {
    #pragma unroll
    for (int pass = 0; pass < FILL_PASSES; ++pass) {
      int ch = pass * THREADS + tid;
      int r = ch / NB;
      int cidx = ch % NB;
      #pragma unroll
      for (int kvsel = 0; kvsel < 2; ++kvsel) {
        const unsigned char* src = kvsel ? v4 : k4;
        const unsigned char* ssc = kvsel ? vs4 : ks4;
        unsigned char* dst = kvsel ? vf : kf;
        uint2 w = *reinterpret_cast<const uint2*>(src + r * HD_HALF + cidx * 8);
        float sc = fg4_e4m3(ssc[r * NB + cidx]);
        unsigned int pk[8];
        fg4_dequant4<T>(w.x & 0xFFFFu, sc, pk[0], pk[1]);
        fg4_dequant4<T>(w.x >> 16, sc, pk[2], pk[3]);
        fg4_dequant4<T>(w.y & 0xFFFFu, sc, pk[4], pk[5]);
        fg4_dequant4<T>(w.y >> 16, sc, pk[6], pk[7]);
        *reinterpret_cast<uint4*>(dst + fg4_sw<HD>(r, cidx * 2)) = make_uint4(pk[0], pk[1], pk[2], pk[3]);
        *reinterpret_cast<uint4*>(dst + fg4_sw<HD>(r, cidx * 2 + 1)) = make_uint4(pk[4], pk[5], pk[6], pk[7]);
      }
    }
  };

  int n_tiles = (kv_end - kv_start + BN - 1) / BN;
  issue_raw(kv_start);
  fg4_cp_wait_all();
  __syncthreads();
  dequant();
  __syncthreads();
  if (n_tiles > 1) issue_raw(kv_start + BN);

  const unsigned int kf_s = fg4_smem_ptr(kf);
  const unsigned int vf_s = fg4_smem_ptr(vf);

  for (int tile = 0; tile < n_tiles; ++tile) {
    int kv_base_local = kv_start + tile * BN;
    int rem = kv_end - kv_base_local;
    int kv_count_local = rem < BN ? rem : BN;

    if (warp_active) {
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
          return kf_s + (unsigned)fg4_sw<HD>(r, c);
        };
        unsigned int kb[2][4];
        fg4_ldmatrix_x4(kb[0][0], kb[0][1], kb[0][2], kb[0][3], kb_addr(0));
        #pragma unroll
        for (int i = 0; i < QK_ITERS; ++i) {
          int cur = i & 1;
          if (i + 1 < QK_ITERS) {
            fg4_ldmatrix_x4(kb[cur ^ 1][0], kb[cur ^ 1][1], kb[cur ^ 1][2], kb[cur ^ 1][3], kb_addr(i + 1));
          }
          int n = i % SN_TILES;
          int kp = i / SN_TILES;
          fg4_mma16x8x16<T>(s_frag[n][0], s_frag[n][1], s_frag[n][2], s_frag[n][3],
              q_frag[2 * kp][0], q_frag[2 * kp][1], q_frag[2 * kp][2], q_frag[2 * kp][3],
              kb[cur][0], kb[cur][1], s_frag[n][0], s_frag[n][1], s_frag[n][2], s_frag[n][3]);
          fg4_mma16x8x16<T>(s_frag[n][0], s_frag[n][1], s_frag[n][2], s_frag[n][3],
              q_frag[2 * kp + 1][0], q_frag[2 * kp + 1][1], q_frag[2 * kp + 1][2], q_frag[2 * kp + 1][3],
              kb[cur][2], kb[cur][3], s_frag[n][0], s_frag[n][1], s_frag[n][2], s_frag[n][3]);
        }
      }

      bool full_tile = (kv_count_local == BN) && warp_all_valid
          && (!causal || (kv_base_local + BN - 1 <= warp_min_qpos));
      float exp_mul = full_tile ? sc2 : 1.0f;
      if (!full_tile) {
        int col_base = (lane & 3) * 2;
        #pragma unroll
        for (int n = 0; n < SN_TILES; ++n) {
          int c0 = n * 8 + col_base;
          int c1 = c0 + 1;
          auto msk = [&](float s, bool ok, int q_pos, int kv_c) {
            if (!ok) return FG4_NEG_INF;
            if (kv_c >= kv_count_local) return FG4_NEG_INF;
            if (causal && kv_base_local + kv_c > q_pos) return FG4_NEG_INF;
            return s * sc2;
          };
          s_frag[n][0] = msk(s_frag[n][0], lo_ok, q_pos_lo, c0);
          s_frag[n][1] = msk(s_frag[n][1], lo_ok, q_pos_lo, c1);
          s_frag[n][2] = msk(s_frag[n][2], hi_ok, q_pos_hi, c0);
          s_frag[n][3] = msk(s_frag[n][3], hi_ok, q_pos_hi, c1);
        }
      }

      float bm_lo = FG4_NEG_INF, bm_hi = FG4_NEG_INF;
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

      float mn_lo = fmaxf(m_lo_val, bm_lo);
      float mn_hi = fmaxf(m_hi_val, bm_hi);
      float alpha_lo = !fg4_is_finite(m_lo_val) ? 0.0f : (!fg4_is_finite(mn_lo) ? 1.0f : fg4_exp2(m_lo_val - mn_lo));
      float alpha_hi = !fg4_is_finite(m_hi_val) ? 0.0f : (!fg4_is_finite(mn_hi) ? 1.0f : fg4_exp2(m_hi_val - mn_hi));

      float rs_lo = 0.0f, rs_hi = 0.0f;
      if (full_tile) {
        #pragma unroll
        for (int n = 0; n < SN_TILES; ++n) {
          float p0 = fg4_exp2(fmaf(s_frag[n][0], exp_mul, -mn_lo));
          float p1 = fg4_exp2(fmaf(s_frag[n][1], exp_mul, -mn_lo));
          float p2 = fg4_exp2(fmaf(s_frag[n][2], exp_mul, -mn_hi));
          float p3 = fg4_exp2(fmaf(s_frag[n][3], exp_mul, -mn_hi));
          s_frag[n][0] = p0; s_frag[n][1] = p1; s_frag[n][2] = p2; s_frag[n][3] = p3;
          rs_lo += p0 + p1;
          rs_hi += p2 + p3;
        }
      } else {
        #pragma unroll
        for (int n = 0; n < SN_TILES; ++n) {
          float p0 = (!fg4_is_finite(mn_lo) || s_frag[n][0] == FG4_NEG_INF) ? 0.0f : fg4_exp2(fmaf(s_frag[n][0], exp_mul, -mn_lo));
          float p1 = (!fg4_is_finite(mn_lo) || s_frag[n][1] == FG4_NEG_INF) ? 0.0f : fg4_exp2(fmaf(s_frag[n][1], exp_mul, -mn_lo));
          float p2 = (!fg4_is_finite(mn_hi) || s_frag[n][2] == FG4_NEG_INF) ? 0.0f : fg4_exp2(fmaf(s_frag[n][2], exp_mul, -mn_hi));
          float p3 = (!fg4_is_finite(mn_hi) || s_frag[n][3] == FG4_NEG_INF) ? 0.0f : fg4_exp2(fmaf(s_frag[n][3], exp_mul, -mn_hi));
          s_frag[n][0] = p0; s_frag[n][1] = p1; s_frag[n][2] = p2; s_frag[n][3] = p3;
          rs_lo += p0 + p1;
          rs_hi += p2 + p3;
        }
      }
      rs_lo += __shfl_xor_sync(0xffffffffu, rs_lo, 1);
      rs_lo += __shfl_xor_sync(0xffffffffu, rs_lo, 2);
      rs_hi += __shfl_xor_sync(0xffffffffu, rs_hi, 1);
      rs_hi += __shfl_xor_sync(0xffffffffu, rs_hi, 2);

      m_lo_val = mn_lo; m_hi_val = mn_hi;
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
          pa[kk][0] = fg4_pack2(s_frag[2 * kk][0], s_frag[2 * kk][1], T{});
          pa[kk][1] = fg4_pack2(s_frag[2 * kk][2], s_frag[2 * kk][3], T{});
          pa[kk][2] = fg4_pack2(s_frag[2 * kk + 1][0], s_frag[2 * kk + 1][1], T{});
          pa[kk][3] = fg4_pack2(s_frag[2 * kk + 1][2], s_frag[2 * kk + 1][3], T{});
        }
        #pragma unroll
        for (int kk = 0; kk < PV_KSTEPS; ++kk) {
          #pragma unroll
          for (int np = 0; np < PV_NP; ++np) {
            unsigned int vb[4];
            int r = kk * 16 + (lane & 15);
            int c = np * 2 + ((lane >> 4) & 1);
            fg4_ldmatrix_x4_trans(vb[0], vb[1], vb[2], vb[3], vf_s + (unsigned)fg4_sw<HD>(r, c));
            fg4_mma16x8x16<T>(
                o_acc[2 * np][0], o_acc[2 * np][1], o_acc[2 * np][2], o_acc[2 * np][3],
                pa[kk][0], pa[kk][1], pa[kk][2], pa[kk][3], vb[0], vb[1],
                o_acc[2 * np][0], o_acc[2 * np][1], o_acc[2 * np][2], o_acc[2 * np][3]);
            fg4_mma16x8x16<T>(
                o_acc[2 * np + 1][0], o_acc[2 * np + 1][1], o_acc[2 * np + 1][2], o_acc[2 * np + 1][3],
                pa[kk][0], pa[kk][1], pa[kk][2], pa[kk][3], vb[2], vb[3],
                o_acc[2 * np + 1][0], o_acc[2 * np + 1][1], o_acc[2 * np + 1][2], o_acc[2 * np + 1][3]);
          }
        }
      }
    }

    if (tile + 1 < n_tiles) {
      fg4_cp_wait_all();
      __syncthreads();
      dequant();
      __syncthreads();
      if (tile + 2 < n_tiles) issue_raw(kv_start + (tile + 2) * BN);
    }
  }

  if (!warp_active) return;

  if (split_k == 1) {
    float inv_lo = (l_lo > 0.0f) ? (1.0f / l_lo) : 0.0f;
    float inv_hi = (l_hi > 0.0f) ? (1.0f / l_hi) : 0.0f;
    #pragma unroll
    for (int n = 0; n < ON_TILES; ++n) {
      int d_lo = n * 8 + col_lo;
      if (lo_ok) {
        *reinterpret_cast<unsigned int*>(&out[q_off_lo + d_lo]) =
            fg4_pack2(o_acc[n][0] * inv_lo, o_acc[n][1] * inv_lo, T{});
      }
      if (hi_ok) {
        *reinterpret_cast<unsigned int*>(&out[q_off_hi + d_lo]) =
            fg4_pack2(o_acc[n][2] * inv_hi, o_acc[n][3] * inv_hi, T{});
      }
    }
  } else {
    size_t pi_lo = (((size_t)b * NH + h_lo) * Tq + ti_lo) * split_k + split_id;
    size_t pi_hi = (((size_t)b * NH + h_hi) * Tq + ti_hi) * split_k + split_id;
    if ((lane & 3) == 0) {
      if (lo_ok) {
        part_m[pi_lo] = m_lo_val;
        part_l[pi_lo] = l_lo;
      }
      if (hi_ok) {
        part_m[pi_hi] = m_hi_val;
        part_l[pi_hi] = l_hi;
      }
    }
    #pragma unroll
    for (int n = 0; n < ON_TILES; ++n) {
      int d_lo = n * 8 + col_lo;
      if (lo_ok) {
        *reinterpret_cast<float2*>(part_acc + pi_lo * HD + d_lo) =
            make_float2(o_acc[n][0], o_acc[n][1]);
      }
      if (hi_ok) {
        *reinterpret_cast<float2*>(part_acc + pi_hi * HD + d_lo) =
            make_float2(o_acc[n][2], o_acc[n][3]);
      }
    }
  }
}

template <typename T>
__device__ __forceinline__ void flash_nvfp4_gqa_merge_impl(
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    const float* __restrict__ part_acc,
    T* __restrict__ out,
    int split_k)
{
  __shared__ float corr_sh[FG4_SPLIT_MAX];
  __shared__ float inv_l_sh;

  size_t row = (size_t)blockIdx.x;
  size_t base = row * (size_t)split_k;
  int d = (int)threadIdx.x;

  if (d == 0) {
    float m_max = FG4_NEG_INF;
    for (int s = 0; s < split_k; ++s) {
      float ms = part_m[base + s];
      if (ms > m_max) m_max = ms;
    }
    bool m_fin = fg4_is_finite(m_max);
    float l_sum = 0.0f;
    for (int s = 0; s < split_k; ++s) {
      float ms = part_m[base + s];
      float c = (!m_fin || !fg4_is_finite(ms)) ? 0.0f : exp2f(ms - m_max);
      corr_sh[s] = c;
      l_sum += c * part_l[base + s];
    }
    inv_l_sh = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
  }
  __syncthreads();

  float acc = 0.0f;
  for (int s = 0; s < split_k; ++s) {
    float c = corr_sh[s];
    if (c != 0.0f) {
      acc = fmaf(c, part_acc[(base + s) * FG4_HD + d], acc);
    }
  }
  fg4_st(out + row * FG4_HD + d, acc * inv_l_sh);
}

extern "C" {

__global__ void __launch_bounds__(256, 1) flash_nvfp4_gqa_m128_bf16(
    const __nv_bfloat16* q, const unsigned char* k, const unsigned char* v,
    const unsigned char* k_scale, const unsigned char* v_scale,
    __nv_bfloat16* out, float* part_m, float* part_l, float* part_acc,
    float scale, int B, int NH, int NKV, int Tq, int Tkv, int causal, int t_stride, int split_k) {
  flash_nvfp4_gqa_split_impl<__nv_bfloat16, 128, 8>(
      q, k, v, k_scale, v_scale, out, part_m, part_l, part_acc,
      scale, B, NH, NKV, Tq, Tkv, causal, t_stride, split_k);
}

__global__ void __launch_bounds__(256, 1) flash_nvfp4_gqa_m128_f16(
    const __half* q, const unsigned char* k, const unsigned char* v,
    const unsigned char* k_scale, const unsigned char* v_scale,
    __half* out, float* part_m, float* part_l, float* part_acc,
    float scale, int B, int NH, int NKV, int Tq, int Tkv, int causal, int t_stride, int split_k) {
  flash_nvfp4_gqa_split_impl<__half, 128, 8>(
      q, k, v, k_scale, v_scale, out, part_m, part_l, part_acc,
      scale, B, NH, NKV, Tq, Tkv, causal, t_stride, split_k);
}

__global__ void __launch_bounds__(128, 2) flash_nvfp4_gqa_m64_bf16(
    const __nv_bfloat16* q, const unsigned char* k, const unsigned char* v,
    const unsigned char* k_scale, const unsigned char* v_scale,
    __nv_bfloat16* out, float* part_m, float* part_l, float* part_acc,
    float scale, int B, int NH, int NKV, int Tq, int Tkv, int causal, int t_stride, int split_k) {
  flash_nvfp4_gqa_split_impl<__nv_bfloat16, 64, 4>(
      q, k, v, k_scale, v_scale, out, part_m, part_l, part_acc,
      scale, B, NH, NKV, Tq, Tkv, causal, t_stride, split_k);
}

__global__ void __launch_bounds__(128, 2) flash_nvfp4_gqa_m64_f16(
    const __half* q, const unsigned char* k, const unsigned char* v,
    const unsigned char* k_scale, const unsigned char* v_scale,
    __half* out, float* part_m, float* part_l, float* part_acc,
    float scale, int B, int NH, int NKV, int Tq, int Tkv, int causal, int t_stride, int split_k) {
  flash_nvfp4_gqa_split_impl<__half, 64, 4>(
      q, k, v, k_scale, v_scale, out, part_m, part_l, part_acc,
      scale, B, NH, NKV, Tq, Tkv, causal, t_stride, split_k);
}

__global__ void __launch_bounds__(128) flash_nvfp4_gqa_merge_bf16(
    const float* part_m, const float* part_l, const float* part_acc,
    __nv_bfloat16* out, int split_k) {
  flash_nvfp4_gqa_merge_impl<__nv_bfloat16>(part_m, part_l, part_acc, out, split_k);
}

__global__ void __launch_bounds__(128) flash_nvfp4_gqa_merge_f16(
    const float* part_m, const float* part_l, const float* part_acc,
    __half* out, int split_k) {
  flash_nvfp4_gqa_merge_impl<__half>(part_m, part_l, part_acc, out, split_k);
}

}
