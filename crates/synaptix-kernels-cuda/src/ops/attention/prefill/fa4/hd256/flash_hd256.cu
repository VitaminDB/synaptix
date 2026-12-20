#include <cuda_fp16.h>
#include <cuda_bf16.h>

#define FHD256_NEG_INF (__int_as_float(0xFF800000))
#define FHD256_LOG2E 1.4426950408889634f

__device__ __forceinline__ bool fhd256_is_finite(float x) {
  return (__float_as_int(x) & 0x7F800000) != 0x7F800000;
}

__device__ __forceinline__ unsigned int fhd256_pack2(float a, float b, __half) {
  unsigned int u;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(u) : "f"(b), "f"(a));
  return u;
}
__device__ __forceinline__ unsigned int fhd256_pack2(float a, float b, __nv_bfloat16) {
  unsigned int u;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(u) : "f"(b), "f"(a));
  return u;
}

__device__ __forceinline__ float fhd256_exp2(float x) {
  float y;
  asm("ex2.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

template <typename T>
__device__ __forceinline__ void fhd256_mma16x8x16(
    float& d0, float& d1, float& d2, float& d3,
    unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
    unsigned int b0, unsigned int b1,
    float c0, float c1, float c2, float c3);

template <>
__device__ __forceinline__ void fhd256_mma16x8x16<__half>(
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
__device__ __forceinline__ void fhd256_mma16x8x16<__nv_bfloat16>(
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

__device__ __forceinline__ unsigned int fhd256_smem_ptr(const void* ptr) {
  unsigned int smem_ptr;
  asm("{ .reg .u64 smem_ptr; cvta.to.shared.u64 smem_ptr, %1;"
      " cvt.u32.u64 %0, smem_ptr; }"
      : "=r"(smem_ptr) : "l"(ptr));
  return smem_ptr;
}

__device__ __forceinline__ void fhd256_cp_async_16(unsigned int smem_dst, const void* gmem_src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_dst), "l"(gmem_src));
}
__device__ __forceinline__ void fhd256_cp_async_16_zero(unsigned int smem_dst) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;\n" :: "r"(smem_dst), "l"((const void*)nullptr));
}
__device__ __forceinline__ void fhd256_cp_commit() {
  asm volatile("cp.async.commit_group;\n");
}
__device__ __forceinline__ void fhd256_cp_wait0() {
  asm volatile("cp.async.wait_group 0;\n");
}

__device__ __forceinline__ void fhd256_ldmatrix_x4(
    unsigned int& r0, unsigned int& r1, unsigned int& r2, unsigned int& r3,
    unsigned int addr) {
  asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void fhd256_ldmatrix_x4_trans(
    unsigned int& r0, unsigned int& r1, unsigned int& r2, unsigned int& r3,
    unsigned int addr) {
  asm volatile("ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ int fhd256_swz(int row, int col) {
  return (((col >> 3) ^ (row & 7)) << 3);
}

template <typename T>
__device__ __forceinline__ void flash_hd256_impl(
    const T* __restrict__ q,
    const T* __restrict__ k,
    const T* __restrict__ v,
    T* __restrict__ out,
    float scale,
    int B, int NH, int NKV, int Tq, int Tkv, int causal,
    long long q_b_stride, long long q_h_stride, long long q_row_stride,
    long long kv_b_stride, long long kv_h_stride, long long kv_row_stride,
    long long o_b_stride, long long o_h_stride, long long o_row_stride) {
  constexpr int HD = 256;
  constexpr int HALF_D = 128;
  constexpr int BM = 64;
  constexpr int BN = 64;
  constexpr int THREADS = 256;
  constexpr int K_STEPS_HALF = HALF_D / 16;
  constexpr int SN_TILES = BN / 8;
  constexpr int ON_TILES_HALF = HALF_D / 8;
  constexpr int PV_KSTEPS = BN / 16;
  constexpr int KV_CHUNKS = (BN * HD) / 8;
  constexpr int KV_PASSES = KV_CHUNKS / THREADS;

  unsigned int q_tile = blockIdx.x;
  unsigned int bh = blockIdx.y;
  int b = (int)(bh / (unsigned int)NH);
  int h = (int)(bh % (unsigned int)NH);
  if (b >= B) return;

  int q_base = (int)(q_tile * BM);
  if (q_base >= Tq) return;
  int q_count = (Tq - q_base < BM) ? (Tq - q_base) : BM;

  int tid = (int)threadIdx.x;
  int warp_id = tid >> 5;
  int lane = tid & 31;
  int warp_m = warp_id >> 1;
  int warp_d = warp_id & 1;
  int d_off = warp_d * HALF_D;

  int kv_h = h / (NH / NKV);
  int q_pos_base = (Tkv >= Tq) ? (Tkv - Tq) : 0;

  const T* q_ptr = q + (long long)b * q_b_stride + (long long)h * q_h_stride;
  const T* k_ptr = k + (long long)b * kv_b_stride + (long long)kv_h * kv_h_stride;
  const T* v_ptr = v + (long long)b * kv_b_stride + (long long)kv_h * kv_h_stride;
  T* o_ptr = out + (long long)b * o_b_stride + (long long)h * o_h_stride;

  extern __shared__ unsigned char smem[];
  T* k_sm = reinterpret_cast<T*>(smem);
  T* v_sm = reinterpret_cast<T*>(smem + (size_t)BN * HD * sizeof(T));
  float* s_red = reinterpret_cast<float*>(smem + (size_t)2 * BN * HD * sizeof(T));

  unsigned int q_frag[K_STEPS_HALF][4];
  {
    int row_lo = warp_m * 16 + (lane >> 2);
    int row_hi = row_lo + 8;
    int col_lo = (lane & 3) * 2;
    int col_hi = col_lo + 8;
    const unsigned int zero2 = fhd256_pack2(0.0f, 0.0f, T{});
    const T* q_lo = q_ptr + (long long)(q_base + row_lo) * q_row_stride + d_off;
    const T* q_hi = q_ptr + (long long)(q_base + row_hi) * q_row_stride + d_off;
    bool lo_ok = row_lo < q_count;
    bool hi_ok = row_hi < q_count;
    #pragma unroll
    for (int ks = 0; ks < K_STEPS_HALF; ++ks) {
      int bk = ks * 16;
      q_frag[ks][0] = lo_ok ? *reinterpret_cast<const unsigned int*>(q_lo + bk + col_lo) : zero2;
      q_frag[ks][1] = hi_ok ? *reinterpret_cast<const unsigned int*>(q_hi + bk + col_lo) : zero2;
      q_frag[ks][2] = lo_ok ? *reinterpret_cast<const unsigned int*>(q_lo + bk + col_hi) : zero2;
      q_frag[ks][3] = hi_ok ? *reinterpret_cast<const unsigned int*>(q_hi + bk + col_hi) : zero2;
    }
  }

  float o_acc[ON_TILES_HALF][4];
  #pragma unroll
  for (int n = 0; n < ON_TILES_HALF; ++n) {
    o_acc[n][0] = 0.0f;
    o_acc[n][1] = 0.0f;
    o_acc[n][2] = 0.0f;
    o_acc[n][3] = 0.0f;
  }

  float m_lo = FHD256_NEG_INF;
  float m_hi = FHD256_NEG_INF;
  float l_lo = 0.0f;
  float l_hi = 0.0f;

  int wrow_lo = warp_m * 16 + (lane >> 2);
  int wrow_hi = wrow_lo + 8;
  int q_pos_lo = q_pos_base + q_base + wrow_lo;
  int q_pos_hi = q_pos_base + q_base + wrow_hi;
  const float sc2 = scale * FHD256_LOG2E;

  int n_kv_blocks = (Tkv + BN - 1) / BN;
  if (causal) {
    int kv_hi = q_pos_base + q_base + BM;
    int blocks_needed = (kv_hi + BN - 1) / BN;
    if (blocks_needed < n_kv_blocks) n_kv_blocks = blocks_needed;
  }
  if (n_kv_blocks <= 0) return;

  const int ld_col = (tid & 31) << 3;
  const int ld_row0 = tid >> 5;
  const unsigned int k_sm_base = fhd256_smem_ptr(k_sm);
  const unsigned int v_sm_base = fhd256_smem_ptr(v_sm);
  const unsigned int swz_off = (unsigned int)(fhd256_swz(ld_row0, ld_col) * (int)sizeof(T));
  const long long row_step_8 = 8LL * kv_row_stride;

  auto issue_load = [&](const T* __restrict__ src, unsigned int dst_base, int kv_block_idx) {
    int kv_base_local = kv_block_idx * BN;
    int row = ld_row0;
    unsigned int smem_dst = dst_base + (unsigned int)(row * HD * (int)sizeof(T)) + swz_off;
    if (kv_base_local + BN <= Tkv) {
      const T* gptr = src + (long long)(kv_base_local + row) * kv_row_stride + ld_col;
      #pragma unroll 1
      for (int pass = 0; pass < KV_PASSES; ++pass) {
        fhd256_cp_async_16(smem_dst, gptr);
        gptr += row_step_8;
        smem_dst += (unsigned int)(8 * HD * (int)sizeof(T));
      }
    } else {
      const T* gptr = src + (long long)(kv_base_local + row) * kv_row_stride + ld_col;
      int kv_t = kv_base_local + row;
      #pragma unroll 1
      for (int pass = 0; pass < KV_PASSES; ++pass) {
        if (kv_t < Tkv) {
          fhd256_cp_async_16(smem_dst, gptr);
        } else {
          fhd256_cp_async_16_zero(smem_dst);
        }
        gptr += row_step_8;
        kv_t += 8;
        smem_dst += (unsigned int)(8 * HD * (int)sizeof(T));
      }
    }
    fhd256_cp_commit();
  };

  float* my_s = s_red + ((warp_m * 2 + warp_d) * 32 * 32);
  const float* peer_s = s_red + ((warp_m * 2 + (warp_d ^ 1)) * 32 * 32);

  issue_load(k_ptr, k_sm_base, 0);
  fhd256_cp_wait0();
  __syncthreads();

  for (int kv_block = 0; kv_block < n_kv_blocks; ++kv_block) {
    issue_load(v_ptr, v_sm_base, kv_block);

    float s_frag[SN_TILES][4];
    #pragma unroll
    for (int n = 0; n < SN_TILES; ++n) {
      s_frag[n][0] = 0.0f;
      s_frag[n][1] = 0.0f;
      s_frag[n][2] = 0.0f;
      s_frag[n][3] = 0.0f;
    }

    {
      int k_r = lane & 7;
      int k_c_base = d_off + ((lane >> 3) & 3) * 8;
      #pragma unroll
      for (int kp = 0; kp < K_STEPS_HALF / 2; ++kp) {
        unsigned int col_swz = (unsigned int)(fhd256_swz(k_r, k_c_base + kp * 32) * (int)sizeof(T));
        unsigned int addr = k_sm_base + (unsigned int)(k_r * HD * (int)sizeof(T)) + col_swz;
        unsigned int kb0, kb1, kb2, kb3;
        fhd256_ldmatrix_x4(kb0, kb1, kb2, kb3, addr);
        #pragma unroll
        for (int n = 0; n < SN_TILES; ++n) {
          unsigned int nb0, nb1, nb2, nb3;
          if (n + 1 < SN_TILES) {
            fhd256_ldmatrix_x4(nb0, nb1, nb2, nb3, addr + (unsigned int)((n + 1) * 8 * HD * (int)sizeof(T)));
          }
          fhd256_mma16x8x16<T>(s_frag[n][0], s_frag[n][1], s_frag[n][2], s_frag[n][3],
              q_frag[2 * kp][0], q_frag[2 * kp][1], q_frag[2 * kp][2], q_frag[2 * kp][3],
              kb0, kb1, s_frag[n][0], s_frag[n][1], s_frag[n][2], s_frag[n][3]);
          fhd256_mma16x8x16<T>(s_frag[n][0], s_frag[n][1], s_frag[n][2], s_frag[n][3],
              q_frag[2 * kp + 1][0], q_frag[2 * kp + 1][1], q_frag[2 * kp + 1][2], q_frag[2 * kp + 1][3],
              kb2, kb3, s_frag[n][0], s_frag[n][1], s_frag[n][2], s_frag[n][3]);
          kb0 = nb0; kb1 = nb1; kb2 = nb2; kb3 = nb3;
        }
      }
    }

    #pragma unroll
    for (int n = 0; n < SN_TILES; ++n) {
      my_s[(n * 4 + 0) * 32 + lane] = s_frag[n][0];
      my_s[(n * 4 + 1) * 32 + lane] = s_frag[n][1];
      my_s[(n * 4 + 2) * 32 + lane] = s_frag[n][2];
      my_s[(n * 4 + 3) * 32 + lane] = s_frag[n][3];
    }

    fhd256_cp_wait0();
    __syncthreads();

    if (kv_block + 1 < n_kv_blocks) {
      issue_load(k_ptr, k_sm_base, kv_block + 1);
    }

    #pragma unroll
    for (int n = 0; n < SN_TILES; ++n) {
      s_frag[n][0] += peer_s[(n * 4 + 0) * 32 + lane];
      s_frag[n][1] += peer_s[(n * 4 + 1) * 32 + lane];
      s_frag[n][2] += peer_s[(n * 4 + 2) * 32 + lane];
      s_frag[n][3] += peer_s[(n * 4 + 3) * 32 + lane];
    }

    int kv_base_local = kv_block * BN;
    int rem = Tkv - kv_base_local;
    int kv_count_local = rem < BN ? rem : BN;
    bool full_tile = (kv_count_local == BN) && (q_count == BM)
        && (!causal || kv_base_local + BN - 1 <= q_pos_base + q_base + warp_m * 16);
    float exp_mul = full_tile ? sc2 : 1.0f;

    if (!full_tile) {
      int col_base = (lane & 3) * 2;
      #pragma unroll
      for (int n = 0; n < SN_TILES; ++n) {
        int c0 = n * 8 + col_base;
        int c1 = c0 + 1;
        auto msk = [&](float sv, int q_row_idx, int q_pos, int kv_c) {
          if (q_row_idx >= q_count) return FHD256_NEG_INF;
          if (kv_c >= kv_count_local) return FHD256_NEG_INF;
          if (causal && kv_c + kv_base_local > q_pos) return FHD256_NEG_INF;
          return sv * sc2;
        };
        s_frag[n][0] = msk(s_frag[n][0], wrow_lo, q_pos_lo, c0);
        s_frag[n][1] = msk(s_frag[n][1], wrow_lo, q_pos_lo, c1);
        s_frag[n][2] = msk(s_frag[n][2], wrow_hi, q_pos_hi, c0);
        s_frag[n][3] = msk(s_frag[n][3], wrow_hi, q_pos_hi, c1);
      }
    }

    float bm_lo = FHD256_NEG_INF;
    float bm_hi = FHD256_NEG_INF;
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
    float alpha_lo, alpha_hi;
    if (!fhd256_is_finite(m_lo)) alpha_lo = 0.0f;
    else if (!fhd256_is_finite(mn_lo)) alpha_lo = 1.0f;
    else alpha_lo = fhd256_exp2(m_lo - mn_lo);
    if (!fhd256_is_finite(m_hi)) alpha_hi = 0.0f;
    else if (!fhd256_is_finite(mn_hi)) alpha_hi = 1.0f;
    else alpha_hi = fhd256_exp2(m_hi - mn_hi);

    float rs_lo = 0.0f;
    float rs_hi = 0.0f;
    unsigned int p_frag[PV_KSTEPS][4];
    if (full_tile) {
      #pragma unroll
      for (int kk = 0; kk < PV_KSTEPS; ++kk) {
        float p0 = fhd256_exp2(fmaf(s_frag[2 * kk][0], sc2, -mn_lo));
        float p1 = fhd256_exp2(fmaf(s_frag[2 * kk][1], sc2, -mn_lo));
        float p2 = fhd256_exp2(fmaf(s_frag[2 * kk][2], sc2, -mn_hi));
        float p3 = fhd256_exp2(fmaf(s_frag[2 * kk][3], sc2, -mn_hi));
        float p4 = fhd256_exp2(fmaf(s_frag[2 * kk + 1][0], sc2, -mn_lo));
        float p5 = fhd256_exp2(fmaf(s_frag[2 * kk + 1][1], sc2, -mn_lo));
        float p6 = fhd256_exp2(fmaf(s_frag[2 * kk + 1][2], sc2, -mn_hi));
        float p7 = fhd256_exp2(fmaf(s_frag[2 * kk + 1][3], sc2, -mn_hi));
        p_frag[kk][0] = fhd256_pack2(p0, p1, T{});
        p_frag[kk][1] = fhd256_pack2(p2, p3, T{});
        p_frag[kk][2] = fhd256_pack2(p4, p5, T{});
        p_frag[kk][3] = fhd256_pack2(p6, p7, T{});
        rs_lo += (p0 + p1) + (p4 + p5);
        rs_hi += (p2 + p3) + (p6 + p7);
      }
    } else {
      #pragma unroll
      for (int kk = 0; kk < PV_KSTEPS; ++kk) {
        float p0 = (!fhd256_is_finite(mn_lo) || s_frag[2 * kk][0] == FHD256_NEG_INF) ? 0.0f : fhd256_exp2(s_frag[2 * kk][0] - mn_lo);
        float p1 = (!fhd256_is_finite(mn_lo) || s_frag[2 * kk][1] == FHD256_NEG_INF) ? 0.0f : fhd256_exp2(s_frag[2 * kk][1] - mn_lo);
        float p2 = (!fhd256_is_finite(mn_hi) || s_frag[2 * kk][2] == FHD256_NEG_INF) ? 0.0f : fhd256_exp2(s_frag[2 * kk][2] - mn_hi);
        float p3 = (!fhd256_is_finite(mn_hi) || s_frag[2 * kk][3] == FHD256_NEG_INF) ? 0.0f : fhd256_exp2(s_frag[2 * kk][3] - mn_hi);
        float p4 = (!fhd256_is_finite(mn_lo) || s_frag[2 * kk + 1][0] == FHD256_NEG_INF) ? 0.0f : fhd256_exp2(s_frag[2 * kk + 1][0] - mn_lo);
        float p5 = (!fhd256_is_finite(mn_lo) || s_frag[2 * kk + 1][1] == FHD256_NEG_INF) ? 0.0f : fhd256_exp2(s_frag[2 * kk + 1][1] - mn_lo);
        float p6 = (!fhd256_is_finite(mn_hi) || s_frag[2 * kk + 1][2] == FHD256_NEG_INF) ? 0.0f : fhd256_exp2(s_frag[2 * kk + 1][2] - mn_hi);
        float p7 = (!fhd256_is_finite(mn_hi) || s_frag[2 * kk + 1][3] == FHD256_NEG_INF) ? 0.0f : fhd256_exp2(s_frag[2 * kk + 1][3] - mn_hi);
        p_frag[kk][0] = fhd256_pack2(p0, p1, T{});
        p_frag[kk][1] = fhd256_pack2(p2, p3, T{});
        p_frag[kk][2] = fhd256_pack2(p4, p5, T{});
        p_frag[kk][3] = fhd256_pack2(p6, p7, T{});
        rs_lo += (p0 + p1) + (p4 + p5);
        rs_hi += (p2 + p3) + (p6 + p7);
      }
    }
    rs_lo += __shfl_xor_sync(0xffffffffu, rs_lo, 1);
    rs_lo += __shfl_xor_sync(0xffffffffu, rs_lo, 2);
    rs_hi += __shfl_xor_sync(0xffffffffu, rs_hi, 1);
    rs_hi += __shfl_xor_sync(0xffffffffu, rs_hi, 2);

    m_lo = mn_lo;
    m_hi = mn_hi;
    l_lo = l_lo * alpha_lo + rs_lo;
    l_hi = l_hi * alpha_hi + rs_hi;

    if (!__all_sync(0xffffffffu, alpha_lo == 1.0f && alpha_hi == 1.0f)) {
      #pragma unroll
      for (int n = 0; n < ON_TILES_HALF; ++n) {
        o_acc[n][0] *= alpha_lo;
        o_acc[n][1] *= alpha_lo;
        o_acc[n][2] *= alpha_hi;
        o_acc[n][3] *= alpha_hi;
      }
    }

    {
      constexpr int PV_NP = ON_TILES_HALF / 2;
      int v_r = lane & 15;
      int v_c_base = d_off + ((lane >> 4) & 1) * 8;
      unsigned int v_row_base = v_sm_base + (unsigned int)(v_r * HD * (int)sizeof(T));
      #pragma unroll
      for (int kk = 0; kk < PV_KSTEPS; ++kk) {
        unsigned int row_off = v_row_base + (unsigned int)(kk * 16 * HD * (int)sizeof(T));
        unsigned int vb0, vb1, vb2, vb3;
        fhd256_ldmatrix_x4_trans(vb0, vb1, vb2, vb3,
            row_off + (unsigned int)(fhd256_swz(v_r, v_c_base) * (int)sizeof(T)));
        #pragma unroll
        for (int np = 0; np < PV_NP; ++np) {
          unsigned int nb0, nb1, nb2, nb3;
          if (np + 1 < PV_NP) {
            fhd256_ldmatrix_x4_trans(nb0, nb1, nb2, nb3,
                row_off + (unsigned int)(fhd256_swz(v_r, v_c_base + (np + 1) * 16) * (int)sizeof(T)));
          }
          fhd256_mma16x8x16<T>(o_acc[2 * np][0], o_acc[2 * np][1], o_acc[2 * np][2], o_acc[2 * np][3],
              p_frag[kk][0], p_frag[kk][1], p_frag[kk][2], p_frag[kk][3], vb0, vb1,
              o_acc[2 * np][0], o_acc[2 * np][1], o_acc[2 * np][2], o_acc[2 * np][3]);
          fhd256_mma16x8x16<T>(o_acc[2 * np + 1][0], o_acc[2 * np + 1][1], o_acc[2 * np + 1][2], o_acc[2 * np + 1][3],
              p_frag[kk][0], p_frag[kk][1], p_frag[kk][2], p_frag[kk][3], vb2, vb3,
              o_acc[2 * np + 1][0], o_acc[2 * np + 1][1], o_acc[2 * np + 1][2], o_acc[2 * np + 1][3]);
          vb0 = nb0; vb1 = nb1; vb2 = nb2; vb3 = nb3;
        }
      }
    }

    if (kv_block + 1 < n_kv_blocks) {
      fhd256_cp_wait0();
      __syncthreads();
    }
  }

  {
    int col_lo = (lane & 3) * 2;
    float inv_lo = (l_lo > 0.0f) ? 1.0f / l_lo : 0.0f;
    float inv_hi = (l_hi > 0.0f) ? 1.0f / l_hi : 0.0f;
    bool lo_valid = wrow_lo < q_count;
    bool hi_valid = wrow_hi < q_count;
    T* o_lo = o_ptr + (long long)(q_base + wrow_lo) * o_row_stride + d_off;
    T* o_hi = o_ptr + (long long)(q_base + wrow_hi) * o_row_stride + d_off;
    #pragma unroll
    for (int n = 0; n < ON_TILES_HALF; ++n) {
      int dc = n * 8 + col_lo;
      if (lo_valid) {
        *reinterpret_cast<unsigned int*>(o_lo + dc) = fhd256_pack2(o_acc[n][0] * inv_lo, o_acc[n][1] * inv_lo, T{});
      }
      if (hi_valid) {
        *reinterpret_cast<unsigned int*>(o_hi + dc) = fhd256_pack2(o_acc[n][2] * inv_hi, o_acc[n][3] * inv_hi, T{});
      }
    }
  }
}

extern "C" {

__global__ __launch_bounds__(256, 1) void flash_hd256_bf16(
    const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v, __nv_bfloat16* out,
    float scale, int B, int NH, int NKV, int Tq, int Tkv, int causal,
    long long q_b_stride, long long q_h_stride, long long q_row_stride,
    long long kv_b_stride, long long kv_h_stride, long long kv_row_stride,
    long long o_b_stride, long long o_h_stride, long long o_row_stride) {
  flash_hd256_impl<__nv_bfloat16>(
      q, k, v, out, scale, B, NH, NKV, Tq, Tkv, causal,
      q_b_stride, q_h_stride, q_row_stride,
      kv_b_stride, kv_h_stride, kv_row_stride,
      o_b_stride, o_h_stride, o_row_stride);
}

__global__ __launch_bounds__(256, 1) void flash_hd256_f16(
    const __half* q, const __half* k, const __half* v, __half* out,
    float scale, int B, int NH, int NKV, int Tq, int Tkv, int causal,
    long long q_b_stride, long long q_h_stride, long long q_row_stride,
    long long kv_b_stride, long long kv_h_stride, long long kv_row_stride,
    long long o_b_stride, long long o_h_stride, long long o_row_stride) {
  flash_hd256_impl<__half>(
      q, k, v, out, scale, B, NH, NKV, Tq, Tkv, causal,
      q_b_stride, q_h_stride, q_row_stride,
      kv_b_stride, kv_h_stride, kv_row_stride,
      o_b_stride, o_h_stride, o_row_stride);
}

}
