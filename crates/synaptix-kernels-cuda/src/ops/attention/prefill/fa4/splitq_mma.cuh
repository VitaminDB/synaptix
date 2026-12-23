#include <cuda_fp16.h>
#include <cuda_bf16.h>

#define FSQ_NEG_INF (__int_as_float(0xFF800000))
#define FSQ_LOG2E 1.4426950408889634f

#define FSQ_BM 64
#define FSQ_BN 32
#define FSQ_WARPS 4
#define FSQ_THREADS 128

__device__ __forceinline__ bool fsq_is_finite(float x) {
  return (__float_as_int(x) & 0x7F800000) != 0x7F800000;
}

__device__ __forceinline__ void fsq_store_f(__half* p, float f) { *p = __float2half(f); }
__device__ __forceinline__ void fsq_store_f(__nv_bfloat16* p, float f) { *p = __float2bfloat16(f); }

__device__ __forceinline__ __half fsq_from_f(float f, __half) { return __float2half(f); }
__device__ __forceinline__ __nv_bfloat16 fsq_from_f(float f, __nv_bfloat16) { return __float2bfloat16(f); }

__device__ __forceinline__ unsigned int fsq_pack2(float a, float b, __half) {
  unsigned int u;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(u) : "f"(b), "f"(a));
  return u;
}
__device__ __forceinline__ unsigned int fsq_pack2(float a, float b, __nv_bfloat16) {
  unsigned int u;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(u) : "f"(b), "f"(a));
  return u;
}

__device__ __forceinline__ float fsq_exp2(float x) {
  float y;
  asm("ex2.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ unsigned int fsq_pack2t(__half a, __half b) {
  union { __half2 h; unsigned int u; } x;
  x.h = __halves2half2(a, b);
  return x.u;
}
__device__ __forceinline__ unsigned int fsq_pack2t(__nv_bfloat16 a, __nv_bfloat16 b) {
  union { __nv_bfloat162 h; unsigned int u; } x;
  x.h = __halves2bfloat162(a, b);
  return x.u;
}

__device__ __forceinline__ unsigned int fsq_load2_smem(const __half* p) {
  union { __half2 h; unsigned int u; } x;
  x.h = *reinterpret_cast<const __half2*>(p);
  return x.u;
}
__device__ __forceinline__ unsigned int fsq_load2_smem(const __nv_bfloat16* p) {
  union { __nv_bfloat162 h; unsigned int u; } x;
  x.h = *reinterpret_cast<const __nv_bfloat162*>(p);
  return x.u;
}

template <typename T>
__device__ __forceinline__ void fsq_mma16x8x16(
    float& d0, float& d1, float& d2, float& d3,
    unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
    unsigned int b0, unsigned int b1,
    float c0, float c1, float c2, float c3);

template <>
__device__ __forceinline__ void fsq_mma16x8x16<__half>(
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
__device__ __forceinline__ void fsq_mma16x8x16_f16acc(
    unsigned int& d0, unsigned int& d1,
    unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
    unsigned int b0, unsigned int b1,
    unsigned int c0, unsigned int c1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
      "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%8,%9};\n"
      : "=r"(d0), "=r"(d1)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
        "r"(c0), "r"(c1));
}

template <>
__device__ __forceinline__ void fsq_mma16x8x16<__nv_bfloat16>(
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

__device__ __forceinline__ unsigned int fsq_smem_ptr(const void* ptr) {
  unsigned int smem_ptr;
  asm("{ .reg .u64 smem_ptr; cvta.to.shared.u64 smem_ptr, %1;"
      " cvt.u32.u64 %0, smem_ptr; }"
      : "=r"(smem_ptr) : "l"(ptr));
  return smem_ptr;
}
__device__ __forceinline__ void fsq_cp_async_16(unsigned int smem_dst, const void* gmem_src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(smem_dst), "l"(gmem_src));
}
__device__ __forceinline__ void fsq_cp_async_16_zero(unsigned int smem_dst) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16, 0;\n" :: "r"(smem_dst), "l"((const void*)nullptr));
}
__device__ __forceinline__ void fsq_cp_async_commit() {
  asm volatile("cp.async.commit_group;\n");
}
#define FSQ_CP_ASYNC_WAIT_GROUP(N) asm volatile("cp.async.wait_group " #N ";\n")

__device__ __forceinline__ void fsq_ldmatrix_x4(
    unsigned int& r0, unsigned int& r1, unsigned int& r2, unsigned int& r3,
    unsigned int addr) {
  asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void fsq_ldmatrix_x4_trans(
    unsigned int& r0, unsigned int& r1, unsigned int& r2, unsigned int& r3,
    unsigned int addr) {
  asm volatile("ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

template <typename T, int HD, int BM = FSQ_BM, int BN = FSQ_BN, int WARPS = FSQ_WARPS, int STAGES = 1, int PV16 = 0, int VARLEN = 0>
__device__ __forceinline__ void flash_splitq_impl(
    const T* __restrict__ q, const T* __restrict__ k, const T* __restrict__ v,
    T* __restrict__ out, float scale,
    int B, int NH, int NKV, int Tq, int Tkv, int causal, int t_stride, int bshd = 0, int window = 0,
    const unsigned int* __restrict__ tile_meta = nullptr) {
  constexpr int THREADS   = WARPS * 32;
  constexpr int K_STEPS   = HD / 16;
  constexpr int SN_TILES  = BN / 8;
  constexpr int ON_TILES  = HD / 8;
  constexpr int PV_KSTEPS = BN / 16;
  constexpr int KV_CHUNKS = BN * HD / 8;
  constexpr int KV_PASSES = (KV_CHUNKS + THREADS - 1) / THREADS;

  constexpr int KV_LD = HD + 8;

  unsigned int tid    = threadIdx.x;
  int warp_id = (int)(tid >> 5);
  int lane    = (int)(tid & 31);

  unsigned int h;
  unsigned int q_base;
  int q_count;
  int q_pos_base;
  size_t q_row_stride;
  size_t kv_row_stride;
  size_t kv_base_offset;
  size_t q_base_offset;

  if constexpr (VARLEN) {
    unsigned int tile_idx = blockIdx.x;
    h = blockIdx.y;
    if ((int)tile_idx >= B || (int)h >= NH) return;
    unsigned int win_start = tile_meta[tile_idx * 3 + 0];
    unsigned int win_len   = tile_meta[tile_idx * 3 + 1];
    q_base                 = tile_meta[tile_idx * 3 + 2];
    Tq  = (int)win_len;
    Tkv = (int)win_len;
    if ((int)q_base >= Tq) return;
    q_count = (int)((Tq - (int)q_base) < BM ? (Tq - (int)q_base) : BM);
    int n_rep = NH / NKV;
    unsigned int kv_h = h / n_rep;
    q_pos_base = 0;
    q_row_stride  = (size_t)NH * HD;
    kv_row_stride = (size_t)NKV * HD;
    kv_base_offset = ((size_t)win_start * NKV + kv_h) * HD;
    q_base_offset  = ((size_t)win_start * NH + h) * HD;
  } else {
    unsigned int q_tile = blockIdx.x;
    unsigned int bh     = blockIdx.y;
    unsigned int b      = bh / NH;
    h                   = bh % NH;
    if ((int)b >= B) return;
    q_base = q_tile * BM;
    if ((int)q_base >= Tq) return;
    q_count = (int)((Tq - (int)q_base) < BM ? (Tq - (int)q_base) : BM);

    int n_rep = NH / NKV;
    unsigned int kv_h = h / n_rep;
    q_pos_base = (Tkv >= Tq) ? (Tkv - Tq) : 0;

    long kv_stride = (t_stride > 0) ? (long)t_stride : (long)Tkv;
    q_row_stride  = bshd ? (size_t)NH * HD : (size_t)HD;
    kv_row_stride = bshd ? (size_t)NKV * HD : (size_t)HD;
    kv_base_offset = bshd
        ? ((size_t)b * Tkv * NKV + kv_h) * HD
        : ((size_t)b * NKV + kv_h) * (size_t)kv_stride * HD;
    q_base_offset = bshd
        ? ((size_t)b * Tq * NH + h) * HD
        : ((size_t)b * NH + h) * (size_t)Tq * HD;
  }

  extern __shared__ unsigned char smem[];

  T* k_sm_s[STAGES];
  T* v_sm_s[STAGES];
  #pragma unroll
  for (int s = 0; s < STAGES; ++s) {
    k_sm_s[s] = (T*)smem + (size_t)s * 2 * BN * KV_LD;
    v_sm_s[s] = k_sm_s[s] + BN * KV_LD;
  }

  unsigned int q_frag[K_STEPS][4];
  {
    int row_lo = warp_id * 16 + lane / 4;
    int row_hi = row_lo + 8;
    int col_lo = (lane % 4) * 2;
    int col_hi = col_lo + 8;
    const unsigned int zero2 = fsq_pack2(0.0f, 0.0f, T{});
    size_t off_lo = q_base_offset + (size_t)(q_base + row_lo) * q_row_stride;
    size_t off_hi = q_base_offset + (size_t)(q_base + row_hi) * q_row_stride;
    bool lo_ok = row_lo < q_count;
    bool hi_ok = row_hi < q_count;
    #pragma unroll
    for (int ks = 0; ks < K_STEPS; ++ks) {
      int base_k = ks * 16;
      q_frag[ks][0] = lo_ok ? *(const unsigned int*)(q + off_lo + base_k + col_lo) : zero2;
      q_frag[ks][1] = hi_ok ? *(const unsigned int*)(q + off_hi + base_k + col_lo) : zero2;
      q_frag[ks][2] = lo_ok ? *(const unsigned int*)(q + off_lo + base_k + col_hi) : zero2;
      q_frag[ks][3] = hi_ok ? *(const unsigned int*)(q + off_hi + base_k + col_hi) : zero2;
    }
  }

  float o_acc[PV16 ? 1 : ON_TILES][4];
  unsigned int o_acc16[PV16 ? ON_TILES : 1][2];
  if constexpr (PV16) {
    #pragma unroll
    for (int n = 0; n < ON_TILES; ++n) { o_acc16[n][0] = 0u; o_acc16[n][1] = 0u; }
  } else {
    #pragma unroll
    for (int n = 0; n < ON_TILES; ++n) {
      o_acc[n][0] = 0.0f; o_acc[n][1] = 0.0f; o_acc[n][2] = 0.0f; o_acc[n][3] = 0.0f;
    }
  }

  float m_lo = FSQ_NEG_INF, m_hi = FSQ_NEG_INF;
  float l_lo = 0.0f, l_hi = 0.0f;

  int wrow_lo = warp_id * 16 + lane / 4;
  int wrow_hi = wrow_lo + 8;
  int q_pos_lo = q_pos_base + (int)q_base + wrow_lo;
  int q_pos_hi = q_pos_base + (int)q_base + wrow_hi;

  const float sc2 = scale * FSQ_LOG2E;

  auto issue_one_load = [&](const T* __restrict__ src, T* dst, int kv_block_idx) {
    int kv_base_local = kv_block_idx * BN;
    for (int pass = 0; pass < KV_PASSES; ++pass) {
      int chunk = pass * THREADS + (int)tid;
      if (KV_CHUNKS % THREADS != 0 && chunk >= KV_CHUNKS) break;
      int kv_t_local = chunk / (HD / 8);
      int d = (chunk % (HD / 8)) * 8;
      unsigned int smem_dst = fsq_smem_ptr(dst + kv_t_local * KV_LD + d);
      int kv_t = kv_base_local + kv_t_local;
      if (kv_t < Tkv) {
        fsq_cp_async_16(smem_dst, &src[kv_base_offset + (size_t)kv_t * kv_row_stride + d]);
      } else {
        fsq_cp_async_16_zero(smem_dst);
      }
    }
    fsq_cp_async_commit();
  };
  auto issue_kv_load = [&](int kv_block_idx, int stage) {
    issue_one_load(k, k_sm_s[stage], kv_block_idx);
    issue_one_load(v, v_sm_s[stage], kv_block_idx);
  };

  int n_kv_blocks = (Tkv + BN - 1) / BN;
  if (causal) {

    int kv_hi = q_pos_base + (int)q_base + BM;
    int blocks_needed = (kv_hi + BN - 1) / BN;
    if (blocks_needed < n_kv_blocks) n_kv_blocks = blocks_needed;
  }
  int kv_block_start = 0;
  int kv_block_end = n_kv_blocks;
  if (window > 0) {
    int qlo = q_pos_base + (int)q_base;
    int qhi = qlo + q_count - 1;
    int lo = qlo - window;
    if (lo < 0) lo = 0;
    kv_block_start = lo / BN;
    int be = (qhi + window) / BN + 1;
    if (be < kv_block_end) kv_block_end = be;
  }
  if (STAGES == 2) issue_kv_load(kv_block_start, 0);

  for (int kv_block = kv_block_start; kv_block < kv_block_end; ++kv_block) {
    T* k_sm;
    T* v_sm;
    if (STAGES == 2) {

      int cur = kv_block & 1;
      if (kv_block + 1 < kv_block_end) {
        issue_kv_load(kv_block + 1, cur ^ 1);
        FSQ_CP_ASYNC_WAIT_GROUP(2);
      } else {
        FSQ_CP_ASYNC_WAIT_GROUP(0);
      }
      k_sm = k_sm_s[cur];
      v_sm = v_sm_s[cur];
    } else {

      issue_kv_load(kv_block, 0);
      FSQ_CP_ASYNC_WAIT_GROUP(0);
      k_sm = k_sm_s[0];
      v_sm = v_sm_s[0];
    }
    __syncthreads();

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
        int n = i / (K_STEPS / 2);
        int kp = i % (K_STEPS / 2);
        return fsq_smem_ptr(k_sm + (n * 8 + (lane & 7)) * KV_LD + kp * 32 + ((lane >> 3) & 3) * 8);
      };
      unsigned int kb[2][4];
      fsq_ldmatrix_x4(kb[0][0], kb[0][1], kb[0][2], kb[0][3], kb_addr(0));
      #pragma unroll
      for (int i = 0; i < QK_ITERS; ++i) {
        int cur = i & 1;
        if (i + 1 < QK_ITERS) {
          fsq_ldmatrix_x4(kb[cur ^ 1][0], kb[cur ^ 1][1], kb[cur ^ 1][2], kb[cur ^ 1][3], kb_addr(i + 1));
        }
        int n = i / (K_STEPS / 2);
        int kp = i % (K_STEPS / 2);
        fsq_mma16x8x16<T>(s_frag[n][0], s_frag[n][1], s_frag[n][2], s_frag[n][3],
            q_frag[2 * kp][0], q_frag[2 * kp][1], q_frag[2 * kp][2], q_frag[2 * kp][3],
            kb[cur][0], kb[cur][1], s_frag[n][0], s_frag[n][1], s_frag[n][2], s_frag[n][3]);
        fsq_mma16x8x16<T>(s_frag[n][0], s_frag[n][1], s_frag[n][2], s_frag[n][3],
            q_frag[2 * kp + 1][0], q_frag[2 * kp + 1][1], q_frag[2 * kp + 1][2], q_frag[2 * kp + 1][3],
            kb[cur][2], kb[cur][3], s_frag[n][0], s_frag[n][1], s_frag[n][2], s_frag[n][3]);
      }
    }

    int wq_lo = q_pos_base + (int)q_base + warp_id * 16;
    bool full_tile = (kv_count_local == BN) && (q_count == BM)
        && (!causal || kv_base_local + BN - 1 <= wq_lo)
        && (window == 0
            || (kv_base_local >= wq_lo + 15 - window && kv_base_local + BN - 1 <= wq_lo + window));

    float exp_mul = full_tile ? sc2 : 1.0f;
    if (!full_tile) {
      int col_base = (lane % 4) * 2;
      #pragma unroll
      for (int n = 0; n < SN_TILES; ++n) {
        int c0 = n * 8 + col_base;
        int c1 = c0 + 1;
        auto msk = [&](float s, int q_row_idx, int q_pos, int kv_c) {
          if (q_row_idx >= q_count) return FSQ_NEG_INF;
          if (kv_c >= kv_count_local) return FSQ_NEG_INF;
          if (causal && kv_c + kv_base_local > q_pos) return FSQ_NEG_INF;
          if (window > 0) {
            int d = q_pos - (kv_c + kv_base_local);
            if (d > window || d < -window) return FSQ_NEG_INF;
          }
          return s * sc2;
        };
        s_frag[n][0] = msk(s_frag[n][0], wrow_lo, q_pos_lo, c0);
        s_frag[n][1] = msk(s_frag[n][1], wrow_lo, q_pos_lo, c1);
        s_frag[n][2] = msk(s_frag[n][2], wrow_hi, q_pos_hi, c0);
        s_frag[n][3] = msk(s_frag[n][3], wrow_hi, q_pos_hi, c1);
      }
    }

    float bm_lo = FSQ_NEG_INF, bm_hi = FSQ_NEG_INF;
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
    if (!fsq_is_finite(m_lo)) alpha_lo = 0.0f;
    else if (!fsq_is_finite(mn_lo)) alpha_lo = 1.0f;
    else alpha_lo = fsq_exp2(m_lo - mn_lo);
    if (!fsq_is_finite(m_hi)) alpha_hi = 0.0f;
    else if (!fsq_is_finite(mn_hi)) alpha_hi = 1.0f;
    else alpha_hi = fsq_exp2(m_hi - mn_hi);

    float rs_lo = 0.0f, rs_hi = 0.0f;
    #pragma unroll
    for (int n = 0; n < SN_TILES; ++n) {
      float p0 = (!fsq_is_finite(mn_lo) || s_frag[n][0] == FSQ_NEG_INF) ? 0.0f : fsq_exp2(fmaf(s_frag[n][0], exp_mul, -mn_lo));
      float p1 = (!fsq_is_finite(mn_lo) || s_frag[n][1] == FSQ_NEG_INF) ? 0.0f : fsq_exp2(fmaf(s_frag[n][1], exp_mul, -mn_lo));
      float p2 = (!fsq_is_finite(mn_hi) || s_frag[n][2] == FSQ_NEG_INF) ? 0.0f : fsq_exp2(fmaf(s_frag[n][2], exp_mul, -mn_hi));
      float p3 = (!fsq_is_finite(mn_hi) || s_frag[n][3] == FSQ_NEG_INF) ? 0.0f : fsq_exp2(fmaf(s_frag[n][3], exp_mul, -mn_hi));
      s_frag[n][0] = p0; s_frag[n][1] = p1; s_frag[n][2] = p2; s_frag[n][3] = p3;
      rs_lo += p0 + p1;
      rs_hi += p2 + p3;
    }
    rs_lo += __shfl_xor_sync(0xffffffffu, rs_lo, 1);
    rs_lo += __shfl_xor_sync(0xffffffffu, rs_lo, 2);
    rs_hi += __shfl_xor_sync(0xffffffffu, rs_hi, 1);
    rs_hi += __shfl_xor_sync(0xffffffffu, rs_hi, 2);

    float l_old_lo = l_lo, l_old_hi = l_hi;
    m_lo = mn_lo; m_hi = mn_hi;
    l_lo = l_lo * alpha_lo + rs_lo;
    l_hi = l_hi * alpha_hi + rs_hi;
    float pnorm_lo = 1.0f, pnorm_hi = 1.0f;

    if constexpr (PV16) {
      float f_lo = (l_lo > 0.0f) ? (l_old_lo * alpha_lo / l_lo) : 0.0f;
      float f_hi = (l_hi > 0.0f) ? (l_old_hi * alpha_hi / l_hi) : 0.0f;
      pnorm_lo = (l_lo > 0.0f) ? (1.0f / l_lo) : 0.0f;
      pnorm_hi = (l_hi > 0.0f) ? (1.0f / l_hi) : 0.0f;
      if (!__all_sync(0xffffffffu, f_lo == 1.0f && f_hi == 1.0f)) {
        unsigned int fl2 = fsq_pack2(f_lo, f_lo, __half{});
        unsigned int fh2 = fsq_pack2(f_hi, f_hi, __half{});
        #pragma unroll
        for (int n = 0; n < ON_TILES; ++n) {
          union { __half2 h; unsigned int u; } a, b;
          a.u = o_acc16[n][0];
          a.h = __hmul2(a.h, *reinterpret_cast<__half2*>(&fl2));
          o_acc16[n][0] = a.u;
          b.u = o_acc16[n][1];
          b.h = __hmul2(b.h, *reinterpret_cast<__half2*>(&fh2));
          o_acc16[n][1] = b.u;
        }
      }
    } else if (!__all_sync(0xffffffffu, alpha_lo == 1.0f && alpha_hi == 1.0f)) {
      {
        #pragma unroll
        for (int n = 0; n < ON_TILES; ++n) {
          o_acc[n][0] *= alpha_lo; o_acc[n][1] *= alpha_lo;
          o_acc[n][2] *= alpha_hi; o_acc[n][3] *= alpha_hi;
        }
      }
    }

    {

      constexpr int PV_NP = ON_TILES / 2;
      auto vb_addr = [&](int i) {
        int kk = i / PV_NP;
        int np = i % PV_NP;
        return fsq_smem_ptr(v_sm + (kk * 16 + (lane & 15)) * KV_LD + np * 16 + ((lane >> 4) & 1) * 8);
      };
      unsigned int vb[2][4];
      fsq_ldmatrix_x4_trans(vb[0][0], vb[0][1], vb[0][2], vb[0][3], vb_addr(0));
      unsigned int a0 = 0, a1 = 0, a2 = 0, a3 = 0;
      #pragma unroll
      for (int i = 0; i < PV_KSTEPS * PV_NP; ++i) {
        int cur = i & 1;
        if (i + 1 < PV_KSTEPS * PV_NP) {
          fsq_ldmatrix_x4_trans(vb[cur ^ 1][0], vb[cur ^ 1][1], vb[cur ^ 1][2], vb[cur ^ 1][3], vb_addr(i + 1));
        }
        int kk = i / PV_NP;
        int np = i % PV_NP;
        if (np == 0) {
          if constexpr (PV16) {
            a0 = fsq_pack2(s_frag[2 * kk][0] * pnorm_lo,     s_frag[2 * kk][1] * pnorm_lo,     T{});
            a1 = fsq_pack2(s_frag[2 * kk][2] * pnorm_hi,     s_frag[2 * kk][3] * pnorm_hi,     T{});
            a2 = fsq_pack2(s_frag[2 * kk + 1][0] * pnorm_lo, s_frag[2 * kk + 1][1] * pnorm_lo, T{});
            a3 = fsq_pack2(s_frag[2 * kk + 1][2] * pnorm_hi, s_frag[2 * kk + 1][3] * pnorm_hi, T{});
          } else {
            a0 = fsq_pack2(s_frag[2 * kk][0],     s_frag[2 * kk][1],     T{});
            a1 = fsq_pack2(s_frag[2 * kk][2],     s_frag[2 * kk][3],     T{});
            a2 = fsq_pack2(s_frag[2 * kk + 1][0], s_frag[2 * kk + 1][1], T{});
            a3 = fsq_pack2(s_frag[2 * kk + 1][2], s_frag[2 * kk + 1][3], T{});
          }
        }
        if constexpr (PV16) {
          fsq_mma16x8x16_f16acc(o_acc16[2 * np][0], o_acc16[2 * np][1],
              a0, a1, a2, a3, vb[cur][0], vb[cur][1],
              o_acc16[2 * np][0], o_acc16[2 * np][1]);
          fsq_mma16x8x16_f16acc(o_acc16[2 * np + 1][0], o_acc16[2 * np + 1][1],
              a0, a1, a2, a3, vb[cur][2], vb[cur][3],
              o_acc16[2 * np + 1][0], o_acc16[2 * np + 1][1]);
        } else {
          fsq_mma16x8x16<T>(o_acc[2 * np][0], o_acc[2 * np][1], o_acc[2 * np][2], o_acc[2 * np][3],
              a0, a1, a2, a3, vb[cur][0], vb[cur][1],
              o_acc[2 * np][0], o_acc[2 * np][1], o_acc[2 * np][2], o_acc[2 * np][3]);
          fsq_mma16x8x16<T>(o_acc[2 * np + 1][0], o_acc[2 * np + 1][1], o_acc[2 * np + 1][2], o_acc[2 * np + 1][3],
              a0, a1, a2, a3, vb[cur][2], vb[cur][3],
              o_acc[2 * np + 1][0], o_acc[2 * np + 1][1], o_acc[2 * np + 1][2], o_acc[2 * np + 1][3]);
        }
      }
    }
    __syncthreads();
  }

  {
    int col_lo = (lane % 4) * 2;
    float inv_lo = PV16 ? 1.0f : ((l_lo > 0.0f) ? 1.0f / l_lo : 0.0f);
    float inv_hi = PV16 ? 1.0f : ((l_hi > 0.0f) ? 1.0f / l_hi : 0.0f);
    bool lo_valid = wrow_lo < q_count;
    bool hi_valid = wrow_hi < q_count;
    #pragma unroll
    for (int n = 0; n < ON_TILES; ++n) {
      int d_lo = n * 8 + col_lo;
      float e0, e1, e2, e3;
      if constexpr (PV16) {
        union { __half2 h; unsigned int u; } a, b;
        a.u = o_acc16[n][0];
        b.u = o_acc16[n][1];
        float2 fa = __half22float2(a.h);
        float2 fb = __half22float2(b.h);
        e0 = fa.x; e1 = fa.y; e2 = fb.x; e3 = fb.y;
      } else {
        e0 = o_acc[n][0]; e1 = o_acc[n][1]; e2 = o_acc[n][2]; e3 = o_acc[n][3];
      }
      if (lo_valid) {
        size_t off = q_base_offset + (size_t)(q_base + wrow_lo) * q_row_stride + d_lo;
        fsq_store_f(&out[off], e0 * inv_lo);
        fsq_store_f(&out[off + 1], e1 * inv_lo);
      }
      if (hi_valid) {
        size_t off = q_base_offset + (size_t)(q_base + wrow_hi) * q_row_stride + d_lo;
        fsq_store_f(&out[off], e2 * inv_hi);
        fsq_store_f(&out[off + 1], e3 * inv_hi);
      }
    }
  }
}
