#include <cuda_bf16.h>
#include <cuda_fp16.h>

#define CP_ASYNC_COMMIT_GROUP() asm volatile("cp.async.commit_group;\n" ::)
#define CP_ASYNC_WAIT_GROUP(n) asm volatile("cp.async.wait_group %0;\n" ::"n"(n))
#define CP_ASYNC_CG(dst, src, bytes)                                           \
  asm volatile("cp.async.cg.shared.global [%0], [%1], %2;\n" ::"r"(dst),       \
               "l"(src), "n"(bytes))
#define LDMATRIX_X4(R0, R1, R2, R3, addr)                                      \
  asm volatile(                                                                \
      "ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"     \
      : "=r"(R0), "=r"(R1), "=r"(R2), "=r"(R3)                                 \
      : "r"(addr))
#define LDMATRIX_X2(R0, R1, addr)                                              \
  asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0, %1}, [%2];\n"    \
               : "=r"(R0), "=r"(R1)                                            \
               : "r"(addr))
namespace {

template <typename T> __device__ __forceinline__ T from_float(float v);
template <>
__device__ __forceinline__ __nv_bfloat16 from_float<__nv_bfloat16>(float v) {
  return __float2bfloat16(v);
}
template <> __device__ __forceinline__ __half from_float<__half>(float v) {
  return __float2half(v);
}
__device__ __forceinline__ float to_float(__nv_bfloat16 v) { return __bfloat162float(v); }
__device__ __forceinline__ float to_float(__half v) { return __half2float(v); }

template <typename T> struct Pack2;
template <> struct Pack2<__nv_bfloat16> { using type = __nv_bfloat162; };
template <> struct Pack2<__half> { using type = __half2; };

template <typename T>
__device__ __forceinline__ void
mma_m16n8k16(float &d0, float &d1, float &d2, float &d3, unsigned a0, unsigned a1,
             unsigned a2, unsigned a3, unsigned b0, unsigned b1);
template <>
__device__ __forceinline__ void
mma_m16n8k16<__nv_bfloat16>(float &d0, float &d1, float &d2, float &d3,
                            unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                            unsigned b0, unsigned b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
template <>
__device__ __forceinline__ void
mma_m16n8k16<__half>(float &d0, float &d1, float &d2, float &d3, unsigned a0,
                     unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                     unsigned b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ int div_ceil(int a, int b) {
  return (a % b != 0) ? (a / b + 1) : (a / b);
}

template <bool PARTIAL>
__device__ __forceinline__ void load16(unsigned smem_addr, const void *gmem,
                                       bool valid) {
  if constexpr (PARTIAL) {
    if (valid) {
      CP_ASYNC_CG(smem_addr, gmem, 16);
    } else {
      asm volatile("st.shared.v4.u32 [%0], {%1, %1, %1, %1};\n" ::"r"(smem_addr),
                   "r"(0));
    }
  } else {
    CP_ASYNC_CG(smem_addr, gmem, 16);
  }
}

#define CP_ASYNC_CG_L2_256(dst, src)                                           \
  asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n" ::"r"(   \
                   dst),                                                       \
               "l"(src))

template <bool PARTIAL>
__device__ __forceinline__ void load16_l2(unsigned smem_addr, const void *gmem,
                                          bool valid) {
  if constexpr (PARTIAL) {
    if (valid) {
      CP_ASYNC_CG_L2_256(smem_addr, gmem);
    } else {
      asm volatile("st.shared.v4.u32 [%0], {%1, %1, %1, %1};\n" ::"r"(smem_addr),
                   "r"(0));
    }
  } else {
    CP_ASYNC_CG_L2_256(smem_addr, gmem);
  }
}

template <const int kColStride = 16, const int kStep = 8>
__device__ __forceinline__ int swizzle_permuted_j(int i, int j) {
  return (((j >> 3) ^ (i >> 2)) % (kColStride >> 3)) << 3;
}

template <typename T, const int MMA_M = 16, const int MMA_N = 8,
          const int MMA_K = 16, const int MMA_TILE_M = 2,
          const int MMA_TILE_N = 4, const int WARP_TILE_M = 4,
          const int WARP_TILE_N = 4, const int WARP_TILE_K = 2,
          const int A_PAD = 0, const int B_PAD = 0, const int K_STAGE = 3,
          const bool BLOCK_SWIZZLE = true, const bool PARTIAL = false,
          const int SLACK = 1>
__device__ __forceinline__ void
gemm_bf16_impl_ex(const T *__restrict__ A, const T *__restrict__ B,
                  T *__restrict__ C, int M, int N, int K,
                  const T *__restrict__ bias, int has_bias,
                  const T *__restrict__ residual, int has_residual,
                  int ldk, float *__restrict__ ws) {
  const int bx = ((int)BLOCK_SWIZZLE) * blockIdx.z * gridDim.x + blockIdx.x;
  const int by = blockIdx.y;
  const int NUM_K_TILES = div_ceil(K, MMA_K * WARP_TILE_K);
  constexpr int BM = MMA_M * MMA_TILE_M * WARP_TILE_M;
  constexpr int BN = MMA_N * MMA_TILE_N * WARP_TILE_N;
  constexpr int BK = MMA_K;

  extern __shared__ __align__(16) char smem_raw[];
  T *smem = reinterpret_cast<T *>(smem_raw);
  T *s_a = smem;
  T *s_b = smem + K_STAGE * BM * (BK + A_PAD) * WARP_TILE_K;
  constexpr int s_a_stage_offset = BM * (BK + A_PAD);
  constexpr int s_b_stage_offset = BN * (BK + B_PAD);
  constexpr int s_a_mma_k_store_offset = K_STAGE * BM * (BK + A_PAD);
  constexpr int s_b_mma_k_store_offset = K_STAGE * BN * (BK + B_PAD);

  const int tid = threadIdx.x;
  const int warp_id = tid / 32;
  const int lane_id = tid % 32;
  const int warp_m = warp_id % MMA_TILE_M;
  const int warp_n = warp_id / MMA_TILE_M;

  static_assert(BM % 64 == 0 && BN % 64 == 0, "g2s рассчитан на тайлы кратные 64");
  const int lrow = tid / 4;
  const int lchunk = tid % 4;
  const int lk = (lchunk % 2) * 8;
  const int lreg_a_off = (lchunk / 2) * s_a_mma_k_store_offset;
  const int lreg_b_off = (lchunk / 2) * s_b_mma_k_store_offset;
  if constexpr (!PARTIAL) {
    if (by * BM + BM - 1 >= M || bx * BN + BN - 1 >= N)
      return;
  }
  bool a_valid_r[BM / 64];
#pragma unroll
  for (int p = 0; p < BM / 64; ++p)
    a_valid_r[p] = by * BM + lrow + p * 64 < M;
  bool b_valid_r[BN / 64];
#pragma unroll
  for (int p = 0; p < BN / 64; ++p)
    b_valid_r[p] = bx * BN + lrow + p * 64 < N;

  float RC[WARP_TILE_M][WARP_TILE_N][4];
#pragma unroll
  for (int i = 0; i < WARP_TILE_M; ++i)
#pragma unroll
    for (int j = 0; j < WARP_TILE_N; ++j) {
      RC[i][j][0] = 0.f;
      RC[i][j][1] = 0.f;
      RC[i][j][2] = 0.f;
      RC[i][j][3] = 0.f;
    }

  unsigned smem_a_base_ptr = __cvta_generic_to_shared(s_a);
  unsigned smem_b_base_ptr = __cvta_generic_to_shared(s_b);

  auto g2s_stage = [&](int slot, int ktile) {
    const int gk = ktile * (BK * WARP_TILE_K) + lchunk * 8;
#pragma unroll
    for (int p = 0; p < BM / 64; ++p) {
      int row = lrow + p * 64;
      unsigned dst =
          (smem_a_base_ptr +
           (lreg_a_off + slot * s_a_stage_offset + row * (BK + A_PAD) +
            swizzle_permuted_j<MMA_K>(row, lk)) *
               sizeof(T));
      load16<PARTIAL>(dst, &A[(size_t)(by * BM + row) * ldk + gk], a_valid_r[p]);
    }
#pragma unroll
    for (int p = 0; p < BN / 64; ++p) {
      int row = lrow + p * 64;
      unsigned dst =
          (smem_b_base_ptr +
           (lreg_b_off + slot * s_b_stage_offset + row * (BK + B_PAD) +
            swizzle_permuted_j<MMA_K>(row, lk)) *
               sizeof(T));
      load16<PARTIAL>(dst, &B[(size_t)(bx * BN + row) * ldk + gk], b_valid_r[p]);
    }
  };

#pragma unroll
  for (int k = 0; k < (K_STAGE - SLACK); ++k) {
    g2s_stage(k, k);
    CP_ASYNC_COMMIT_GROUP();
  }

  CP_ASYNC_WAIT_GROUP(K_STAGE - SLACK - 1);
  __syncthreads();

  unsigned RA[2][WARP_TILE_M][4];
  unsigned RB[2][WARP_TILE_N][2];
  int reg_store_idx = 0;
  int reg_load_idx = 1;

  {
#pragma unroll
    for (int i = 0; i < WARP_TILE_M; ++i) {
      int warp_smem_a_m = warp_m * (MMA_M * WARP_TILE_M) + i * MMA_M;
      int lane_smem_a_m = warp_smem_a_m + lane_id % 16;
      int lane_smem_a_k = (lane_id / 16) * 8;
      unsigned lane_smem_a_ptr =
          (smem_a_base_ptr +
           (0 * s_a_stage_offset + lane_smem_a_m * (BK + A_PAD) +
            swizzle_permuted_j<MMA_K>(lane_smem_a_m, lane_smem_a_k)) *
               sizeof(T));
      LDMATRIX_X4(RA[reg_store_idx][i][0], RA[reg_store_idx][i][1],
                  RA[reg_store_idx][i][2], RA[reg_store_idx][i][3],
                  lane_smem_a_ptr);
    }
#pragma unroll
    for (int j = 0; j < WARP_TILE_N; ++j) {
      int warp_smem_b_n = warp_n * (MMA_N * WARP_TILE_N) + j * MMA_N;
      int lane_smem_b_n = warp_smem_b_n + lane_id % 8;
      int lane_smem_b_k = ((lane_id / 8) % 2) * 8;
      unsigned lane_smem_b_ptr =
          (smem_b_base_ptr +
           s_b_mma_k_store_offset * sizeof(T) * (lane_id / 16) +
           (0 * s_b_stage_offset + lane_smem_b_n * (BK + B_PAD) +
            swizzle_permuted_j<MMA_K>(lane_smem_b_n, lane_smem_b_k)) *
               sizeof(T));
      LDMATRIX_X4(RB[reg_store_idx][j][0], RB[reg_store_idx][j][1],
                  RB[reg_load_idx][j][0], RB[reg_load_idx][j][1],
                  lane_smem_b_ptr);
    }
  }

#pragma unroll
  for (int k = (K_STAGE - 1); k < NUM_K_TILES; ++k) {
    reg_store_idx ^= 1;
    reg_load_idx ^= 1;
    int smem_sel = (k + 1) % K_STAGE;
    int smem_sel_next = (k + 1 - SLACK) % K_STAGE;

    if constexpr (K_STAGE >= 3) {
      CP_ASYNC_WAIT_GROUP(K_STAGE - SLACK - 2);
      if (SLACK == 1 || ((k - (K_STAGE - 1)) % SLACK) == 0)
        __syncthreads();
    }

    g2s_stage(smem_sel_next, k + 1 - SLACK);
    CP_ASYNC_COMMIT_GROUP();

#pragma unroll
    for (int i = 0; i < WARP_TILE_M; ++i) {
      int warp_smem_a_m = warp_m * (MMA_M * WARP_TILE_M) + i * MMA_M;
      int lane_smem_a_m = warp_smem_a_m + lane_id % 16;
      int lane_smem_a_k = (lane_id / 16) * 8;
      unsigned lane_smem_a_ptr =
          (smem_a_base_ptr + s_a_mma_k_store_offset * sizeof(T) +
           (smem_sel * s_a_stage_offset + lane_smem_a_m * (BK + A_PAD) +
            swizzle_permuted_j<MMA_K>(lane_smem_a_m, lane_smem_a_k)) *
               sizeof(T));
      LDMATRIX_X4(RA[reg_store_idx][i][0], RA[reg_store_idx][i][1],
                  RA[reg_store_idx][i][2], RA[reg_store_idx][i][3],
                  lane_smem_a_ptr);
    }

#pragma unroll
    for (int i = 0; i < WARP_TILE_M; ++i)
#pragma unroll
      for (int j = 0; j < WARP_TILE_N; ++j)
        mma_m16n8k16<T>(RC[i][j][0], RC[i][j][1], RC[i][j][2], RC[i][j][3],
                      RA[reg_load_idx][i][0], RA[reg_load_idx][i][1],
                      RA[reg_load_idx][i][2], RA[reg_load_idx][i][3],
                      RB[reg_load_idx][j][0], RB[reg_load_idx][j][1]);

    reg_store_idx ^= 1;
    reg_load_idx ^= 1;

    if constexpr (K_STAGE < 3) {
      CP_ASYNC_WAIT_GROUP(0);
      __syncthreads();
    }

    int smem_sel_reg = (smem_sel + 1) % K_STAGE;
#pragma unroll
    for (int i = 0; i < WARP_TILE_M; ++i) {
      int warp_smem_a_m = warp_m * (MMA_M * WARP_TILE_M) + i * MMA_M;
      int lane_smem_a_m = warp_smem_a_m + lane_id % 16;
      int lane_smem_a_k = (lane_id / 16) * 8;
      unsigned lane_smem_a_ptr =
          (smem_a_base_ptr +
           (smem_sel_reg * s_a_stage_offset + lane_smem_a_m * (BK + A_PAD) +
            swizzle_permuted_j<MMA_K>(lane_smem_a_m, lane_smem_a_k)) *
               sizeof(T));
      LDMATRIX_X4(RA[reg_store_idx][i][0], RA[reg_store_idx][i][1],
                  RA[reg_store_idx][i][2], RA[reg_store_idx][i][3],
                  lane_smem_a_ptr);
    }
#pragma unroll
    for (int j = 0; j < WARP_TILE_N; ++j) {
      int warp_smem_b_n = warp_n * (MMA_N * WARP_TILE_N) + j * MMA_N;
      int lane_smem_b_n = warp_smem_b_n + lane_id % 8;
      int lane_smem_b_k = ((lane_id / 8) % 2) * 8;
      unsigned lane_smem_b_ptr =
          (smem_b_base_ptr +
           (smem_sel_reg * s_b_stage_offset + lane_smem_b_n * (BK + B_PAD) +
            swizzle_permuted_j<MMA_K>(lane_smem_b_n, lane_smem_b_k)) *
               sizeof(T));
      LDMATRIX_X2(RB[reg_store_idx][j][0], RB[reg_store_idx][j][1],
                  lane_smem_b_ptr);
    }

#pragma unroll
    for (int i = 0; i < WARP_TILE_M; ++i)
#pragma unroll
      for (int j = 0; j < WARP_TILE_N; ++j)
        mma_m16n8k16<T>(RC[i][j][0], RC[i][j][1], RC[i][j][2], RC[i][j][3],
                      RA[reg_load_idx][i][0], RA[reg_load_idx][i][1],
                      RA[reg_load_idx][i][2], RA[reg_load_idx][i][3],
                      RB[reg_load_idx][j][0], RB[reg_load_idx][j][1]);

#pragma unroll
    for (int j = 0; j < WARP_TILE_N; ++j) {
      int warp_smem_b_n = warp_n * (MMA_N * WARP_TILE_N) + j * MMA_N;
      int lane_smem_b_n = warp_smem_b_n + lane_id % 8;
      int lane_smem_b_k = ((lane_id / 8) % 2) * 8;
      unsigned lane_smem_b_ptr =
          (smem_b_base_ptr + s_b_mma_k_store_offset * sizeof(T) +
           (smem_sel_reg * s_b_stage_offset + lane_smem_b_n * (BK + B_PAD) +
            swizzle_permuted_j<MMA_K>(lane_smem_b_n, lane_smem_b_k)) *
               sizeof(T));
      LDMATRIX_X2(RB[reg_load_idx][j][0], RB[reg_load_idx][j][1],
                  lane_smem_b_ptr);
    }
  }

  if constexpr (SLACK > 1) {
    __syncthreads();
#pragma unroll
    for (int d = 1; d < SLACK; ++d) {
      int t = NUM_K_TILES - SLACK + d;
      g2s_stage(t % K_STAGE, t);
      CP_ASYNC_COMMIT_GROUP();
    }
  }
  if constexpr ((K_STAGE - 2) > 0 || SLACK > 1) {
    CP_ASYNC_WAIT_GROUP(0);
    __syncthreads();
  }

  {
#pragma unroll
    for (int k = 0; k < (K_STAGE - 1); k++) {
      reg_store_idx ^= 1;
      reg_load_idx ^= 1;
      int stage_sel = ((NUM_K_TILES - (K_STAGE - 1) + k) % K_STAGE);
#pragma unroll
      for (int i = 0; i < WARP_TILE_M; ++i) {
        int warp_smem_a_m = warp_m * (MMA_M * WARP_TILE_M) + i * MMA_M;
        int lane_smem_a_m = warp_smem_a_m + lane_id % 16;
        int lane_smem_a_k = (lane_id / 16) * 8;
        unsigned lane_smem_a_ptr =
            (smem_a_base_ptr + s_a_mma_k_store_offset * sizeof(T) +
             (stage_sel * s_a_stage_offset + lane_smem_a_m * (BK + A_PAD) +
              swizzle_permuted_j<MMA_K>(lane_smem_a_m, lane_smem_a_k)) *
                 sizeof(T));
        LDMATRIX_X4(RA[reg_store_idx][i][0], RA[reg_store_idx][i][1],
                    RA[reg_store_idx][i][2], RA[reg_store_idx][i][3],
                    lane_smem_a_ptr);
      }
#pragma unroll
      for (int i = 0; i < WARP_TILE_M; ++i)
#pragma unroll
        for (int j = 0; j < WARP_TILE_N; ++j)
          mma_m16n8k16<T>(RC[i][j][0], RC[i][j][1], RC[i][j][2], RC[i][j][3],
                        RA[reg_load_idx][i][0], RA[reg_load_idx][i][1],
                        RA[reg_load_idx][i][2], RA[reg_load_idx][i][3],
                        RB[reg_load_idx][j][0], RB[reg_load_idx][j][1]);

      reg_store_idx ^= 1;
      reg_load_idx ^= 1;
#pragma unroll
      for (int i = 0; i < WARP_TILE_M; ++i)
#pragma unroll
        for (int j = 0; j < WARP_TILE_N; ++j)
          mma_m16n8k16<T>(RC[i][j][0], RC[i][j][1], RC[i][j][2], RC[i][j][3],
                        RA[reg_load_idx][i][0], RA[reg_load_idx][i][1],
                        RA[reg_load_idx][i][2], RA[reg_load_idx][i][3],
                        RB[reg_load_idx][j][0], RB[reg_load_idx][j][1]);

      int stage_sel_reg = (stage_sel + 1) % K_STAGE;
#pragma unroll
      for (int i = 0; i < WARP_TILE_M; ++i) {
        int warp_smem_a_m = warp_m * (MMA_M * WARP_TILE_M) + i * MMA_M;
        int lane_smem_a_m = warp_smem_a_m + lane_id % 16;
        int lane_smem_a_k = (lane_id / 16) * 8;
        unsigned lane_smem_a_ptr =
            (smem_a_base_ptr +
             (stage_sel_reg * s_a_stage_offset + lane_smem_a_m * (BK + A_PAD) +
              swizzle_permuted_j<MMA_K>(lane_smem_a_m, lane_smem_a_k)) *
                 sizeof(T));
        LDMATRIX_X4(RA[reg_store_idx][i][0], RA[reg_store_idx][i][1],
                    RA[reg_store_idx][i][2], RA[reg_store_idx][i][3],
                    lane_smem_a_ptr);
      }
#pragma unroll
      for (int j = 0; j < WARP_TILE_N; ++j) {
        int warp_smem_b_n = warp_n * (MMA_N * WARP_TILE_N) + j * MMA_N;
        int lane_smem_b_n = warp_smem_b_n + lane_id % 8;
        int lane_smem_b_k = ((lane_id / 8) % 2) * 8;
        unsigned lane_smem_b_ptr =
            (smem_b_base_ptr +
             s_b_mma_k_store_offset * sizeof(T) * (lane_id / 16) +
             (stage_sel_reg * s_b_stage_offset + lane_smem_b_n * (BK + B_PAD) +
              swizzle_permuted_j<MMA_K>(lane_smem_b_n, lane_smem_b_k)) *
                 sizeof(T));
        LDMATRIX_X4(RB[reg_store_idx][j][0], RB[reg_store_idx][j][1],
                    RB[reg_load_idx][j][0], RB[reg_load_idx][j][1],
                    lane_smem_b_ptr);
      }
    }
  }

#pragma unroll
  for (int i = 0; i < WARP_TILE_M; ++i)
#pragma unroll
    for (int j = 0; j < WARP_TILE_N; ++j) {
      int gmem_m = by * BM + warp_m * (MMA_M * WARP_TILE_M) + i * MMA_M;
      int gmem_n = bx * BN + warp_n * (MMA_N * WARP_TILE_N) + j * MMA_N;
      int row = lane_id / 4;
      int col = (lane_id % 4) * 2;
      float *d = RC[i][j];
      float bc = has_bias ? to_float(bias[gmem_n + col]) : 0.f;
      float bc1 = (has_bias && gmem_n + col + 1 < N) ? to_float(bias[gmem_n + col + 1]) : 0.f;

      using T2 = typename Pack2<T>::type;
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        int gm = gmem_m + row + half * 8;
        if (gm >= M)
          continue;
        size_t r0 = (size_t)gm * N + gmem_n + col;
        float v0 = d[half * 2] + bc;
        float v1 = d[half * 2 + 1] + bc1;
        if (ws != nullptr) {

          if (gmem_n + col < N)
            __stcs(&ws[r0], v0);
          if (gmem_n + col + 1 < N)
            __stcs(&ws[r0 + 1], v1);
          continue;
        }
        if (gmem_n + col + 1 < N && (r0 & 1) == 0) {
          if (has_residual) {
            v0 += to_float(residual[r0]);
            v1 += to_float(residual[r0 + 1]);
          }
          T2 out2;
          out2.x = from_float<T>(v0);
          out2.y = from_float<T>(v1);

          asm volatile("st.global.cs.b32 [%0], %1;\n" ::"l"(&C[r0]),
                       "r"(*reinterpret_cast<unsigned *>(&out2)));
        } else {
          if (gmem_n + col < N)
            C[r0] = from_float<T>(
                v0 + (has_residual ? to_float(residual[r0]) : 0.f));
          if (gmem_n + col + 1 < N)
            C[r0 + 1] = from_float<T>(
                v1 + (has_residual ? to_float(residual[r0 + 1]) : 0.f));
        }
      }
    }
}

template <typename T, const int MMA_M = 16, const int MMA_N = 8,
          const int MMA_K = 16, const int MMA_TILE_M = 2,
          const int MMA_TILE_N = 4, const int WARP_TILE_M = 4,
          const int WARP_TILE_N = 4, const int WARP_TILE_K = 2,
          const int A_PAD = 0, const int B_PAD = 0, const int K_STAGE = 3,
          const bool BLOCK_SWIZZLE = true, const bool PARTIAL = false,
          const int SLACK = 1>
__device__ __forceinline__ void
gemm_bf16_impl(const T *__restrict__ A, const T *__restrict__ B,
               T *__restrict__ C, int M, int N, int K,
               const T *__restrict__ bias, int has_bias,
               const T *__restrict__ residual, int has_residual) {
  gemm_bf16_impl_ex<T, MMA_M, MMA_N, MMA_K, MMA_TILE_M, MMA_TILE_N,
                    WARP_TILE_M, WARP_TILE_N, WARP_TILE_K, A_PAD, B_PAD,
                    K_STAGE, BLOCK_SWIZZLE, PARTIAL, SLACK>(
      A, B, C, M, N, K, bias, has_bias, residual, has_residual, K, nullptr);
}

template <typename T, const int K_STAGE>
__device__ __forceinline__ void
gemm_splitk_s64_impl(const T *__restrict__ A, const T *__restrict__ B,
                     float *__restrict__ ws, int M, int N, int K, int kchunk) {
  const int k0 = (int)blockIdx.z * kchunk;
  const int len = min(kchunk, K - k0);
  float *wsz = ws + (size_t)blockIdx.z * (size_t)M * (size_t)N;
  if ((int)blockIdx.y * 64 + 64 <= M && (int)blockIdx.x * 64 + 64 <= N)
    gemm_bf16_impl_ex<T, 16, 8, 16, 2, 4, 2, 2, 2, 0, 0, K_STAGE, false,
                      false>(A + k0, B + k0, nullptr, M, N, len, nullptr, 0,
                             nullptr, 0, K, wsz);
  else
    gemm_bf16_impl_ex<T, 16, 8, 16, 2, 4, 2, 2, 2, 0, 0, K_STAGE, false,
                      true>(A + k0, B + k0, nullptr, M, N, len, nullptr, 0,
                            nullptr, 0, K, wsz);
}

template <typename T>
__device__ __forceinline__ void
splitk_reduce_impl(const float *__restrict__ ws, T *__restrict__ C,
                   long long mn, int N, int splits,
                   const T *__restrict__ bias, int has_bias,
                   const T *__restrict__ residual, int has_residual) {
  const long long stride = (long long)gridDim.x * blockDim.x;
  for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < mn;
       i += stride) {
    float v = 0.f;
    for (int s = 0; s < splits; ++s)
      v += ws[(size_t)s * mn + i];
    if (has_bias)
      v += to_float(bias[(int)(i % N)]);
    if (has_residual)
      v += to_float(residual[i]);
    C[i] = from_float<T>(v);
  }
}

}
