template <typename T, const int SUB, const bool PARTIAL,
          const bool RASTER = true, const int MMA_TILE_M = 2,
          const int MMA_TILE_N = 4, const int WARP_TILE_M = 2,
          const int WARP_TILE_N = 2, const int NTHREADS = 256,
          const bool L2P = false>
__device__ __forceinline__ void
gemm_bf16_k128_impl(const T *__restrict__ A, const T *__restrict__ B,
                    T *__restrict__ C, int M, int N, int K,
                    const T *__restrict__ bias, int has_bias,
                    const T *__restrict__ residual, int has_residual,
                    int ldk, float *__restrict__ ws) {
  constexpr int MMA_M = 16, MMA_N = 8, MMA_K = 16;
  constexpr int A_PAD = 0, B_PAD = 0;
  constexpr int ST = 2 * SUB;
  static_assert(MMA_TILE_M * MMA_TILE_N * 32 == NTHREADS, "варп-грид = блок");

  const int bx = ((int)RASTER) * blockIdx.z * gridDim.x + blockIdx.x;
  const int by = blockIdx.y;
  const int NUM_K_TILES = div_ceil(K, MMA_K * 2);
  const int T_SUPER = NUM_K_TILES / SUB;
  constexpr int BM = MMA_M * MMA_TILE_M * WARP_TILE_M;
  constexpr int BN = MMA_N * MMA_TILE_N * WARP_TILE_N;
  constexpr int BK = MMA_K;

  extern __shared__ __align__(16) char smem_raw[];
  T *smem = reinterpret_cast<T *>(smem_raw);
  T *s_a = smem;
  T *s_b = smem + ST * BM * (BK + A_PAD) * 2;
  constexpr int s_a_stage_offset = BM * (BK + A_PAD);
  constexpr int s_b_stage_offset = BN * (BK + B_PAD);
  constexpr int s_a_mma_k_store_offset = ST * BM * (BK + A_PAD);
  constexpr int s_b_mma_k_store_offset = ST * BN * (BK + B_PAD);

  const int tid = threadIdx.x;
  const int lane_id = tid % 32;
  const int warp_id = tid / 32;
  const int warp_m = warp_id % MMA_TILE_M;
  const int warp_n = warp_id / MMA_TILE_M;

  constexpr int RPP = NTHREADS / 4;
  static_assert(BM % RPP == 0 && BN % RPP == 0, "g2s: тайл кратен RPP");
  const int lrow = tid / 4;
  const int lchunk = tid % 4;
  const int lk = (lchunk % 2) * 8;
  const int lreg_a_off = (lchunk / 2) * s_a_mma_k_store_offset;
  const int lreg_b_off = (lchunk / 2) * s_b_mma_k_store_offset;
  if constexpr (!PARTIAL) {
    if (by * BM + BM - 1 >= M || bx * BN + BN - 1 >= N)
      return;
  }
  bool a_valid_r[BM / RPP];
#pragma unroll
  for (int p = 0; p < BM / RPP; ++p)
    a_valid_r[p] = by * BM + lrow + p * RPP < M;
  bool b_valid_r[BN / RPP];
#pragma unroll
  for (int p = 0; p < BN / RPP; ++p)
    b_valid_r[p] = bx * BN + lrow + p * RPP < N;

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
    const int gk = ktile * (BK * 2) + lchunk * 8;
#pragma unroll
    for (int p = 0; p < BM / RPP; ++p) {
      int row = lrow + p * RPP;
      unsigned dst =
          (smem_a_base_ptr +
           (lreg_a_off + slot * s_a_stage_offset + row * (BK + A_PAD) +
            swizzle_permuted_j<MMA_K>(row, lk)) *
               sizeof(T));
      load16<PARTIAL>(dst, &A[(size_t)(by * BM + row) * ldk + gk], a_valid_r[p]);
    }
#pragma unroll
    for (int p = 0; p < BN / RPP; ++p) {
      int row = lrow + p * RPP;
      unsigned dst =
          (smem_b_base_ptr +
           (lreg_b_off + slot * s_b_stage_offset + row * (BK + B_PAD) +
            swizzle_permuted_j<MMA_K>(row, lk)) *
               sizeof(T));
      if constexpr (L2P)
        load16_l2<PARTIAL>(dst, &B[(size_t)(bx * BN + row) * ldk + gk],
                           b_valid_r[p]);
      else
        load16<PARTIAL>(dst, &B[(size_t)(bx * BN + row) * ldk + gk],
                        b_valid_r[p]);
    }
  };

  unsigned RA[2][WARP_TILE_M][4];
  unsigned RB[2][WARP_TILE_N][2];
  int reg_store_idx = 0;
  int reg_load_idx = 1;

  auto ldsm_a_h0 = [&](int st) {
#pragma unroll
    for (int i = 0; i < WARP_TILE_M; ++i) {
      int warp_smem_a_m = warp_m * (MMA_M * WARP_TILE_M) + i * MMA_M;
      int lane_smem_a_m = warp_smem_a_m + lane_id % 16;
      int lane_smem_a_k = (lane_id / 16) * 8;
      unsigned ptr =
          (smem_a_base_ptr +
           (st * s_a_stage_offset + lane_smem_a_m * (BK + A_PAD) +
            swizzle_permuted_j<MMA_K>(lane_smem_a_m, lane_smem_a_k)) *
               sizeof(T));
      LDMATRIX_X4(RA[reg_store_idx][i][0], RA[reg_store_idx][i][1],
                  RA[reg_store_idx][i][2], RA[reg_store_idx][i][3], ptr);
    }
  };

  auto ldsm_a_h2 = [&](int st) {
#pragma unroll
    for (int i = 0; i < WARP_TILE_M; ++i) {
      int warp_smem_a_m = warp_m * (MMA_M * WARP_TILE_M) + i * MMA_M;
      int lane_smem_a_m = warp_smem_a_m + lane_id % 16;
      int lane_smem_a_k = (lane_id / 16) * 8;
      unsigned ptr =
          (smem_a_base_ptr + s_a_mma_k_store_offset * sizeof(T) +
           (st * s_a_stage_offset + lane_smem_a_m * (BK + A_PAD) +
            swizzle_permuted_j<MMA_K>(lane_smem_a_m, lane_smem_a_k)) *
               sizeof(T));
      LDMATRIX_X4(RA[reg_store_idx][i][0], RA[reg_store_idx][i][1],
                  RA[reg_store_idx][i][2], RA[reg_store_idx][i][3], ptr);
    }
  };

  auto ldsm_b_x4 = [&](int st) {
#pragma unroll
    for (int j = 0; j < WARP_TILE_N; ++j) {
      int warp_smem_b_n = warp_n * (MMA_N * WARP_TILE_N) + j * MMA_N;
      int lane_smem_b_n = warp_smem_b_n + lane_id % 8;
      int lane_smem_b_k = ((lane_id / 8) % 2) * 8;
      unsigned ptr =
          (smem_b_base_ptr + s_b_mma_k_store_offset * sizeof(T) * (lane_id / 16) +
           (st * s_b_stage_offset + lane_smem_b_n * (BK + B_PAD) +
            swizzle_permuted_j<MMA_K>(lane_smem_b_n, lane_smem_b_k)) *
               sizeof(T));
      LDMATRIX_X4(RB[reg_store_idx][j][0], RB[reg_store_idx][j][1],
                  RB[reg_load_idx][j][0], RB[reg_load_idx][j][1], ptr);
    }
  };

  auto ldsm_b_h0 = [&](int st) {
#pragma unroll
    for (int j = 0; j < WARP_TILE_N; ++j) {
      int warp_smem_b_n = warp_n * (MMA_N * WARP_TILE_N) + j * MMA_N;
      int lane_smem_b_n = warp_smem_b_n + lane_id % 8;
      int lane_smem_b_k = ((lane_id / 8) % 2) * 8;
      unsigned ptr =
          (smem_b_base_ptr +
           (st * s_b_stage_offset + lane_smem_b_n * (BK + B_PAD) +
            swizzle_permuted_j<MMA_K>(lane_smem_b_n, lane_smem_b_k)) *
               sizeof(T));
      LDMATRIX_X2(RB[reg_store_idx][j][0], RB[reg_store_idx][j][1], ptr);
    }
  };

  auto ldsm_b_h2 = [&](int st) {
#pragma unroll
    for (int j = 0; j < WARP_TILE_N; ++j) {
      int warp_smem_b_n = warp_n * (MMA_N * WARP_TILE_N) + j * MMA_N;
      int lane_smem_b_n = warp_smem_b_n + lane_id % 8;
      int lane_smem_b_k = ((lane_id / 8) % 2) * 8;
      unsigned ptr =
          (smem_b_base_ptr + s_b_mma_k_store_offset * sizeof(T) +
           (st * s_b_stage_offset + lane_smem_b_n * (BK + B_PAD) +
            swizzle_permuted_j<MMA_K>(lane_smem_b_n, lane_smem_b_k)) *
               sizeof(T));
      LDMATRIX_X2(RB[reg_load_idx][j][0], RB[reg_load_idx][j][1], ptr);
    }
  };
  auto mma_group = [&]() {
#pragma unroll
    for (int i = 0; i < WARP_TILE_M; ++i)
#pragma unroll
      for (int j = 0; j < WARP_TILE_N; ++j)
        mma_m16n8k16<T>(RC[i][j][0], RC[i][j][1], RC[i][j][2], RC[i][j][3],
                        RA[reg_load_idx][i][0], RA[reg_load_idx][i][1],
                        RA[reg_load_idx][i][2], RA[reg_load_idx][i][3],
                        RB[reg_load_idx][j][0], RB[reg_load_idx][j][1]);
  };

#pragma unroll
  for (int sub = 0; sub < SUB; ++sub)
    g2s_stage(sub, sub);
  CP_ASYNC_COMMIT_GROUP();
  CP_ASYNC_WAIT_GROUP(0);
  __syncthreads();
  ldsm_a_h0(0);
  ldsm_b_x4(0);

  for (int t = 0; t < T_SUPER; ++t) {
    const int slot = (t & 1) * SUB;
    if (t + 1 < T_SUPER) {
      const int nslot = ((t + 1) & 1) * SUB;
#pragma unroll
      for (int sub = 0; sub < SUB; ++sub)
        g2s_stage(nslot + sub, (t + 1) * SUB + sub);
      CP_ASYNC_COMMIT_GROUP();
    }
#pragma unroll
    for (int sub = 0; sub < SUB; ++sub) {
      const int st = slot + sub;
      const bool has_next = sub < SUB - 1;
      reg_store_idx ^= 1;
      reg_load_idx ^= 1;
      ldsm_a_h2(st);
      mma_group();
      reg_store_idx ^= 1;
      reg_load_idx ^= 1;
      if (has_next) {
        ldsm_a_h0(st + 1);
        ldsm_b_h0(st + 1);
      }
      mma_group();
      if (has_next)
        ldsm_b_h2(st + 1);
    }
    if (t + 1 < T_SUPER) {
      CP_ASYNC_WAIT_GROUP(0);
      __syncthreads();
      const int nfirst = ((t + 1) & 1) * SUB;
      ldsm_a_h0(nfirst);
      ldsm_b_x4(nfirst);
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

__device__ __forceinline__ uint4 ldg_l2_256(const void *p) {
  uint4 v;
  asm volatile("ld.global.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}

template <typename T, const int SUB, const bool PARTIAL>
__device__ __forceinline__ void
gemm_bf16_m32g_impl(const T *__restrict__ A, const T *__restrict__ B,
                    T *__restrict__ C, int M, int N, int K,
                    const T *__restrict__ bias, int has_bias,
                    const T *__restrict__ residual, int has_residual) {
  constexpr int MMA_M = 16, MMA_N = 8, MMA_K = 16;
  constexpr int MMA_TILE_M = 2, MMA_TILE_N = 2;
  constexpr int WARP_TILE_M = 1, WARP_TILE_N = 2;
  constexpr int NTHREADS = 128;
  constexpr int ST = 2 * SUB;
  const int bx = (int)(blockIdx.z * gridDim.x + blockIdx.x);
  const int by = blockIdx.y;
  const int NUM_K_TILES = div_ceil(K, MMA_K * 2);
  const int T_SUPER = NUM_K_TILES / SUB;
  constexpr int BM = MMA_M * MMA_TILE_M * WARP_TILE_M;
  constexpr int BN = MMA_N * MMA_TILE_N * WARP_TILE_N;
  constexpr int BK = MMA_K;

  extern __shared__ __align__(16) char smem_raw[];
  T *smem = reinterpret_cast<T *>(smem_raw);
  T *s_a = smem;
  T *s_b = smem + ST * BM * BK * 2;
  constexpr int s_a_stage_offset = BM * BK;
  constexpr int s_b_stage_offset = BN * BK;
  constexpr int s_a_mma_k_store_offset = ST * BM * BK;
  constexpr int s_b_mma_k_store_offset = ST * BN * BK;

  const int tid = threadIdx.x;
  const int lane_id = tid % 32;
  const int warp_id = tid / 32;
  const int warp_m = warp_id % MMA_TILE_M;
  const int warp_n = warp_id / MMA_TILE_M;

  constexpr int RPP = NTHREADS / 4;
  static_assert(BM == RPP && BN == RPP, "m32g: тайл = один проход g-загрузки");
  const int lrow = tid / 4;
  const int lchunk = tid % 4;
  const int lk = (lchunk % 2) * 8;
  const int lreg_a_off = (lchunk / 2) * s_a_mma_k_store_offset;
  const int lreg_b_off = (lchunk / 2) * s_b_mma_k_store_offset;
  if constexpr (!PARTIAL) {
    if (by * BM + BM - 1 >= M || bx * BN + BN - 1 >= N)
      return;
  }
  const bool a_valid = by * BM + lrow < M;
  const bool b_valid = bx * BN + lrow < N;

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

  uint4 ra[SUB], rb[SUB];
  auto ldg_super = [&](int tsuper) {
#pragma unroll
    for (int sub = 0; sub < SUB; ++sub) {
      const int gk = (tsuper * SUB + sub) * (BK * 2) + lchunk * 8;
      if constexpr (PARTIAL) {
        ra[sub] = a_valid ? ldg_l2_256(&A[(size_t)(by * BM + lrow) * K + gk])
                          : uint4{0, 0, 0, 0};
        rb[sub] = b_valid ? ldg_l2_256(&B[(size_t)(bx * BN + lrow) * K + gk])
                          : uint4{0, 0, 0, 0};
      } else {
        ra[sub] = ldg_l2_256(&A[(size_t)(by * BM + lrow) * K + gk]);
        rb[sub] = ldg_l2_256(&B[(size_t)(bx * BN + lrow) * K + gk]);
      }
    }
  };
  auto sts_super = [&](int slot0) {
#pragma unroll
    for (int sub = 0; sub < SUB; ++sub) {
      unsigned da =
          (smem_a_base_ptr +
           (lreg_a_off + (slot0 + sub) * s_a_stage_offset + lrow * BK +
            swizzle_permuted_j<MMA_K>(lrow, lk)) *
               sizeof(T));
      asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};\n" ::"r"(da),
                   "r"(ra[sub].x), "r"(ra[sub].y), "r"(ra[sub].z),
                   "r"(ra[sub].w));
      unsigned db =
          (smem_b_base_ptr +
           (lreg_b_off + (slot0 + sub) * s_b_stage_offset + lrow * BK +
            swizzle_permuted_j<MMA_K>(lrow, lk)) *
               sizeof(T));
      asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};\n" ::"r"(db),
                   "r"(rb[sub].x), "r"(rb[sub].y), "r"(rb[sub].z),
                   "r"(rb[sub].w));
    }
  };

  unsigned RA[2][WARP_TILE_M][4];
  unsigned RB[2][WARP_TILE_N][2];
  int reg_store_idx = 0;
  int reg_load_idx = 1;

  auto ldsm_a_h0 = [&](int st) {
#pragma unroll
    for (int i = 0; i < WARP_TILE_M; ++i) {
      int lane_smem_a_m = warp_m * (MMA_M * WARP_TILE_M) + i * MMA_M + lane_id % 16;
      int lane_smem_a_k = (lane_id / 16) * 8;
      unsigned ptr = (smem_a_base_ptr +
                      (st * s_a_stage_offset + lane_smem_a_m * BK +
                       swizzle_permuted_j<MMA_K>(lane_smem_a_m, lane_smem_a_k)) *
                          sizeof(T));
      LDMATRIX_X4(RA[reg_store_idx][i][0], RA[reg_store_idx][i][1],
                  RA[reg_store_idx][i][2], RA[reg_store_idx][i][3], ptr);
    }
  };
  auto ldsm_a_h2 = [&](int st) {
#pragma unroll
    for (int i = 0; i < WARP_TILE_M; ++i) {
      int lane_smem_a_m = warp_m * (MMA_M * WARP_TILE_M) + i * MMA_M + lane_id % 16;
      int lane_smem_a_k = (lane_id / 16) * 8;
      unsigned ptr = (smem_a_base_ptr + s_a_mma_k_store_offset * sizeof(T) +
                      (st * s_a_stage_offset + lane_smem_a_m * BK +
                       swizzle_permuted_j<MMA_K>(lane_smem_a_m, lane_smem_a_k)) *
                          sizeof(T));
      LDMATRIX_X4(RA[reg_store_idx][i][0], RA[reg_store_idx][i][1],
                  RA[reg_store_idx][i][2], RA[reg_store_idx][i][3], ptr);
    }
  };
  auto ldsm_b_x4 = [&](int st) {
#pragma unroll
    for (int j = 0; j < WARP_TILE_N; ++j) {
      int lane_smem_b_n = warp_n * (MMA_N * WARP_TILE_N) + j * MMA_N + lane_id % 8;
      int lane_smem_b_k = ((lane_id / 8) % 2) * 8;
      unsigned ptr = (smem_b_base_ptr + s_b_mma_k_store_offset * sizeof(T) * (lane_id / 16) +
                      (st * s_b_stage_offset + lane_smem_b_n * BK +
                       swizzle_permuted_j<MMA_K>(lane_smem_b_n, lane_smem_b_k)) *
                          sizeof(T));
      LDMATRIX_X4(RB[reg_store_idx][j][0], RB[reg_store_idx][j][1],
                  RB[reg_load_idx][j][0], RB[reg_load_idx][j][1], ptr);
    }
  };
  auto ldsm_b_h0 = [&](int st) {
#pragma unroll
    for (int j = 0; j < WARP_TILE_N; ++j) {
      int lane_smem_b_n = warp_n * (MMA_N * WARP_TILE_N) + j * MMA_N + lane_id % 8;
      int lane_smem_b_k = ((lane_id / 8) % 2) * 8;
      unsigned ptr = (smem_b_base_ptr +
                      (st * s_b_stage_offset + lane_smem_b_n * BK +
                       swizzle_permuted_j<MMA_K>(lane_smem_b_n, lane_smem_b_k)) *
                          sizeof(T));
      LDMATRIX_X2(RB[reg_store_idx][j][0], RB[reg_store_idx][j][1], ptr);
    }
  };
  auto ldsm_b_h2 = [&](int st) {
#pragma unroll
    for (int j = 0; j < WARP_TILE_N; ++j) {
      int lane_smem_b_n = warp_n * (MMA_N * WARP_TILE_N) + j * MMA_N + lane_id % 8;
      int lane_smem_b_k = ((lane_id / 8) % 2) * 8;
      unsigned ptr = (smem_b_base_ptr + s_b_mma_k_store_offset * sizeof(T) +
                      (st * s_b_stage_offset + lane_smem_b_n * BK +
                       swizzle_permuted_j<MMA_K>(lane_smem_b_n, lane_smem_b_k)) *
                          sizeof(T));
      LDMATRIX_X2(RB[reg_load_idx][j][0], RB[reg_load_idx][j][1], ptr);
    }
  };
  auto mma_group = [&]() {
#pragma unroll
    for (int i = 0; i < WARP_TILE_M; ++i)
#pragma unroll
      for (int j = 0; j < WARP_TILE_N; ++j)
        mma_m16n8k16<T>(RC[i][j][0], RC[i][j][1], RC[i][j][2], RC[i][j][3],
                        RA[reg_load_idx][i][0], RA[reg_load_idx][i][1],
                        RA[reg_load_idx][i][2], RA[reg_load_idx][i][3],
                        RB[reg_load_idx][j][0], RB[reg_load_idx][j][1]);
  };

  ldg_super(0);
  sts_super(0);
  __syncthreads();
  ldsm_a_h0(0);
  ldsm_b_x4(0);

  for (int t = 0; t < T_SUPER; ++t) {
    const int slot = (t & 1) * SUB;
    if (t + 1 < T_SUPER)
      ldg_super(t + 1);
#pragma unroll
    for (int sub = 0; sub < SUB; ++sub) {
      const int st = slot + sub;
      const bool has_next = sub < SUB - 1;
      reg_store_idx ^= 1;
      reg_load_idx ^= 1;
      ldsm_a_h2(st);
      mma_group();
      reg_store_idx ^= 1;
      reg_load_idx ^= 1;
      if (has_next) {
        ldsm_a_h0(st + 1);
        ldsm_b_h0(st + 1);
      }
      mma_group();
      if (has_next)
        ldsm_b_h2(st + 1);
    }
    if (t + 1 < T_SUPER) {
      const int nslot = ((t + 1) & 1) * SUB;
      sts_super(nslot);
      __syncthreads();
      ldsm_a_h0(nslot);
      ldsm_b_x4(nslot);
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
            C[r0] = from_float<T>(v0 + (has_residual ? to_float(residual[r0]) : 0.f));
          if (gmem_n + col + 1 < N)
            C[r0 + 1] = from_float<T>(
                v1 + (has_residual ? to_float(residual[r0 + 1]) : 0.f));
        }
      }
    }
}

#define GEMM_TN_ENTRY_M32G(T, NAME, SUB)                                       \
  extern "C" __global__ void __launch_bounds__(128)                            \
      NAME(const T *A, const T *B, T *C, int M, int N, int K,                  \
           const T *bias, int has_bias, const T *residual, int has_residual) { \
    const int bx_ = (int)(blockIdx.z * gridDim.x + blockIdx.x);                \
    if ((int)blockIdx.y * 32 + 32 <= M && bx_ * 32 + 32 <= N)                  \
      gemm_bf16_m32g_impl<T, SUB, false>(A, B, C, M, N, K, bias, has_bias,     \
                                         residual, has_residual);              \
    else                                                                       \
      gemm_bf16_m32g_impl<T, SUB, true>(A, B, C, M, N, K, bias, has_bias,      \
                                        residual, has_residual);               \
  }

GEMM_TN_ENTRY_M32G(__nv_bfloat16, gemm_bf16_k128m32g, 4)
GEMM_TN_ENTRY_M32G(__half, gemm_f16tn_k128m32g, 4)
