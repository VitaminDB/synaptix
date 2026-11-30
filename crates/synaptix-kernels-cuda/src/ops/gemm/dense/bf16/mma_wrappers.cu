template <typename T, const int SUB, const bool PARTIAL>
__device__ __forceinline__ void
gemm_bf16_m32v_impl(const T *__restrict__ A, const T *__restrict__ B,
                    T *__restrict__ C, int M, int N, int K,
                    const T *__restrict__ bias, int has_bias,
                    const T *__restrict__ residual, int has_residual) {
  constexpr int BM = 32, BN = 32, BKS = 32 * SUB;
  constexpr int PAD = 8;
  constexpr int LDP = BKS + PAD;
  const int bx = (int)(blockIdx.z * gridDim.x + blockIdx.x);
  const int by = blockIdx.y;
  const int T_SUPER = div_ceil(K, BKS);

  extern __shared__ __align__(16) char smem_raw[];
  T *smem = reinterpret_cast<T *>(smem_raw);

  constexpr int SLOT = (BM + BN) * LDP;
  T *s_a = smem;
  T *s_b = smem + BM * LDP;

  const int tid = threadIdx.x;
  const int lane_id = tid % 32;
  const int warp_id = tid / 32;
  const int warp_m = warp_id % 2;
  const int warp_n = warp_id / 2;

  const int lrow = tid / 4;
  const int lchunk = tid % 4;
  if constexpr (!PARTIAL) {
    if (by * BM + BM - 1 >= M || bx * BN + BN - 1 >= N)
      return;
  }
  const bool a_valid = by * BM + lrow < M;
  const bool b_valid = bx * BN + lrow < N;

  float RC[2][4];
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    RC[j][0] = 0.f;
    RC[j][1] = 0.f;
    RC[j][2] = 0.f;
    RC[j][3] = 0.f;
  }

  uint4 ra[SUB], rb[SUB];
  auto ldg_super = [&](int tsuper) {
#pragma unroll
    for (int sub = 0; sub < SUB; ++sub) {
      const int gk = (tsuper * SUB + sub) * 32 + lchunk * 8;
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
  auto sts_super = [&](int slot) {
    T *da = s_a + slot * SLOT + lrow * LDP + lchunk * 8;
    T *db = s_b + slot * SLOT + lrow * LDP + lchunk * 8;
#pragma unroll
    for (int sub = 0; sub < SUB; ++sub) {
      *reinterpret_cast<uint4 *>(da + sub * 32) = ra[sub];
      *reinterpret_cast<uint4 *>(db + sub * 32) = rb[sub];
    }
  };

  const int fa_row = warp_m * 16 + (lane_id >> 2);
  const int f_col = (lane_id & 3) * 2;
  const int fb_row0 = warp_n * 16 + (lane_id >> 2);
  auto compute_slot = [&](int slot) {
    const T *ca = s_a + slot * SLOT;
    const T *cb = s_b + slot * SLOT;
#pragma unroll
    for (int ks = 0; ks < 2 * SUB; ++ks) {
      const int k0 = ks * 16 + f_col;
      unsigned a0 = *reinterpret_cast<const unsigned *>(&ca[fa_row * LDP + k0]);
      unsigned a1 =
          *reinterpret_cast<const unsigned *>(&ca[(fa_row + 8) * LDP + k0]);
      unsigned a2 =
          *reinterpret_cast<const unsigned *>(&ca[fa_row * LDP + k0 + 8]);
      unsigned a3 =
          *reinterpret_cast<const unsigned *>(&ca[(fa_row + 8) * LDP + k0 + 8]);
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        unsigned b0 = *reinterpret_cast<const unsigned *>(
            &cb[(fb_row0 + j * 8) * LDP + k0]);
        unsigned b1 = *reinterpret_cast<const unsigned *>(
            &cb[(fb_row0 + j * 8) * LDP + k0 + 8]);
        mma_m16n8k16<T>(RC[j][0], RC[j][1], RC[j][2], RC[j][3], a0, a1, a2, a3,
                        b0, b1);
      }
    }
  };

  ldg_super(0);
  sts_super(0);
  __syncthreads();

  for (int t = 0; t < T_SUPER; ++t) {
    if (t + 1 < T_SUPER)
      ldg_super(t + 1);
    compute_slot(t & 1);
    if (t + 1 < T_SUPER) {
      sts_super((t + 1) & 1);
      __syncthreads();
    }
  }

#pragma unroll
  for (int j = 0; j < 2; ++j) {
    int gmem_m = by * BM + warp_m * 16;
    int gmem_n = bx * BN + warp_n * 16 + j * 8;
    int row = lane_id / 4;
    int col = (lane_id % 4) * 2;
    float *d = RC[j];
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

#define GEMM_TN_ENTRY_M32V(T, NAME, SUB)                                       \
  extern "C" __global__ void __launch_bounds__(128)                            \
      NAME(const T *A, const T *B, T *C, int M, int N, int K,                  \
           const T *bias, int has_bias, const T *residual, int has_residual) { \
    const int bx_ = (int)(blockIdx.z * gridDim.x + blockIdx.x);                \
    if ((int)blockIdx.y * 32 + 32 <= M && bx_ * 32 + 32 <= N)                  \
      gemm_bf16_m32v_impl<T, SUB, false>(A, B, C, M, N, K, bias, has_bias,     \
                                         residual, has_residual);              \
    else                                                                       \
      gemm_bf16_m32v_impl<T, SUB, true>(A, B, C, M, N, K, bias, has_bias,      \
                                        residual, has_residual);               \
  }

GEMM_TN_ENTRY_M32V(__nv_bfloat16, gemm_bf16_k128m32v, 4)
GEMM_TN_ENTRY_M32V(__half, gemm_f16tn_k128m32v, 4)

#define GEMM_TN_ENTRY(T, NAME, KSTAGE, SWZ, PART)                              \
  extern "C" __global__ void __launch_bounds__(256)                            \
      NAME(const T *A, const T *B, T *C, int M, int N, int K,                  \
           const T *bias, int has_bias, const T *residual, int has_residual) { \
    gemm_bf16_impl<T, 16, 8, 16, 2, 4, 4, 4, 2, 0, 0, KSTAGE, SWZ, PART>(      \
        A, B, C, M, N, K, bias, has_bias, residual, has_residual);            \
  }

#define GEMM_TN_ENTRY_PART_HYB(T, NAME, KSTAGE, MTM, MTN, WTM, WTN, MINB)      \
  extern "C" __global__ void __launch_bounds__(256, MINB)                      \
      NAME(const T *A, const T *B, T *C, int M, int N, int K,                  \
           const T *bias, int has_bias, const T *residual, int has_residual) { \
    constexpr int BM_ = 16 * MTM * WTM;                                        \
    constexpr int BN_ = 8 * MTN * WTN;                                         \
    const int bx_ = (int)(blockIdx.z * gridDim.x + blockIdx.x);                \
    if ((int)blockIdx.y * BM_ + BM_ <= M && bx_ * BN_ + BN_ <= N)              \
      gemm_bf16_impl<T, 16, 8, 16, MTM, MTN, WTM, WTN, 2, 0, 0, KSTAGE, true,  \
                     false>(A, B, C, M, N, K, bias, has_bias, residual,        \
                            has_residual);                                     \
    else                                                                       \
      gemm_bf16_impl<T, 16, 8, 16, MTM, MTN, WTM, WTN, 2, 0, 0, KSTAGE, true,  \
                     true>(A, B, C, M, N, K, bias, has_bias, residual,         \
                           has_residual);                                      \
  }

#define GEMM_TN_ENTRY_MB2(T, NAME, KSTAGE, SWZ, PART)                          \
  extern "C" __global__ void __launch_bounds__(256, 2)                         \
      NAME(const T *A, const T *B, T *C, int M, int N, int K,                  \
           const T *bias, int has_bias, const T *residual, int has_residual) { \
    gemm_bf16_impl<T, 16, 8, 16, 2, 4, 4, 4, 2, 0, 0, KSTAGE, SWZ, PART>(      \
        A, B, C, M, N, K, bias, has_bias, residual, has_residual);            \
  }

GEMM_TN_ENTRY(__nv_bfloat16, gemm_bf16_swz_s5, 5, true, false)
GEMM_TN_ENTRY(__nv_bfloat16, gemm_bf16_swz_s6, 6, true, false)
GEMM_TN_ENTRY(__half, gemm_f16tn_swz_s5, 5, true, false)
GEMM_TN_ENTRY(__half, gemm_f16tn_swz_s6, 6, true, false)
GEMM_TN_ENTRY(__nv_bfloat16, gemm_bf16_swz_s3, 3, true, false)
GEMM_TN_ENTRY(__nv_bfloat16, gemm_bf16_swz_s4, 4, true, false)
GEMM_TN_ENTRY_PART_HYB(__nv_bfloat16, gemm_bf16_part, 3, 2, 4, 4, 4, 1)
GEMM_TN_ENTRY(__half, gemm_f16tn_swz_s3, 3, true, false)
GEMM_TN_ENTRY(__half, gemm_f16tn_swz_s4, 4, true, false)
GEMM_TN_ENTRY_PART_HYB(__half, gemm_f16tn_part, 3, 2, 4, 4, 4, 1)
GEMM_TN_ENTRY_MB2(__nv_bfloat16, gemm_bf16_swz_s2, 2, true, false)
GEMM_TN_ENTRY_PART_HYB(__nv_bfloat16, gemm_bf16_part_s2, 2, 2, 4, 4, 4, 2)
GEMM_TN_ENTRY_MB2(__half, gemm_f16tn_swz_s2, 2, true, false)
GEMM_TN_ENTRY_PART_HYB(__half, gemm_f16tn_part_s2, 2, 2, 4, 4, 4, 2)
GEMM_TN_ENTRY_PART_HYB(__nv_bfloat16, gemm_bf16_part_s6, 6, 2, 4, 4, 4, 1)
GEMM_TN_ENTRY_PART_HYB(__half, gemm_f16tn_part_s6, 6, 2, 4, 4, 4, 1)

#define GEMM_TN_ENTRY_S64(T, NAME, KSTAGE, SWZ, PART)                          \
  extern "C" __global__ void __launch_bounds__(256)                            \
      NAME(const T *A, const T *B, T *C, int M, int N, int K,                  \
           const T *bias, int has_bias, const T *residual, int has_residual) { \
    gemm_bf16_impl<T, 16, 8, 16, 2, 4, 2, 2, 2, 0, 0, KSTAGE, SWZ, PART>(      \
        A, B, C, M, N, K, bias, has_bias, residual, has_residual);            \
  }

GEMM_TN_ENTRY_S64(__nv_bfloat16, gemm_bf16_swz_s64s3, 3, true, false)
GEMM_TN_ENTRY_PART_HYB(__nv_bfloat16, gemm_bf16_part_s64s3, 3, 2, 4, 2, 2, 1)
GEMM_TN_ENTRY_S64(__nv_bfloat16, gemm_bf16_swz_s64s4, 4, true, false)
GEMM_TN_ENTRY_PART_HYB(__nv_bfloat16, gemm_bf16_part_s64s4, 4, 2, 4, 2, 2, 1)
GEMM_TN_ENTRY_S64(__half, gemm_f16tn_swz_s64s3, 3, true, false)
GEMM_TN_ENTRY_PART_HYB(__half, gemm_f16tn_part_s64s3, 3, 2, 4, 2, 2, 1)
GEMM_TN_ENTRY_S64(__half, gemm_f16tn_swz_s64s4, 4, true, false)
GEMM_TN_ENTRY_PART_HYB(__half, gemm_f16tn_part_s64s4, 4, 2, 4, 2, 2, 1)

#define GEMM_TN_ENTRY_K128(T, NAME, SUB)                                       \
  extern "C" __global__ void __launch_bounds__(256)                            \
      NAME(const T *A, const T *B, T *C, int M, int N, int K,                  \
           const T *bias, int has_bias, const T *residual, int has_residual) { \
    const int bx_ = (int)(blockIdx.z * gridDim.x + blockIdx.x);                \
    if ((int)blockIdx.y * 64 + 64 <= M && bx_ * 64 + 64 <= N)                  \
      gemm_bf16_k128_impl<T, SUB, false>(A, B, C, M, N, K, bias, has_bias,     \
                                         residual, has_residual, K, nullptr);  \
    else                                                                       \
      gemm_bf16_k128_impl<T, SUB, true>(A, B, C, M, N, K, bias, has_bias,      \
                                        residual, has_residual, K, nullptr);   \
  }

GEMM_TN_ENTRY_K128(__nv_bfloat16, gemm_bf16_k128, 4)
GEMM_TN_ENTRY_K128(__half, gemm_f16tn_k128, 4)
GEMM_TN_ENTRY_K128(__nv_bfloat16, gemm_bf16_k64, 2)
GEMM_TN_ENTRY_K128(__half, gemm_f16tn_k64, 2)

#define GEMM_TN_ENTRY_K128W(T, NAME, SUB)                                      \
  extern "C" __global__ void __launch_bounds__(128)                            \
      NAME(const T *A, const T *B, T *C, int M, int N, int K,                  \
           const T *bias, int has_bias, const T *residual, int has_residual) { \
    const int bx_ = (int)(blockIdx.z * gridDim.x + blockIdx.x);                \
    if ((int)blockIdx.y * 64 + 64 <= M && bx_ * 64 + 64 <= N)                  \
      gemm_bf16_k128_impl<T, SUB, false, true, 2, 2, 2, 4, 128>(               \
          A, B, C, M, N, K, bias, has_bias, residual, has_residual, K,         \
          nullptr);                                                            \
    else                                                                       \
      gemm_bf16_k128_impl<T, SUB, true, true, 2, 2, 2, 4, 128>(                \
          A, B, C, M, N, K, bias, has_bias, residual, has_residual, K,         \
          nullptr);                                                            \
  }

GEMM_TN_ENTRY_K128W(__nv_bfloat16, gemm_bf16_k128w, 4)
GEMM_TN_ENTRY_K128W(__half, gemm_f16tn_k128w, 4)
GEMM_TN_ENTRY_K128W(__nv_bfloat16, gemm_bf16_k64w, 2)
GEMM_TN_ENTRY_K128W(__half, gemm_f16tn_k64w, 2)

#define GEMM_TN_ENTRY_K128N32(T, NAME, SUB)                                    \
  extern "C" __global__ void __launch_bounds__(128)                            \
      NAME(const T *A, const T *B, T *C, int M, int N, int K,                  \
           const T *bias, int has_bias, const T *residual, int has_residual) { \
    const int bx_ = (int)(blockIdx.z * gridDim.x + blockIdx.x);                \
    if ((int)blockIdx.y * 64 + 64 <= M && bx_ * 32 + 32 <= N)                  \
      gemm_bf16_k128_impl<T, SUB, false, true, 2, 2, 2, 2, 128>(               \
          A, B, C, M, N, K, bias, has_bias, residual, has_residual, K,         \
          nullptr);                                                            \
    else                                                                       \
      gemm_bf16_k128_impl<T, SUB, true, true, 2, 2, 2, 2, 128>(                \
          A, B, C, M, N, K, bias, has_bias, residual, has_residual, K,         \
          nullptr);                                                            \
  }

GEMM_TN_ENTRY_K128N32(__nv_bfloat16, gemm_bf16_k128n32, 4)
GEMM_TN_ENTRY_K128N32(__half, gemm_f16tn_k128n32, 4)
GEMM_TN_ENTRY_K128N32(__nv_bfloat16, gemm_bf16_k64n32, 2)
GEMM_TN_ENTRY_K128N32(__half, gemm_f16tn_k64n32, 2)

#define GEMM_TN_ENTRY_KTILE(T, NAME, SUB, MTM, MTN, WTM, WTN, THR)             \
  extern "C" __global__ void __launch_bounds__(THR)                            \
      NAME(const T *A, const T *B, T *C, int M, int N, int K,                  \
           const T *bias, int has_bias, const T *residual, int has_residual) { \
    constexpr int BM_ = 16 * MTM * WTM;                                        \
    constexpr int BN_ = 8 * MTN * WTN;                                         \
    const int bx_ = (int)(blockIdx.z * gridDim.x + blockIdx.x);                \
    if ((int)blockIdx.y * BM_ + BM_ <= M && bx_ * BN_ + BN_ <= N)              \
      gemm_bf16_k128_impl<T, SUB, false, true, MTM, MTN, WTM, WTN, THR>(       \
          A, B, C, M, N, K, bias, has_bias, residual, has_residual, K,         \
          nullptr);                                                            \
    else                                                                       \
      gemm_bf16_k128_impl<T, SUB, true, true, MTM, MTN, WTM, WTN, THR>(        \
          A, B, C, M, N, K, bias, has_bias, residual, has_residual, K,         \
          nullptr);                                                            \
  }

GEMM_TN_ENTRY_KTILE(__nv_bfloat16, gemm_bf16_k128m32, 4, 2, 2, 1, 2, 128)
GEMM_TN_ENTRY_KTILE(__half, gemm_f16tn_k128m32, 4, 2, 2, 1, 2, 128)
GEMM_TN_ENTRY_KTILE(__nv_bfloat16, gemm_bf16_k64m32, 2, 2, 2, 1, 2, 128)
GEMM_TN_ENTRY_KTILE(__half, gemm_f16tn_k64m32, 2, 2, 2, 1, 2, 128)
GEMM_TN_ENTRY_KTILE(__nv_bfloat16, gemm_bf16_k256n32, 8, 2, 2, 2, 2, 128)
GEMM_TN_ENTRY_KTILE(__half, gemm_f16tn_k256n32, 8, 2, 2, 2, 2, 128)

#define GEMM_TN_ENTRY_KTILE_L2(T, NAME, SUB, MTM, MTN, WTM, WTN, THR)          \
  extern "C" __global__ void __launch_bounds__(THR)                            \
      NAME(const T *A, const T *B, T *C, int M, int N, int K,                  \
           const T *bias, int has_bias, const T *residual, int has_residual) { \
    constexpr int BM_ = 16 * MTM * WTM;                                        \
    constexpr int BN_ = 8 * MTN * WTN;                                         \
    const int bx_ = (int)(blockIdx.z * gridDim.x + blockIdx.x);                \
    if ((int)blockIdx.y * BM_ + BM_ <= M && bx_ * BN_ + BN_ <= N)              \
      gemm_bf16_k128_impl<T, SUB, false, true, MTM, MTN, WTM, WTN, THR, true>( \
          A, B, C, M, N, K, bias, has_bias, residual, has_residual, K,         \
          nullptr);                                                            \
    else                                                                       \
      gemm_bf16_k128_impl<T, SUB, true, true, MTM, MTN, WTM, WTN, THR, true>(  \
          A, B, C, M, N, K, bias, has_bias, residual, has_residual, K,         \
          nullptr);                                                            \
  }

GEMM_TN_ENTRY_KTILE_L2(__nv_bfloat16, gemm_bf16_k128m32l2, 4, 2, 2, 1, 2, 128)
GEMM_TN_ENTRY_KTILE_L2(__half, gemm_f16tn_k128m32l2, 4, 2, 2, 1, 2, 128)
GEMM_TN_ENTRY_KTILE_L2(__nv_bfloat16, gemm_bf16_k256m32l2, 8, 2, 2, 1, 2, 128)
GEMM_TN_ENTRY_KTILE_L2(__half, gemm_f16tn_k256m32l2, 8, 2, 2, 1, 2, 128)
GEMM_TN_ENTRY_KTILE_L2(__nv_bfloat16, gemm_bf16_k64m32l2, 2, 2, 2, 1, 2, 128)
GEMM_TN_ENTRY_KTILE_L2(__half, gemm_f16tn_k64m32l2, 2, 2, 2, 1, 2, 128)

GEMM_TN_ENTRY_KTILE_L2(__nv_bfloat16, gemm_bf16_k128m32w, 4, 2, 1, 1, 4, 64)
GEMM_TN_ENTRY_KTILE_L2(__half, gemm_f16tn_k128m32w, 4, 2, 1, 1, 4, 64)

#define GEMM_TN_ENTRY_K128_SPLITK(T, NAME, SUB)                                \
  extern "C" __global__ void __launch_bounds__(256)                            \
      NAME(const T *A, const T *B, float *ws, int M, int N, int K,             \
           int kchunk) {                                                       \
    const int k0 = (int)blockIdx.z * kchunk;                                   \
    const int len = min(kchunk, K - k0);                                       \
    float *wsz = ws + (size_t)blockIdx.z * (size_t)M * (size_t)N;              \
    if ((int)blockIdx.y * 64 + 64 <= M && (int)blockIdx.x * 64 + 64 <= N)      \
      gemm_bf16_k128_impl<T, SUB, false, false>(A + k0, B + k0, nullptr, M, N, \
                                                len, nullptr, 0, nullptr, 0,   \
                                                K, wsz);                       \
    else                                                                       \
      gemm_bf16_k128_impl<T, SUB, true, false>(A + k0, B + k0, nullptr, M, N,  \
                                               len, nullptr, 0, nullptr, 0,    \
                                               K, wsz);                        \
  }

GEMM_TN_ENTRY_K128_SPLITK(__nv_bfloat16, gemm_bf16_splitk_k128, 4)
GEMM_TN_ENTRY_K128_SPLITK(__half, gemm_f16tn_splitk_k128, 4)

#define GEMM_TN_ENTRY_KTILE_SPLITK(T, NAME, SUB, MTM, MTN, WTM, WTN, THR)      \
  extern "C" __global__ void __launch_bounds__(THR)                            \
      NAME(const T *A, const T *B, float *ws, int M, int N, int K,             \
           int kchunk) {                                                       \
    constexpr int BM_ = 16 * MTM * WTM;                                        \
    constexpr int BN_ = 8 * MTN * WTN;                                         \
    const int k0 = (int)blockIdx.z * kchunk;                                   \
    const int len = min(kchunk, K - k0);                                       \
    float *wsz = ws + (size_t)blockIdx.z * (size_t)M * (size_t)N;              \
    if ((int)blockIdx.y * BM_ + BM_ <= M && (int)blockIdx.x * BN_ + BN_ <= N)  \
      gemm_bf16_k128_impl<T, SUB, false, false, MTM, MTN, WTM, WTN, THR>(      \
          A + k0, B + k0, nullptr, M, N, len, nullptr, 0, nullptr, 0, K, wsz); \
    else                                                                       \
      gemm_bf16_k128_impl<T, SUB, true, false, MTM, MTN, WTM, WTN, THR>(       \
          A + k0, B + k0, nullptr, M, N, len, nullptr, 0, nullptr, 0, K, wsz); \
  }

GEMM_TN_ENTRY_KTILE_SPLITK(__nv_bfloat16, gemm_bf16_splitk_k128m32, 4, 2, 2, 1, 2, 128)
GEMM_TN_ENTRY_KTILE_SPLITK(__half, gemm_f16tn_splitk_k128m32, 4, 2, 2, 1, 2, 128)

#define GEMM_TN_ENTRY_SPLITK(T, NAME, KSTAGE)                                  \
  extern "C" __global__ void __launch_bounds__(256)                            \
      NAME(const T *A, const T *B, float *ws, int M, int N, int K,             \
           int kchunk) {                                                       \
    gemm_splitk_s64_impl<T, KSTAGE>(A, B, ws, M, N, K, kchunk);                \
  }

#define GEMM_TN_ENTRY_SPLITK_REDUCE(T, NAME)                                   \
  extern "C" __global__ void __launch_bounds__(256)                            \
      NAME(const float *ws, T *C, long long mn, int N, int splits,             \
           const T *bias, int has_bias, const T *residual,                     \
           int has_residual) {                                                 \
    splitk_reduce_impl<T>(ws, C, mn, N, splits, bias, has_bias, residual,      \
                          has_residual);                                       \
  }

GEMM_TN_ENTRY_S64(__nv_bfloat16, gemm_bf16_swz_s64s8, 8, true, false)
GEMM_TN_ENTRY_PART_HYB(__nv_bfloat16, gemm_bf16_part_s64s8, 8, 2, 4, 2, 2, 1)
GEMM_TN_ENTRY_S64(__half, gemm_f16tn_swz_s64s8, 8, true, false)
GEMM_TN_ENTRY_PART_HYB(__half, gemm_f16tn_part_s64s8, 8, 2, 4, 2, 2, 1)

GEMM_TN_ENTRY_S64(__nv_bfloat16, gemm_bf16_swz_s64s6, 6, true, false)
GEMM_TN_ENTRY_PART_HYB(__nv_bfloat16, gemm_bf16_part_s64s6, 6, 2, 4, 2, 2, 1)
GEMM_TN_ENTRY_S64(__half, gemm_f16tn_swz_s64s6, 6, true, false)
GEMM_TN_ENTRY_PART_HYB(__half, gemm_f16tn_part_s64s6, 6, 2, 4, 2, 2, 1)

#define GEMM_TN_ENTRY_SPLITK_CFG(T, NAME, KSTAGE, MTM, MTN, WTM, WTN)          \
  extern "C" __global__ void __launch_bounds__(256)                            \
      NAME(const T *A, const T *B, float *ws, int M, int N, int K,             \
           int kchunk) {                                                       \
    constexpr int BM_ = 16 * MTM * WTM;                                        \
    constexpr int BN_ = 8 * MTN * WTN;                                         \
    const int k0 = (int)blockIdx.z * kchunk;                                   \
    const int len = min(kchunk, K - k0);                                       \
    float *wsz = ws + (size_t)blockIdx.z * (size_t)M * (size_t)N;              \
    if ((int)blockIdx.y * BM_ + BM_ <= M && (int)blockIdx.x * BN_ + BN_ <= N)  \
      gemm_bf16_impl_ex<T, 16, 8, 16, MTM, MTN, WTM, WTN, 2, 0, 0, KSTAGE,     \
                        false, false>(A + k0, B + k0, nullptr, M, N, len,      \
                                      nullptr, 0, nullptr, 0, K, wsz);         \
    else                                                                       \
      gemm_bf16_impl_ex<T, 16, 8, 16, MTM, MTN, WTM, WTN, 2, 0, 0, KSTAGE,     \
                        false, true>(A + k0, B + k0, nullptr, M, N, len,       \
                                     nullptr, 0, nullptr, 0, K, wsz);          \
  }

GEMM_TN_ENTRY_SPLITK_CFG(__nv_bfloat16, gemm_bf16_splitk_b256s3, 3, 4, 2, 4, 8)
GEMM_TN_ENTRY_SPLITK_CFG(__half, gemm_f16tn_splitk_b256s3, 3, 4, 2, 4, 8)

GEMM_TN_ENTRY_SPLITK(__nv_bfloat16, gemm_bf16_splitk_s64s3, 3)
GEMM_TN_ENTRY_SPLITK(__half, gemm_f16tn_splitk_s64s3, 3)
GEMM_TN_ENTRY_SPLITK(__nv_bfloat16, gemm_bf16_splitk_s64s6, 6)
GEMM_TN_ENTRY_SPLITK(__half, gemm_f16tn_splitk_s64s6, 6)
GEMM_TN_ENTRY_SPLITK(__nv_bfloat16, gemm_bf16_splitk_s64s8, 8)
GEMM_TN_ENTRY_SPLITK(__half, gemm_f16tn_splitk_s64s8, 8)
GEMM_TN_ENTRY_SPLITK_REDUCE(__nv_bfloat16, gemm_bf16_splitk_reduce)
GEMM_TN_ENTRY_SPLITK_REDUCE(__half, gemm_f16tn_splitk_reduce)

#define GEMM_TN_ENTRY_B256(T, NAME, KSTAGE, SWZ, PART)                         \
  extern "C" __global__ void __launch_bounds__(256)                            \
      NAME(const T *A, const T *B, T *C, int M, int N, int K,                  \
           const T *bias, int has_bias, const T *residual, int has_residual) { \
    gemm_bf16_impl<T, 16, 8, 16, 4, 2, 4, 8, 2, 0, 0, KSTAGE, SWZ, PART>(      \
        A, B, C, M, N, K, bias, has_bias, residual, has_residual);            \
  }

#define GEMM_TN_ENTRY_B256T(T, NAME, KSTAGE, SWZ, PART)                        \
  extern "C" __global__ void __launch_bounds__(256)                            \
      NAME(const T *A, const T *B, T *C, int M, int N, int K,                  \
           const T *bias, int has_bias, const T *residual, int has_residual) { \
    gemm_bf16_impl<T, 16, 8, 16, 2, 4, 4, 8, 2, 0, 0, KSTAGE, SWZ, PART>(      \
        A, B, C, M, N, K, bias, has_bias, residual, has_residual);            \
  }

GEMM_TN_ENTRY_B256T(__nv_bfloat16, gemm_bf16_swz_b256ts3, 3, true, false)
GEMM_TN_ENTRY_PART_HYB(__nv_bfloat16, gemm_bf16_part_b256ts3, 3, 2, 4, 4, 8, 1)
GEMM_TN_ENTRY_B256T(__nv_bfloat16, gemm_bf16_swz_b256ts4, 4, true, false)
GEMM_TN_ENTRY_PART_HYB(__nv_bfloat16, gemm_bf16_part_b256ts4, 4, 2, 4, 4, 8, 1)
GEMM_TN_ENTRY_B256T(__half, gemm_f16tn_swz_b256ts3, 3, true, false)
GEMM_TN_ENTRY_PART_HYB(__half, gemm_f16tn_part_b256ts3, 3, 2, 4, 4, 8, 1)
GEMM_TN_ENTRY_B256T(__half, gemm_f16tn_swz_b256ts4, 4, true, false)
GEMM_TN_ENTRY_PART_HYB(__half, gemm_f16tn_part_b256ts4, 4, 2, 4, 4, 8, 1)

GEMM_TN_ENTRY_B256(__nv_bfloat16, gemm_bf16_swz_b256s3, 3, true, false)
GEMM_TN_ENTRY_PART_HYB(__nv_bfloat16, gemm_bf16_part_b256s3, 3, 4, 2, 4, 8, 1)
GEMM_TN_ENTRY_B256(__nv_bfloat16, gemm_bf16_swz_b256s4, 4, true, false)
GEMM_TN_ENTRY_PART_HYB(__nv_bfloat16, gemm_bf16_part_b256s4, 4, 4, 2, 4, 8, 1)
GEMM_TN_ENTRY_B256(__half, gemm_f16tn_swz_b256s3, 3, true, false)
GEMM_TN_ENTRY_PART_HYB(__half, gemm_f16tn_part_b256s3, 3, 4, 2, 4, 8, 1)
GEMM_TN_ENTRY_B256(__half, gemm_f16tn_swz_b256s4, 4, true, false)
GEMM_TN_ENTRY_PART_HYB(__half, gemm_f16tn_part_b256s4, 4, 4, 2, 4, 8, 1)

#if SYN_ARCH_A && SYN_CC >= 90
