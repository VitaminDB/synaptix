__device__ __forceinline__ unsigned int bt_swz128(unsigned int off) {
    return off ^ (((off >> 7) & 7u) << 4);
}

template <int NREG> __device__ __forceinline__ void bt_setmaxnreg_dec() {
    if constexpr (NREG > 0)
        asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"(NREG));
}
template <int NREG> __device__ __forceinline__ void bt_setmaxnreg_inc() {
    if constexpr (NREG > 0)
        asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(NREG));
}

template <typename T>
__device__ __forceinline__ void bt_mma(float *C, const unsigned *A, const unsigned *B);
template <>
__device__ __forceinline__ void bt_mma<__nv_bfloat16>(float *C, const unsigned *A,
                                                      const unsigned *B) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(C[0]), "+f"(C[1]), "+f"(C[2]), "+f"(C[3])
                 : "r"(A[0]), "r"(A[1]), "r"(A[2]), "r"(A[3]), "r"(B[0]), "r"(B[1]));
}
template <>
__device__ __forceinline__ void bt_mma<__half>(float *C, const unsigned *A,
                                               const unsigned *B) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(C[0]), "+f"(C[1]), "+f"(C[2]), "+f"(C[3])
                 : "r"(A[0]), "r"(A[1]), "r"(A[2]), "r"(A[3]), "r"(B[0]), "r"(B[1]));
}

template <typename T> __device__ __forceinline__ unsigned int bt_pack2(float a, float b);
template <> __device__ __forceinline__ unsigned int bt_pack2<__nv_bfloat16>(float a, float b) {
    __nv_bfloat162 v = __float22bfloat162_rn({a, b});
    return *reinterpret_cast<unsigned int *>(&v);
}
template <> __device__ __forceinline__ unsigned int bt_pack2<__half>(float a, float b) {
    __half2 v = __float22half2_rn({a, b});
    return *reinterpret_cast<unsigned int *>(&v);
}

__device__ __host__ constexpr unsigned int bt_cdiv(unsigned int a, unsigned int b) {
    return (a + b - 1u) / b;
}

template <typename T, unsigned int BM, unsigned int BN, unsigned int WM,
          unsigned int WN, unsigned int STAGES, unsigned int PROD_W = 0u,
          int RDEC = 0, int RINC = 0>
__device__ __forceinline__ void bf16_tma_device(
    const void* __restrict__ a_desc,
    const void* __restrict__ b_desc,
    T*          __restrict__ out,
    unsigned int M,
    unsigned int N,
    unsigned int K,
    unsigned int raster_gr)
{
    constexpr unsigned int BKB = 128u;
    constexpr unsigned int KE = 64u;
    constexpr unsigned int THREADS = WM * WN * 32u;
    constexpr unsigned int WARP_M = BM / WM;
    constexpr unsigned int WARP_N = BN / WN;
    constexpr unsigned int MA = WARP_M / 16u;
    constexpr unsigned int NB = WARP_N / 8u;
    constexpr unsigned int A_SZ = BM * BKB;
    constexpr unsigned int B_SZ = BN * BKB;
    constexpr unsigned int STAGE = A_SZ + B_SZ;
    constexpr unsigned int TX = STAGE;
    constexpr unsigned int B_OFF = A_SZ;
    constexpr unsigned int BAR_OFF = STAGES * STAGE;

    extern __shared__ __align__(128) unsigned char smem[];
    unsigned int sbase = (unsigned int)__cvta_generic_to_shared(smem);
    #define BT_MFULL(b)  (sbase + BAR_OFF + (b) * 8u)
    #define BT_MEMPTY(b) (sbase + BAR_OFF + STAGES * 8u + (b) * 8u)

    unsigned int tid  = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31u;
    unsigned int num_kt = K / KE;
    constexpr unsigned int CONS_WARPS = WM * WN;
    bool is_prod = PROD_W != 0u && warp >= CONS_WARPS;

    unsigned int tiles_m = bt_cdiv(M, BM);
    unsigned int bid = blockIdx.x;
    unsigned int sup = bid / (tiles_m * raster_gr);
    unsigned int rem = bid % (tiles_m * raster_gr);
    unsigned int block_m0 = (rem / raster_gr) * BM;
    unsigned int block_n0 = (sup * raster_gr + rem % raster_gr) * BN;

    if (tid == 0) {
        #pragma unroll
        for (unsigned int s = 0; s < STAGES; s++) {
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(BT_MFULL(s)));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n"
                         :: "r"(BT_MEMPTY(s)), "r"(THREADS));
        }
    }
    __syncthreads();

    auto issue_chunk = [&](unsigned int g) {
        unsigned int buf = g % STAGES;
        unsigned int pass = g / STAGES;
        unsigned int fa = BT_MFULL(buf);
        if (pass > 0) {
            unsigned int ph = (pass - 1u) & 1u;
            asm volatile(
              "{\n.reg .pred p;\nBWE_%=:\n"
              "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
              "@!p bra BWE_%=;\n}\n" :: "r"(BT_MEMPTY(buf)), "r"(ph) : "memory");
        }
        unsigned int kb = g * BKB;
        unsigned long long st;
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 %0, [%1], %2;\n"
                     : "=l"(st) : "r"(fa), "r"(TX));
        asm volatile(
          "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes"
          " [%0], [%1, {%2, %3}], [%4];\n"
          :: "r"(sbase + buf * STAGE), "l"((unsigned long long)a_desc),
             "r"(kb), "r"(block_m0), "r"(fa) : "memory");
        asm volatile(
          "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes"
          " [%0], [%1, {%2, %3}], [%4];\n"
          :: "r"(sbase + buf * STAGE + B_OFF), "l"((unsigned long long)b_desc),
             "r"(kb), "r"(block_n0), "r"(fa) : "memory");
    };

    if constexpr (PROD_W != 0u) {
        if (is_prod) {
            bt_setmaxnreg_dec<RDEC>();
            if (warp == CONS_WARPS && lane == 0) {
                for (unsigned int g = 0; g < num_kt; g++)
                    issue_chunk(g);
            }
            return;
        }
        bt_setmaxnreg_inc<RINC>();
    } else {
        if (tid == 0) {
            unsigned int pre = (STAGES - 1u < num_kt) ? STAGES - 1u : num_kt;
            for (unsigned int g = 0; g < pre; g++)
                issue_chunk(g);
        }
    }

    unsigned int wm = warp / WN;
    unsigned int wn = warp % WN;
    unsigned int a_lane = bt_swz128((wm * WARP_M + (lane & 15u)) * BKB + (lane >> 4) * 16u);
    unsigned int b_lane = bt_swz128((wn * WARP_N + (lane & 7u)) * BKB + (lane >> 3) * 16u);

    unsigned int aR[2][MA][2][4];
    unsigned int bR[2][NB][2][2];
    float acc[MA][NB][4];
    #pragma unroll
    for (unsigned int m = 0; m < MA; m++)
        #pragma unroll
        for (unsigned int n = 0; n < NB; n++) {
            acc[m][n][0] = 0.f; acc[m][n][1] = 0.f; acc[m][n][2] = 0.f; acc[m][n][3] = 0.f;
        }

    auto load_pair = [&](unsigned int buf, unsigned int pp,
                         unsigned int (&a)[MA][2][4], unsigned int (&b)[NB][2][2]) {
        unsigned int abase = sbase + buf * STAGE;
        unsigned int bbase = abase + B_OFF;
        #pragma unroll
        for (unsigned int m = 0; m < MA; m++) {
            #pragma unroll
            for (unsigned int d = 0; d < 2; d++) {
                unsigned int kk = pp * 2u + d;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                    : "=r"(a[m][d][0]), "=r"(a[m][d][1]), "=r"(a[m][d][2]), "=r"(a[m][d][3])
                    : "r"((abase + m * (16u * BKB) + a_lane) ^ (kk * 32u)));
            }
        }
        #pragma unroll
        for (unsigned int n = 0; n < NB; n++) {
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                : "=r"(b[n][0][0]), "=r"(b[n][0][1]), "=r"(b[n][1][0]), "=r"(b[n][1][1])
                : "r"((bbase + n * (8u * BKB) + b_lane) ^ (pp * 64u)));
        }
    };
    auto gemm_pair = [&](const unsigned int (&a)[MA][2][4],
                         const unsigned int (&b)[NB][2][2]) {
        #pragma unroll
        for (unsigned int d = 0; d < 2; d++)
            #pragma unroll
            for (unsigned int m = 0; m < MA; m++)
                #pragma unroll
                for (unsigned int n = 0; n < NB; n++)
                    bt_mma<T>(acc[m][n], a[m][d], b[n][d]);
    };

    asm volatile(
      "{\n.reg .pred p;\nBWF0_%=:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
      "@!p bra BWF0_%=;\n}\n" :: "r"(BT_MFULL(0)), "r"(0u) : "memory");
    load_pair(0u, 0u, aR[0], bR[0]);

    unsigned int c = 0;
    for (; c + 1u < num_kt; c++) {
        unsigned int buf  = c % STAGES;
        unsigned int nbuf = (c + 1u) % STAGES;
        unsigned int nph  = ((c + 1u) / STAGES) & 1u;
        load_pair(buf, 1u, aR[1], bR[1]);
        gemm_pair(aR[0], bR[0]);
        unsigned long long st;
        asm volatile("mbarrier.arrive.shared::cta.b64 %0, [%1];\n"
                     : "=l"(st) : "r"(BT_MEMPTY(buf)) : "memory");
        if constexpr (PROD_W == 0u) {
            if (tid == 0) {
                unsigned int g = c + STAGES - 1u;
                if (g < num_kt)
                    issue_chunk(g);
            }
        }
        asm volatile(
          "{\n.reg .pred p;\nBWF_%=:\n"
          "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
          "@!p bra BWF_%=;\n}\n" :: "r"(BT_MFULL(nbuf)), "r"(nph) : "memory");
        load_pair(nbuf, 0u, aR[0], bR[0]);
        gemm_pair(aR[1], bR[1]);
    }
    {
        unsigned int buf = c % STAGES;
        load_pair(buf, 1u, aR[1], bR[1]);
        gemm_pair(aR[0], bR[0]);
        unsigned long long st;
        asm volatile("mbarrier.arrive.shared::cta.b64 %0, [%1];\n"
                     : "=l"(st) : "r"(BT_MEMPTY(buf)) : "memory");
        gemm_pair(aR[1], bR[1]);
    }

    static_assert(BM * BN * 2u <= STAGES * STAGE, "bf16 TMA: эпилог не влезает");
    asm volatile("bar.sync 7, %0;\n" :: "r"(THREADS) : "memory");
    #pragma unroll
    for (unsigned int m = 0; m < MA; m++) {
        unsigned int row = wm * WARP_M + m * 16u + (lane >> 2);
        #pragma unroll
        for (unsigned int n = 0; n < NB; n++) {
            unsigned int col = wn * WARP_N + n * 8u + (lane & 3u) * 2u;
            unsigned int lo = bt_pack2<T>(acc[m][n][0], acc[m][n][1]);
            unsigned int hi = bt_pack2<T>(acc[m][n][2], acc[m][n][3]);
            asm volatile("st.shared.u32 [%0], %1;\n"
                :: "r"(sbase + (row * BN + col) * 2u), "r"(lo));
            asm volatile("st.shared.u32 [%0], %1;\n"
                :: "r"(sbase + ((row + 8u) * BN + col) * 2u), "r"(hi));
        }
    }
    asm volatile("bar.sync 7, %0;\n" :: "r"(THREADS) : "memory");
    constexpr unsigned int EP_CHUNKS = (BM * BN * 2u) / 16u;
    constexpr unsigned int ROW_CHUNKS = (BN * 2u) / 16u;
    for (unsigned int s = tid; s < EP_CHUNKS; s += THREADS) {
        unsigned int row   = s / ROW_CHUNKS;
        if (block_m0 + row >= M)
            continue;
        unsigned int n_off = (s % ROW_CHUNKS) * 8u;
        unsigned int v0, v1, v2, v3;
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n"
            : "=r"(v0), "=r"(v1), "=r"(v2), "=r"(v3) : "r"(sbase + s * 16u));
        T* dst = out + (size_t)(block_m0 + row) * N + block_n0 + n_off;
        asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};\n"
            :: "l"(dst), "r"(v0), "r"(v1), "r"(v2), "r"(v3) : "memory");
    }
    #undef BT_MFULL
    #undef BT_MEMPTY
}

#define BT_ENTRY(T, NAME, BM, BN, WM, WN, STAGES)                              \
  extern "C" __global__ void __launch_bounds__(WM * WN * 32, 1)                \
      NAME(const void *a_desc, const void *b_desc, T *out, unsigned int M,     \
           unsigned int N, unsigned int K, unsigned int raster_gr) {           \
    bf16_tma_device<T, BM, BN, WM, WN, STAGES>(a_desc, b_desc, out, M, N, K,   \
                                               raster_gr);                     \
  }

BT_ENTRY(__nv_bfloat16, gn_bf16_tma_64x64_s3, 64, 64, 2, 2, 3)
BT_ENTRY(__nv_bfloat16, gn_bf16_tma_64x64_s5, 64, 64, 2, 2, 5)
BT_ENTRY(__half, gn_f16_tma_64x64_s3, 64, 64, 2, 2, 3)
BT_ENTRY(__half, gn_f16_tma_64x64_s5, 64, 64, 2, 2, 5)

#define BT_ENTRY_D(T, NAME, BM, BN, WM, WN, STAGES)                            \
  extern "C" __global__ void __launch_bounds__(WM * WN * 32 + 128, 1)          \
      NAME(const void *a_desc, const void *b_desc, T *out, unsigned int M,     \
           unsigned int N, unsigned int K, unsigned int raster_gr) {           \
    bf16_tma_device<T, BM, BN, WM, WN, STAGES, 4u, 24, 240>(                   \
        a_desc, b_desc, out, M, N, K, raster_gr);                              \
  }

BT_ENTRY_D(__nv_bfloat16, gn_bf16_tma_64x64_s3d, 64, 64, 2, 2, 3)
BT_ENTRY_D(__nv_bfloat16, gn_bf16_tma_64x64_s5d, 64, 64, 2, 2, 5)
BT_ENTRY_D(__half, gn_f16_tma_64x64_s3d, 64, 64, 2, 2, 3)
BT_ENTRY_D(__half, gn_f16_tma_64x64_s5d, 64, 64, 2, 2, 5)

BT_ENTRY(__nv_bfloat16, gn_bf16_tma_64x32_s3, 64, 32, 2, 2, 3)
BT_ENTRY(__nv_bfloat16, gn_bf16_tma_64x32_s5, 64, 32, 2, 2, 5)
BT_ENTRY(__half, gn_f16_tma_64x32_s3, 64, 32, 2, 2, 3)
BT_ENTRY(__half, gn_f16_tma_64x32_s5, 64, 32, 2, 2, 5)

BT_ENTRY(__nv_bfloat16, gn_bf16_tma_32x32_s5, 32, 32, 2, 2, 5)
BT_ENTRY(__nv_bfloat16, gn_bf16_tma_32x32_s8, 32, 32, 2, 2, 8)
BT_ENTRY(__half, gn_f16_tma_32x32_s5, 32, 32, 2, 2, 5)
BT_ENTRY(__half, gn_f16_tma_32x32_s8, 32, 32, 2, 2, 8)

BT_ENTRY_D(__nv_bfloat16, gn_bf16_tma_32x32_s5d, 32, 32, 2, 2, 5)
BT_ENTRY_D(__half, gn_f16_tma_32x32_s5d, 32, 32, 2, 2, 5)

BT_ENTRY_D(__nv_bfloat16, gn_bf16_tma_64x128_s3d, 64, 128, 2, 2, 3)
BT_ENTRY_D(__nv_bfloat16, gn_bf16_tma_64x128_s4d, 64, 128, 2, 2, 4)
BT_ENTRY_D(__nv_bfloat16, gn_bf16_tma_128x64_s3d, 128, 64, 2, 2, 3)
BT_ENTRY_D(__nv_bfloat16, gn_bf16_tma_128x64_s4d, 128, 64, 2, 2, 4)
BT_ENTRY_D(__half, gn_f16_tma_64x128_s3d, 64, 128, 2, 2, 3)
BT_ENTRY_D(__half, gn_f16_tma_64x128_s4d, 64, 128, 2, 2, 4)
BT_ENTRY_D(__half, gn_f16_tma_128x64_s3d, 128, 64, 2, 2, 3)
BT_ENTRY_D(__half, gn_f16_tma_128x64_s4d, 128, 64, 2, 2, 4)
#endif
