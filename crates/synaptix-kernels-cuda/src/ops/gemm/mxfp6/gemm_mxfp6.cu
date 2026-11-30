#include <cuda_fp16.h>
#include <cuda_fp8.h>

#ifdef SYN_OUT_BF16
#include <cuda_bf16.h>
typedef __nv_bfloat16 syn_out_t;
typedef __nv_bfloat162 syn_out2_t;
__device__ __forceinline__ syn_out_t syn_to_out(float v) { return __float2bfloat16(v); }
__device__ __forceinline__ syn_out2_t syn_to_out2(float2 v) { return __float22bfloat162_rn(v); }
#else
typedef __half syn_out_t;
typedef __half2 syn_out2_t;
__device__ __forceinline__ syn_out_t syn_to_out(float v) { return __float2half(v); }
__device__ __forceinline__ syn_out2_t syn_to_out2(float2 v) { return __float22half2_rn(v); }
#endif

constexpr int WARP_SIZE = 32;
constexpr int MMA_M = 16, MMA_N = 8, MMA_K = 32;
__device__ __host__ constexpr int cdiv(int a, int b) { return (a + b - 1) / b; }

template <int STRIDE> __device__ __forceinline__ int swizzle(int row, int col) {
    if constexpr (STRIDE > 16) col ^= (row % 8) / (128 / STRIDE > 1 ? 128 / STRIDE : 1);
    return row * STRIDE + col * 16;
}

__device__ __forceinline__ void ldmatrix_x4(int *r, int addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}

__device__ __forceinline__ void mma_mxfp6(
    int A[4], int B[2], float C[4],
    int SFA, short bidA, short tidA,
    int SFB, short bidB, short tidB) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.f32.e4m3.e3m2.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};"
        : "+f"(C[0]), "+f"(C[1]), "+f"(C[2]), "+f"(C[3])
        : "r"(A[0]), "r"(A[1]), "r"(A[2]), "r"(A[3]),
          "r"(B[0]), "r"(B[1]),
          "r"(SFA), "h"(bidA), "h"(tidA),
          "r"(SFB), "h"(bidB), "h"(tidB));
}

__device__ __forceinline__ unsigned int unpack4_e3m2_perm(unsigned int lo32, unsigned int sel, unsigned int hi8) {
    unsigned int t0 = __byte_perm(lo32, 0u, sel);
    unsigned int lo_w = (t0 & 0x000F000Fu) | ((t0 >> 4) & 0x0F000F00u);
    unsigned int he = hi8 & 0x33u;
    unsigned int ho = hi8 & 0xCCu;
    unsigned int hi_w = ((he * 0x00010010u) & 0x00300030u)
                      | ((ho * 0x00400400u) & 0x30003000u);
    return lo_w | hi_w;
}

__device__ __forceinline__ unsigned int unpack4_e3m2(unsigned int lo16, unsigned int hi8) {
    return unpack4_e3m2_perm(lo16, 0x1100u, hi8);
}

template <int BM, int BK, int TB_SIZE>
__device__ __forceinline__ void load_a_tile(
    int dst, const unsigned char *A_base, int off_m, int k0, int M, int K, int tid) {
    constexpr int ne = 16;
    constexpr int total_chunks = (BM * BK) / ne;
    constexpr int iters = total_chunks / TB_SIZE;
    #pragma unroll
    for (int i = 0; i < iters; i++) {
        int chunk = i * TB_SIZE + tid;
        int row = chunk / (BK / ne);
        int col16 = chunk % (BK / ne);
        int col = col16 * ne;
        int g_row = off_m + row;
        int g_col = k0 + col;
        int da = dst + swizzle<BK>(row, col16);
        int in_b = (g_row < M && g_col < K) ? ne : 0;
        const unsigned char *sa = in_b ? (A_base + (size_t)g_row * (size_t)K + (size_t)g_col) : A_base;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                     :: "r"(da), "l"(sa), "r"(in_b));
    }
}

template <int BN, int BK, int TB_SIZE>
__device__ __forceinline__ void load_b_mxfp6_tile(
    int dst, const unsigned char *B_base, int off_n, int k0, int N, int K, int tid) {
    constexpr int ne = 16;
    constexpr int total_chunks = (BN * BK) / ne;
    constexpr int iters = total_chunks / TB_SIZE;
    const size_t b_row_stride = (size_t)(K >> 5) * 24ull;
    #pragma unroll
    for (int i = 0; i < iters; i++) {
        int chunk = i * TB_SIZE + tid;
        int row = chunk >> 3;
        int col16 = chunk & 7;
        int blk_k = col16 >> 1;
        int sub = col16 & 1;
        int g_row = off_n + row;
        int g_k = k0 + (blk_k << 5);
        unsigned int w0 = 0u, w1 = 0u, w2 = 0u, w3 = 0u;
        if (g_row < N && g_k < K) {
            const unsigned char *bp = B_base + (size_t)g_row * b_row_stride + (size_t)(g_k >> 5) * 24ull;
            uint2 lo8 = *reinterpret_cast<const uint2 *>(bp + sub * 8);
            unsigned int hi4 = *reinterpret_cast<const unsigned int *>(bp + 16 + sub * 4);
            w0 = unpack4_e3m2(lo8.x & 0xFFFFu, hi4 & 0xFFu);
            w1 = unpack4_e3m2(lo8.x >> 16, (hi4 >> 8) & 0xFFu);
            w2 = unpack4_e3m2(lo8.y & 0xFFFFu, (hi4 >> 16) & 0xFFu);
            w3 = unpack4_e3m2(lo8.y >> 16, hi4 >> 24);
        }
        int da = dst + swizzle<BK>(row, col16);
        asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};"
                     :: "r"(da), "r"(w0), "r"(w1), "r"(w2), "r"(w3));
    }
}

__device__ __forceinline__ unsigned int load_sf4(
    const unsigned char *sf_base, int g_row, int sf_k0, int max_rows, int sf_stride) {
    if (g_row >= max_rows || sf_k0 >= sf_stride) return 0u;
    const unsigned char *p = sf_base + (size_t)g_row * (size_t)sf_stride + (size_t)sf_k0;
    if ((sf_stride & 3) == 0) {
        return *reinterpret_cast<const unsigned int *>(p);
    }
    unsigned int v = (unsigned int)p[0];
    if (sf_k0 + 1 < sf_stride) v |= ((unsigned int)p[1]) << 8;
    if (sf_k0 + 2 < sf_stride) v |= ((unsigned int)p[2]) << 16;
    if (sf_k0 + 3 < sf_stride) v |= ((unsigned int)p[3]) << 24;
    return v;
}

template <int BM, int BN, int BK, int NWM, int NWN, int NSTAGES>
__device__ void mxfp6_gemm_device(
    const unsigned char *__restrict__ A_ptr,
    const unsigned char *__restrict__ B_ptr,
    const unsigned char *__restrict__ SFA_ptr,
    const unsigned char *__restrict__ SFB_ptr,
    syn_out_t *__restrict__ C_ptr,
    int M, int N, int K) {
    constexpr int TB = NWM * NWN * WARP_SIZE;
    constexpr int WARP_M = BM / NWM;
    constexpr int WARP_N = BN / NWN;
    const int tiles_n = cdiv(N, BN);
    const int bid = blockIdx.x;
    const int bid_m = bid / tiles_n;
    const int bid_n = bid % tiles_n;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp_id / NWN;
    const int wn = warp_id % NWN;
    const int off_m = bid_m * BM;
    const int off_n = bid_n * BN;
    const int sf_stride = K >> 5;

    extern __shared__ char smem_ptr[];
    const int A_smem = __cvta_generic_to_shared(smem_ptr);
    const int B_smem = A_smem + BM * BK;
    const int SFA_smem = B_smem + BN * BK;
    const int SFB_smem = SFA_smem + BM * 4;
    constexpr int STAGE_SIZE = (BM + BN) * (BK + 4);

    const int A_addr = A_smem + swizzle<BK>(wm * WARP_M + (lane % 16), lane / 16);
    const int B_addr = B_smem + swizzle<BK>(wn * WARP_N + (lane % 8), lane / 8);
    const int SFA_addr = SFA_smem + (wm * WARP_M + (lane % 4) * 8 + (lane / 4)) * 4;
    const int SFB_addr = SFB_smem + (wn * WARP_N + (lane % 4) * 8 + (lane / 4)) * 4;

    int A_rmem[WARP_M / MMA_M][4];
    int B_rmem[WARP_N / MMA_N][2][2];
    int SFA_rmem[WARP_M / 32];
    int SFB_rmem[WARP_N / 32];
    float acc[WARP_M / MMA_M][WARP_N / MMA_N][4] = {};

    auto load_stage = [&](int s, int kt) {
        const int k0 = kt * BK;
        const int sf_k0 = kt * 4;
        const int base = s * STAGE_SIZE;
        load_a_tile<BM, BK, TB>(A_smem + base, A_ptr, off_m, k0, M, K, tid);
        asm volatile("cp.async.commit_group;");
        load_b_mxfp6_tile<BN, BK, TB>(B_smem + base, B_ptr, off_n, k0, N, K, tid);
        if (tid < BM) {
            unsigned int v = load_sf4(SFA_ptr, off_m + tid, sf_k0, M, sf_stride);
            asm volatile("st.shared.u32 [%0], %1;" :: "r"(SFA_smem + base + tid * 4), "r"(v));
        }
        if (tid >= 128 && (tid - 128) < BN) {
            int r = tid - 128;
            unsigned int v = load_sf4(SFB_ptr, off_n + r, sf_k0, N, sf_stride);
            asm volatile("st.shared.u32 [%0], %1;" :: "r"(SFB_smem + base + r * 4), "r"(v));
        }
    };

    auto compute_stage = [&](int s) {
        const int base = s * STAGE_SIZE;
        #pragma unroll
        for (int r = 0; r < WARP_M / 32; r++) {
            asm volatile("ld.shared.u32 %0, [%1];"
                         : "=r"(SFA_rmem[r])
                         : "r"(SFA_addr + base + r * 32 * 4));
        }
        #pragma unroll
        for (int r = 0; r < WARP_N / 32; r++) {
            asm volatile("ld.shared.u32 %0, [%1];"
                         : "=r"(SFB_rmem[r])
                         : "r"(SFB_addr + base + r * 32 * 4));
        }
        #pragma unroll
        for (int kp = 0; kp < BK / MMA_K; kp += 2) {
            #pragma unroll
            for (int n = 0; n < WARP_N / MMA_N; n++) {
                ldmatrix_x4(B_rmem[n][0], (B_addr + base + n * MMA_N * BK) ^ (kp * 32));
            }
            #pragma unroll
            for (int d = 0; d < 2; d++) {
                int k = kp + d;
                #pragma unroll
                for (int m = 0; m < WARP_M / MMA_M; m++) {
                    ldmatrix_x4(A_rmem[m], (A_addr + base + m * MMA_M * BK) ^ (k * 32));
                }
                #pragma unroll
                for (int m = 0; m < WARP_M / MMA_M; m++) {
                    #pragma unroll
                    for (int n = 0; n < WARP_N / MMA_N; n++) {
                        mma_mxfp6(
                            A_rmem[m], B_rmem[n][d], acc[m][n],
                            SFA_rmem[m / 2], (short)k, (short)(m & 1),
                            SFB_rmem[n / 4], (short)k, (short)(n & 3));
                    }
                }
            }
        }
    };

    const int nk = cdiv(K, BK);
    const int pre = (nk < NSTAGES - 1) ? nk : (NSTAGES - 1);
    for (int s = 0; s < pre; s++) {
        load_stage(s, s);
    }
    for (int it = 0; it < nk - pre; it++) {
        load_stage((it + pre) % NSTAGES, it + pre);
        asm volatile("cp.async.wait_group %0;" :: "n"(NSTAGES - 1));
        __syncthreads();
        compute_stage(it % NSTAGES);
        __syncthreads();
    }
    for (int it = nk - pre; it < nk; it++) {
        asm volatile("cp.async.wait_group 0;");
        __syncthreads();
        compute_stage(it % NSTAGES);
    }

    const int base_m = off_m + wm * WARP_M;
    const int base_n = off_n + wn * WARP_N;
    #pragma unroll
    for (int m = 0; m < WARP_M / MMA_M; m++) {
        const int r0 = base_m + m * MMA_M + (lane >> 2);
        const int r1 = r0 + 8;
        #pragma unroll
        for (int n = 0; n < WARP_N / MMA_N; n++) {
            const int col = base_n + n * MMA_N + (lane & 3) * 2;
            float *rg = acc[m][n];
            if ((N & 1) == 0 && col + 1 < N) {
                if (r0 < M) {
                    reinterpret_cast<syn_out2_t *>(C_ptr + (size_t)r0 * (size_t)N + col)[0] = syn_to_out2({rg[0], rg[1]});
                }
                if (r1 < M) {
                    reinterpret_cast<syn_out2_t *>(C_ptr + (size_t)r1 * (size_t)N + col)[0] = syn_to_out2({rg[2], rg[3]});
                }
            } else {
                if (r0 < M) {
                    if (col < N) C_ptr[(size_t)r0 * (size_t)N + col] = syn_to_out(rg[0]);
                    if (col + 1 < N) C_ptr[(size_t)r0 * (size_t)N + col + 1] = syn_to_out(rg[1]);
                }
                if (r1 < M) {
                    if (col < N) C_ptr[(size_t)r1 * (size_t)N + col] = syn_to_out(rg[2]);
                    if (col + 1 < N) C_ptr[(size_t)r1 * (size_t)N + col + 1] = syn_to_out(rg[3]);
                }
            }
        }
    }
}

__device__ __forceinline__ unsigned int swz128(unsigned int off) {
    return off ^ (((off >> 7) & 7u) << 4);
}

__device__ __forceinline__ void mxfp6_ws_128x128_device(
    const void *__restrict__ a_desc,
    const unsigned char *__restrict__ B_ptr,
    const unsigned char *__restrict__ SFA_ptr,
    const unsigned char *__restrict__ SFB_ptr,
    const void *__restrict__ out_desc,
    unsigned int M,
    unsigned int N,
    unsigned int K,
    unsigned int raster_gr) {
    constexpr unsigned int BM = 128u;
    constexpr unsigned int BN = 128u;
    constexpr unsigned int BK = 128u;
    constexpr unsigned int WM = 2u;
    constexpr unsigned int WN = 4u;
    constexpr unsigned int CONS_WARPS = WM * WN;
    constexpr unsigned int CONS_THREADS = CONS_WARPS * 32u;
    constexpr unsigned int PROD_W = 4u;
    constexpr unsigned int PROD_THREADS = PROD_W * 32u;
    constexpr unsigned int STAGES = 2u;
    constexpr unsigned int WARP_M = BM / WM;
    constexpr unsigned int WARP_N = BN / WN;
    constexpr unsigned int MA = WARP_M / 16u;
    constexpr unsigned int NB = WARP_N / 8u;
    constexpr unsigned int A_SZ = BM * BK;
    constexpr unsigned int B_SZ = BN * BK;
    constexpr unsigned int SFA_SZ = BM * 4u;
    constexpr unsigned int SFB_SZ = BN * 4u;
    constexpr unsigned int STAGE = A_SZ + B_SZ + SFA_SZ + SFB_SZ;
    constexpr unsigned int B_OFF = A_SZ;
    constexpr unsigned int SFA_OFF = A_SZ + B_SZ;
    constexpr unsigned int SFB_OFF = SFA_OFF + SFA_SZ;
    constexpr unsigned int BAR_OFF = STAGES * STAGE;
    constexpr unsigned int FULL_CNT = 1u + PROD_THREADS;

    extern __shared__ __align__(128) unsigned char smem[];
    unsigned int sbase = (unsigned int)__cvta_generic_to_shared(smem);
    #define MFULL_A(b)  (sbase + BAR_OFF + (b) * 8u)
    #define MEMPTY_A(b) (sbase + BAR_OFF + STAGES * 8u + (b) * 8u)

    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31u;
    unsigned int num_kt = K / BK;

    unsigned int tiles_m = (M + BM - 1u) / BM;
    unsigned int bid = blockIdx.x;
    unsigned int sup = bid / (tiles_m * raster_gr);
    unsigned int rem = bid % (tiles_m * raster_gr);
    unsigned int block_m0 = (rem / raster_gr) * BM;
    unsigned int block_n0 = (sup * raster_gr + rem % raster_gr) * BN;

    if (tid == 0) {
        #pragma unroll
        for (unsigned int s = 0; s < STAGES; s++) {
            asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(MFULL_A(s)), "r"(FULL_CNT));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(MEMPTY_A(s)), "r"(CONS_THREADS));
        }
    }
    __syncthreads();

    if (warp >= CONS_WARPS) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 56;");
        unsigned int pt = tid - CONS_THREADS;
        unsigned int kq = K >> 5;
        size_t b_row_stride = (size_t)kq * 24ull;
        size_t b_j_stride = 16ull * b_row_stride;
        unsigned int row0 = pt >> 3;
        unsigned int col16 = pt & 7u;
        unsigned int blk_k = col16 >> 1;
        unsigned int sub = col16 & 1u;
        const unsigned char *bp_base = B_ptr + (size_t)(block_n0 + row0) * b_row_stride + (size_t)blk_k * 24ull;
        const unsigned int da_base = swz128(row0 * BK + col16 * 16u);
        const bool m_in = (block_m0 + pt) < M;
        const unsigned char *sfa_row = SFA_ptr + (size_t)(block_m0 + pt) * kq;
        const unsigned char *sfb_row = SFB_ptr + (size_t)(block_n0 + pt) * kq;

        for (unsigned int g = 0; g < num_kt; g++) {
            unsigned int buf = g & 1u;
            unsigned int pass = g >> 1;
            unsigned int col_sf = g * 4u;

            unsigned int sfa_v = m_in ? __ldg(reinterpret_cast<const unsigned int *>(sfa_row + col_sf)) : 0u;
            unsigned int sfb_v = __ldg(reinterpret_cast<const unsigned int *>(sfb_row + col_sf));

            uint2 lo8[8];
            unsigned int hi4[8];
            const unsigned char *bp = bp_base + (size_t)g * 96ull;
            #pragma unroll
            for (unsigned int j = 0; j < 8u; j++) {
                lo8[j] = __ldg(reinterpret_cast<const uint2 *>(bp + sub * 8u));
                hi4[j] = __ldg(reinterpret_cast<const unsigned int *>(bp + 16u + sub * 4u));
                bp += b_j_stride;
            }

            if (pass > 0) {
                unsigned int ph = (pass - 1u) & 1u;
                asm volatile(
                    "{\n.reg .pred p;\nMWP_%=:\n"
                    "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
                    "@!p bra MWP_%=;\n}\n" :: "r"(MEMPTY_A(buf)), "r"(ph) : "memory");
            }

            unsigned int st_base = sbase + buf * STAGE;
            if (pt == 0) {
                unsigned int fa = MFULL_A(buf);
                unsigned long long st;
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 %0, [%1], %2;\n"
                             : "=l"(st) : "r"(fa), "r"(A_SZ));
                asm volatile(
                    "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes"
                    " [%0], [%1, {%2, %3}], [%4];\n"
                    :: "r"(st_base), "l"((unsigned long long)a_desc),
                       "r"(g * BK), "r"(block_m0), "r"(fa) : "memory");
            }

            asm volatile("st.shared.u32 [%0], %1;\n" :: "r"(st_base + SFA_OFF + pt * 4u), "r"(sfa_v) : "memory");
            asm volatile("st.shared.u32 [%0], %1;\n" :: "r"(st_base + SFB_OFF + pt * 4u), "r"(sfb_v) : "memory");

            unsigned int b_dst = st_base + B_OFF + da_base;
            #pragma unroll
            for (unsigned int j = 0; j < 8u; j++) {
                unsigned int w0 = unpack4_e3m2_perm(lo8[j].x, 0x1100u, hi4[j]);
                unsigned int w1 = unpack4_e3m2_perm(lo8[j].x, 0x3322u, hi4[j] >> 8);
                unsigned int w2 = unpack4_e3m2_perm(lo8[j].y, 0x1100u, hi4[j] >> 16);
                unsigned int w3 = unpack4_e3m2_perm(lo8[j].y, 0x3322u, hi4[j] >> 24);
                asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};\n"
                             :: "r"(b_dst + j * (16u * BK)), "r"(w0), "r"(w1), "r"(w2), "r"(w3) : "memory");
            }

            unsigned long long stl;
            asm volatile("mbarrier.arrive.shared::cta.b64 %0, [%1];\n"
                         : "=l"(stl) : "r"(MFULL_A(buf)) : "memory");
        }
        return;
    }

    asm volatile("setmaxnreg.inc.sync.aligned.u32 224;");

    unsigned int wm = warp / WN;
    unsigned int wn = warp % WN;

    unsigned int a_lane = swz128((wm * WARP_M + (lane & 15u)) * BK + (lane >> 4) * 16u);
    unsigned int b_lane = swz128((wn * WARP_N + (lane & 7u)) * BK + (lane >> 3) * 16u);
    unsigned int sfa_lane = (wm * WARP_M + (lane & 3u) * 8u + (lane >> 2)) * 4u;
    unsigned int sfb_lane = (wn * WARP_N + (lane & 3u) * 8u + (lane >> 2)) * 4u;

    unsigned int aR[2][MA][2][4];
    unsigned int bR[2][NB][2][2];
    unsigned int sfaR[2][WARP_M / 32u];
    unsigned int sfbR[2][WARP_N / 32u];
    float acc[MA][NB][4];
    #pragma unroll
    for (unsigned int m = 0; m < MA; m++)
        #pragma unroll
        for (unsigned int n = 0; n < NB; n++) {
            acc[m][n][0] = 0.f; acc[m][n][1] = 0.f; acc[m][n][2] = 0.f; acc[m][n][3] = 0.f;
        }

    auto load_pair = [&](unsigned int buf, unsigned int pp,
                         unsigned int (&a)[MA][2][4], unsigned int (&b)[NB][2][2],
                         unsigned int (&sfa)[WARP_M / 32u], unsigned int (&sfb)[WARP_N / 32u]) {
        unsigned int abase = sbase + buf * STAGE;
        unsigned int bbase = abase + B_OFF;
        #pragma unroll
        for (unsigned int r = 0; r < WARP_M / 32u; r++)
            asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(sfa[r])
                : "r"(abase + SFA_OFF + sfa_lane + r * 128u));
        #pragma unroll
        for (unsigned int r = 0; r < WARP_N / 32u; r++)
            asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(sfb[r])
                : "r"(abase + SFB_OFF + sfb_lane + r * 128u));
        #pragma unroll
        for (unsigned int m = 0; m < MA; m++) {
            #pragma unroll
            for (unsigned int d = 0; d < 2u; d++) {
                unsigned int kk = pp * 2u + d;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                    : "=r"(a[m][d][0]), "=r"(a[m][d][1]), "=r"(a[m][d][2]), "=r"(a[m][d][3])
                    : "r"((abase + m * (16u * BK) + a_lane) ^ (kk * 32u)));
            }
        }
        #pragma unroll
        for (unsigned int n = 0; n < NB; n++) {
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                : "=r"(b[n][0][0]), "=r"(b[n][0][1]), "=r"(b[n][1][0]), "=r"(b[n][1][1])
                : "r"((bbase + n * (8u * BK) + b_lane) ^ (pp * 64u)));
        }
    };

    auto gemm_pair = [&](unsigned int pp,
                         const unsigned int (&a)[MA][2][4], const unsigned int (&b)[NB][2][2],
                         const unsigned int (&sfa)[WARP_M / 32u],
                         const unsigned int (&sfb)[WARP_N / 32u]) {
        #pragma unroll
        for (unsigned int d = 0; d < 2u; d++) {
            unsigned int kk = pp * 2u + d;
            #pragma unroll
            for (unsigned int m = 0; m < MA; m++) {
                #pragma unroll
                for (unsigned int n = 0; n < NB; n++) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.f32.e4m3.e3m2.f32.ue8m0 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};"
                        : "+f"(acc[m][n][0]), "+f"(acc[m][n][1]), "+f"(acc[m][n][2]), "+f"(acc[m][n][3])
                        : "r"(a[m][d][0]), "r"(a[m][d][1]), "r"(a[m][d][2]), "r"(a[m][d][3]),
                          "r"(b[n][d][0]), "r"(b[n][d][1]),
                          "r"(sfa[m / 2u]), "h"((short)kk), "h"((short)(m & 1u)),
                          "r"(sfb[n / 4u]), "h"((short)kk), "h"((short)(n & 3u)));
                }
            }
        }
    };

    asm volatile(
        "{\n.reg .pred p;\nMWF0_%=:\n"
        "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
        "@!p bra MWF0_%=;\n}\n" :: "r"(MFULL_A(0)), "r"(0u) : "memory");
    load_pair(0u, 0u, aR[0], bR[0], sfaR[0], sfbR[0]);

    unsigned int c = 0;
    for (; c + 1u < num_kt; c++) {
        unsigned int buf = c % STAGES;
        unsigned int nbuf = (c + 1u) % STAGES;
        unsigned int nph = ((c + 1u) / STAGES) & 1u;
        load_pair(buf, 1u, aR[1], bR[1], sfaR[1], sfbR[1]);
        gemm_pair(0u, aR[0], bR[0], sfaR[0], sfbR[0]);
        unsigned long long st;
        asm volatile("mbarrier.arrive.shared::cta.b64 %0, [%1];\n"
                     : "=l"(st) : "r"(MEMPTY_A(buf)) : "memory");
        asm volatile(
            "{\n.reg .pred p;\nMWF_%=:\n"
            "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
            "@!p bra MWF_%=;\n}\n" :: "r"(MFULL_A(nbuf)), "r"(nph) : "memory");
        load_pair(nbuf, 0u, aR[0], bR[0], sfaR[0], sfbR[0]);
        gemm_pair(1u, aR[1], bR[1], sfaR[1], sfbR[1]);
    }
    {
        unsigned int buf = c % STAGES;
        load_pair(buf, 1u, aR[1], bR[1], sfaR[1], sfbR[1]);
        gemm_pair(0u, aR[0], bR[0], sfaR[0], sfbR[0]);
        unsigned long long st;
        asm volatile("mbarrier.arrive.shared::cta.b64 %0, [%1];\n"
                     : "=l"(st) : "r"(MEMPTY_A(buf)) : "memory");
        gemm_pair(1u, aR[1], bR[1], sfaR[1], sfbR[1]);
    }

    constexpr unsigned int WSLOT = WARP_M * WARP_N * 2u;
    asm volatile("bar.sync 7, %0;\n" :: "r"(CONS_THREADS) : "memory");
    unsigned int slot = sbase + warp * WSLOT;
    unsigned int oct = lane >> 3;
    unsigned int srow = lane & 7u;
    #pragma unroll
    for (unsigned int m = 0; m < MA; m++) {
        #pragma unroll
        for (unsigned int n = 0; n < NB; n += 2u) {
            unsigned int t_n = n + (oct >> 1);
            unsigned int t_half = oct & 1u;
            unsigned int soff = (m * 16u + t_half * 8u + srow) * (WARP_N * 2u) + t_n * 16u;
            soff ^= ((soff >> 7u) & 3u) << 4u;
            syn_out2_t p0 = syn_to_out2({acc[m][n][0], acc[m][n][1]});
            syn_out2_t p1 = syn_to_out2({acc[m][n][2], acc[m][n][3]});
            syn_out2_t p2 = syn_to_out2({acc[m][n + 1][0], acc[m][n + 1][1]});
            syn_out2_t p3 = syn_to_out2({acc[m][n + 1][2], acc[m][n + 1][3]});
            asm volatile(
                "stmatrix.sync.aligned.m8n8.x4.shared::cta.b16 [%0], {%1, %2, %3, %4};\n"
                :: "r"(slot + soff), "r"(*(unsigned int *)&p0), "r"(*(unsigned int *)&p1),
                   "r"(*(unsigned int *)&p2), "r"(*(unsigned int *)&p3) : "memory");
        }
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    if (lane == 0) {
        unsigned int gx = (block_n0 + wn * WARP_N) * 2u;
        unsigned int gy = block_m0 + wm * WARP_M;
        asm volatile(
            "cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group"
            " [%0, {%1, %2}], [%3];\n"
            :: "l"((unsigned long long)out_desc), "r"(gx), "r"(gy), "r"(slot) : "memory");
        asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
        asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
    }
    #undef MFULL_A
    #undef MEMPTY_A
}

extern "C" {

__global__ __launch_bounds__(384, 1) void gn_mxfp6_ws_128x128(
    const void *a_desc,
    const unsigned char *B,
    const unsigned char *SFA,
    const unsigned char *SFB,
    const void *out_desc,
    unsigned int M,
    unsigned int N,
    unsigned int K,
    unsigned int raster_gr) {
    mxfp6_ws_128x128_device(a_desc, B, SFA, SFB, out_desc, M, N, K, raster_gr);
}

__global__ __launch_bounds__(256) void gn_mxfp6_128x128(
    const unsigned char *A, const unsigned char *B,
    const unsigned char *SFA, const unsigned char *SFB,
    syn_out_t *C, int M, int N, int K) {
    mxfp6_gemm_device<128, 128, 128, 2, 4, 2>(A, B, SFA, SFB, C, M, N, K);
}

__global__ __launch_bounds__(256) void gn_mxfp6_64x128(
    const unsigned char *A, const unsigned char *B,
    const unsigned char *SFA, const unsigned char *SFB,
    syn_out_t *C, int M, int N, int K) {
    mxfp6_gemm_device<64, 128, 128, 2, 4, 3>(A, B, SFA, SFB, C, M, N, K);
}

}
