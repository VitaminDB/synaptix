#undef FULL_A
#undef EMPTY_A

__device__ __forceinline__ unsigned int pack_f2h2(float lo, float hi) {
#ifdef SYN_OUT_BF16
    __nv_bfloat162 h = __floats2bfloat162_rn(lo, hi);
#else
    __half2 h = __floats2half2_rn(lo, hi);
#endif
    return *reinterpret_cast<unsigned int*>(&h);
}

template <unsigned int SWZ>
__device__ __forceinline__ unsigned int swz_tile_off(unsigned int off) {

    if constexpr (SWZ == 64u) return off ^ (((off >> 7) & 3u) << 4u);
    else                      return off;
}

template <int N> __device__ __forceinline__ void setmaxnreg_dec() {
    if constexpr (N > 0)
        asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"(N));
}
template <int N> __device__ __forceinline__ void setmaxnreg_inc() {
    if constexpr (N > 0)
        asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(N));
}

template <unsigned int WARPS_M, unsigned int WARPS_N, unsigned int MU, unsigned int NU,
          unsigned int STAGES, unsigned int KCH, int RDEC, int RINC, unsigned int SWZ = 0u,
          unsigned int PROD_W = 4u, unsigned int ROT = 0u>
__device__ __forceinline__ void matmul_nvfp4_full_device(
    const void* __restrict__ w_desc,
    const void* __restrict__ x_desc,
    const void* __restrict__ sfa_desc,
    const void* __restrict__ sfb_desc,
    syn_out_t* __restrict__ out,
    unsigned int N,
    unsigned int K,
    unsigned int sf_inner_dim_w,
    unsigned int sf_inner_dim_x,
    unsigned int BATCH,
    const void* __restrict__ out_desc,
    float global_scale,
    unsigned long long row_scale_ptr)
{
    constexpr unsigned int CONS_WARPS   = WARPS_M * WARPS_N;
    constexpr unsigned int PROD_WARPS   = PROD_W;
    constexpr unsigned int CONS_THREADS = CONS_WARPS * 32u;
    constexpr unsigned int BLOCK_M = WARPS_M * MU * 16u;
    constexpr unsigned int BLOCK_N = WARPS_N * NU * 8u;
    constexpr unsigned int ROWB    = 32u * KCH;
    constexpr unsigned int W_SZ    = BLOCK_M * ROWB;
    constexpr unsigned int X_SZ    = BLOCK_N * ROWB;
    constexpr unsigned int NUM_W_TILES = (BLOCK_M + 127u) / 128u;
    constexpr unsigned int NUM_X_TILES = (BLOCK_N + 127u) / 128u;
    constexpr unsigned int SF_SZ   = KCH * 512u;
    constexpr unsigned int SFA_SZ  = NUM_W_TILES * SF_SZ;
    constexpr unsigned int SFB_SZ  = NUM_X_TILES * SF_SZ;
    constexpr unsigned int TX = W_SZ + X_SZ + SFA_SZ + SFB_SZ;
    constexpr unsigned int SF_BOX_ROWS = KCH * 2u;

    extern __shared__ __align__(128) unsigned char smem[];
    unsigned char* sW_base   = smem;
    unsigned char* sX_base   = sW_base + STAGES * W_SZ;
    unsigned char* sSFA_base = sX_base + STAGES * X_SZ;
    unsigned char* sSFB_base = sSFA_base + STAGES * SFA_SZ;
    unsigned long long* full  = (unsigned long long*)(sSFB_base + STAGES * SFB_SZ);
    unsigned long long* empty = full + STAGES;

    unsigned int sw_base_a   = (unsigned int)__cvta_generic_to_shared(sW_base);
    unsigned int sx_base_a   = (unsigned int)__cvta_generic_to_shared(sX_base);
    unsigned int ssfa_base_a = (unsigned int)__cvta_generic_to_shared(sSFA_base);
    unsigned int ssfb_base_a = (unsigned int)__cvta_generic_to_shared(sSFB_base);
    unsigned int full_base_a  = (unsigned int)__cvta_generic_to_shared(full);
    unsigned int empty_base_a = (unsigned int)__cvta_generic_to_shared(empty);
    #define FULL_A(b)  (full_base_a + (b) * 8u)
    #define EMPTY_A(b) (empty_base_a + (b) * 8u)

    unsigned int tid  = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31u;
    bool is_prod = warp >= CONS_WARPS;
    unsigned int num_kt = (K >> 6) / KCH;

    unsigned int block_m0 = blockIdx.x * BLOCK_M;
    unsigned int block_n0 = blockIdx.y * BLOCK_N;
    unsigned int sf_row_w = (block_m0 >> 7) * (sf_inner_dim_w >> 1);
    unsigned int sf_row_x = (block_n0 >> 7) * (sf_inner_dim_x >> 1);

    constexpr unsigned int FULL_CNT = (PROD_WARPS == 0u) ? 3u : 1u;
    if (tid == 0) {
        #pragma unroll
        for (unsigned int s = 0; s < STAGES; s++) {
            asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n"
                         :: "r"(FULL_A(s)), "r"(FULL_CNT));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n"
                         :: "r"(EMPTY_A(s)), "r"(CONS_THREADS));
        }
    }
    __syncthreads();

    auto issue_chunk = [&](unsigned int g, unsigned int role) {
        unsigned int buf = g % STAGES;
        unsigned int pass = g / STAGES;
        unsigned int fa  = FULL_A(buf);
        if (pass > 0) {
            unsigned int ph = (pass - 1u) & 1u;
            asm volatile(
              "{\n.reg .pred p;\nWEF_%=:\n"
              "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
              "@!p bra WEF_%=;\n}\n" :: "r"(EMPTY_A(buf)), "r"(ph) : "memory");
        }
        unsigned long long st;
        if (role == 0u) {
            unsigned int w_sub = g * (KCH * 2u);
            unsigned int w_rowblk = block_m0 >> 4;
            asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 %0, [%1], %2;\n"
                         : "=l"(st) : "r"(fa), "r"(W_SZ + SFA_SZ));
            asm volatile(
              "cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes"
              " [%0], [%1, {%2, %3, %4}], [%5];\n"
              :: "r"(sw_base_a + buf * W_SZ), "l"((unsigned long long)w_desc),
                 "r"(0u), "r"(w_sub), "r"(w_rowblk), "r"(fa) : "memory");
            #pragma unroll
            for (unsigned int t = 0; t < NUM_W_TILES; t++) {
                unsigned int sfa_row = sf_row_w + t * (sf_inner_dim_w >> 1) + g * SF_BOX_ROWS;
                asm volatile(
                  "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes"
                  " [%0], [%1, {%2, %3}], [%4];\n"
                  :: "r"(ssfa_base_a + buf * SFA_SZ + t * SF_SZ),
                     "l"((unsigned long long)sfa_desc), "r"(0u), "r"(sfa_row), "r"(fa) : "memory");
            }
        } else if (role == 1u) {
            unsigned int kb = g * ROWB;
            asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 %0, [%1], %2;\n"
                         : "=l"(st) : "r"(fa), "r"(X_SZ));
            asm volatile(
              "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes"
              " [%0], [%1, {%2, %3}], [%4];\n"
              :: "r"(sx_base_a + buf * X_SZ), "l"((unsigned long long)x_desc),
                 "r"(kb), "r"(block_n0), "r"(fa) : "memory");
        } else {
            asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 %0, [%1], %2;\n"
                         : "=l"(st) : "r"(fa), "r"(SFB_SZ));
            #pragma unroll
            for (unsigned int t = 0; t < NUM_X_TILES; t++) {
                unsigned int sfb_row = sf_row_x + t * (sf_inner_dim_x >> 1) + g * SF_BOX_ROWS;
                asm volatile(
                  "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes"
                  " [%0], [%1, {%2, %3}], [%4];\n"
                  :: "r"(ssfb_base_a + buf * SFB_SZ + t * SF_SZ),
                     "l"((unsigned long long)sfb_desc),
                     "r"(0u), "r"(sfb_row), "r"(fa) : "memory");
            }
        }
    };

    if constexpr (PROD_WARPS == 0) {

        if (tid < 96u && (tid & 31u) == 0u) {
            unsigned int role = tid >> 5;
            unsigned int pre = (STAGES - 1u < num_kt) ? STAGES - 1u : num_kt;
            for (unsigned int g = 0; g < pre; g++)
                issue_chunk(g, role);
        }
    }

    if (is_prod) {
        setmaxnreg_dec<RDEC>();
        if (warp == CONS_WARPS && lane == 0) {
            for (unsigned int c = 0; c < num_kt; c++) {
                unsigned int buf = c % STAGES;
                unsigned int kk  = c / STAGES;
                unsigned int fa  = FULL_A(buf);
                if (kk > 0) {
                    unsigned int ph = (kk - 1u) & 1u;
                    asm volatile(
                      "{\n.reg .pred p;\nWE_%=:\n"
                      "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
                      "@!p bra WE_%=;\n}\n" :: "r"(EMPTY_A(buf)), "r"(ph) : "memory");
                }
                unsigned int kb = c * ROWB;
                unsigned int w_sub = c * (KCH * 2u);
                unsigned int w_rowblk = block_m0 >> 4;
                unsigned long long st;
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 %0, [%1], %2;\n"
                             : "=l"(st) : "r"(fa), "r"(TX));
                asm volatile(
                  "cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes"
                  " [%0], [%1, {%2, %3, %4}], [%5];\n"
                  :: "r"(sw_base_a + buf * W_SZ), "l"((unsigned long long)w_desc),
                     "r"(0u), "r"(w_sub), "r"(w_rowblk), "r"(fa) : "memory");
                asm volatile(
                  "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes"
                  " [%0], [%1, {%2, %3}], [%4];\n"
                  :: "r"(sx_base_a + buf * X_SZ), "l"((unsigned long long)x_desc),
                     "r"(kb), "r"(block_n0), "r"(fa) : "memory");
                #pragma unroll
                for (unsigned int t = 0; t < NUM_W_TILES; t++) {
                    unsigned int sfa_row = sf_row_w + t * (sf_inner_dim_w >> 1) + c * SF_BOX_ROWS;
                    asm volatile(
                      "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes"
                      " [%0], [%1, {%2, %3}], [%4];\n"
                      :: "r"(ssfa_base_a + buf * SFA_SZ + t * SF_SZ),
                         "l"((unsigned long long)sfa_desc), "r"(0u), "r"(sfa_row), "r"(fa) : "memory");
                }
                #pragma unroll
                for (unsigned int t = 0; t < NUM_X_TILES; t++) {
                    unsigned int sfb_row = sf_row_x + t * (sf_inner_dim_x >> 1) + c * SF_BOX_ROWS;
                    asm volatile(
                      "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes"
                      " [%0], [%1, {%2, %3}], [%4];\n"
                      :: "r"(ssfb_base_a + buf * SFB_SZ + t * SF_SZ),
                         "l"((unsigned long long)sfb_desc),
                         "r"(0u), "r"(sfb_row), "r"(fa) : "memory");
                }
            }
        }
        return;
    }

    setmaxnreg_inc<RINC>();
    unsigned int warp_m_idx = warp / WARPS_N;
    unsigned int warp_n_idx = warp % WARPS_N;
    unsigned int base_m = block_m0 + warp_m_idx * (MU * 16u);
    unsigned int base_n = block_n0 + warp_n_idx * (NU * 8u);
    unsigned int s_a = lane & 1u;
    unsigned int s_c = lane >> 2;
    unsigned int a_lane_off = (lane & 15u) * 32u + (lane >> 4) * 16u;
    unsigned int b_lane_off = (lane & 7u) * ROWB + ((lane & 8u) ? 16u : 0u);

    unsigned int off_in_tile_w[MU];
    #pragma unroll
    for (unsigned int mu = 0; mu < MU; mu++) {
        unsigned int m_for_sfa = base_m + mu * 16u + s_a * 8u + s_c;
        unsigned int tw = (m_for_sfa >> 7) - (block_m0 >> 7);
        off_in_tile_w[mu] = tw * SF_SZ + sf_off_in_tile(m_for_sfa);
    }
    unsigned int off_in_tile_x[NU];
    #pragma unroll
    for (unsigned int nu = 0; nu < NU; nu++) {
        unsigned int sfb_row_global = base_n + nu * 8u + (lane >> 2);
        unsigned int tx = (sfb_row_global >> 7) - (block_n0 >> 7);
        off_in_tile_x[nu] = tx * SF_SZ + sf_off_in_tile(sfb_row_global);
    }

    float d[MU][NU][4];
    #pragma unroll
    for (unsigned int mu = 0; mu < MU; mu++)
        #pragma unroll
        for (unsigned int nu = 0; nu < NU; nu++) {
            d[mu][nu][0] = 0.f; d[mu][nu][1] = 0.f; d[mu][nu][2] = 0.f; d[mu][nu][3] = 0.f;
        }

    if constexpr (ROT != 0) {

        static_assert(KCH == 2, "ROT: k64 double-buffer рассчитан на KCH=2");
        static_assert(WARPS_M * MU * 16u <= 128u, "ROT: SF-база рассчитана на 1 W-тайл");
        static_assert(MU == 2 || MU == 4, "ROT: имм-формула SFA");
        static_assert(NU <= 8 && (NU * 8u) % 32u == 0, "ROT: имм-формула SFB");

        constexpr unsigned int RX_OFF   = STAGES * W_SZ;
        constexpr unsigned int RSFA_OFF = STAGES * (W_SZ + X_SZ);
        constexpr unsigned int RSFB_OFF = RSFA_OFF + STAGES * SFA_SZ;
        constexpr unsigned int RBAR_OFF = RSFB_OFF + STAGES * SFB_SZ;
        unsigned int a_base = sw_base_a + warp_m_idx * (MU * KCH * 512u) + a_lane_off;
        unsigned int b_base = sw_base_a + RX_OFF
                            + swz_tile_off<SWZ>(warp_n_idx * (NU * 8u) * ROWB + b_lane_off);
        unsigned int sfa_base = sw_base_a + RSFA_OFF
                              + ((lane & 1u) * 8u + (lane >> 2)) * 16u
                              + ((base_m & 127u) >> 5) * 4u;
        unsigned int sfb_base = sw_base_a + RSFB_OFF
                              + ((warp_n_idx * (NU * 8u)) >> 7) * SF_SZ
                              + (lane >> 2) * 16u + ((base_n & 127u) >> 5) * 4u;
        #define RFULL_A(b)  (sw_base_a + RBAR_OFF + (b) * 8u)
        #define REMPTY_A(b) (sw_base_a + RBAR_OFF + STAGES * 8u + (b) * 8u)
        unsigned int aR[2][MU][4];
        unsigned int bR[2][NU][2];
        unsigned int sfaR[2][MU];
        unsigned int sfbR[2][NU];

        auto load_frag = [&](unsigned int buf, unsigned int kk,
                             unsigned int (&a)[MU][4], unsigned int (&sfa)[MU],
                             unsigned int (&b)[NU][2], unsigned int (&sfb)[NU]) {
            unsigned int a_addr0 = a_base + buf * W_SZ + kk * 512u;
            unsigned int b_addr0 = (b_base + buf * X_SZ) ^ (kk * 32u);
            unsigned int sfa_addr = sfa_base + buf * SFA_SZ + kk * 512u;
            unsigned int sfb_addr = sfb_base + buf * SFB_SZ + kk * 512u;
            #pragma unroll
            for (unsigned int mu = 0; mu < MU; mu++) {
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.b16 {%0,%1,%2,%3}, [%4];\n"
                    : "=r"(a[mu][0]), "=r"(a[mu][1]), "=r"(a[mu][2]), "=r"(a[mu][3])
                    : "r"(a_addr0 + mu * (KCH * 512u)));
            }

            if constexpr (MU == 4 && (WARPS_M * MU * 16u) % 64u == 0) {
                asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];\n"
                    : "=r"(sfa[0]), "=r"(sfa[2]) : "r"(sfa_addr));
                asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];\n"
                    : "=r"(sfa[1]), "=r"(sfa[3]) : "r"(sfa_addr + 256u));
            } else {
                #pragma unroll
                for (unsigned int mu = 0; mu < MU; mu++)
                    asm volatile("ld.shared.u32 %0, [%1];\n"
                        : "=r"(sfa[mu]) : "r"(sfa_addr + (mu & 1u) * 256u + (mu >> 1) * 4u));
            }

            if constexpr (NU % 2u == 0) {
                unsigned int b_addr4 = b_addr0 + ((lane & 16u) ? (8u * ROWB) : 0u);
                #pragma unroll
                for (unsigned int nu = 0; nu < NU; nu += 2u) {
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.b16 {%0,%1,%2,%3}, [%4];\n"
                        : "=r"(b[nu][0]), "=r"(b[nu][1]), "=r"(b[nu + 1][0]), "=r"(b[nu + 1][1])
                        : "r"(b_addr4 + nu * (8u * ROWB)));
                }
            } else {
                #pragma unroll
                for (unsigned int nu = 0; nu < NU; nu++) {
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.b16 {%0,%1}, [%2];\n"
                        : "=r"(b[nu][0]), "=r"(b[nu][1]) : "r"(b_addr0 + nu * (8u * ROWB)));
                }
            }
            if constexpr (NU == 8 && (WARPS_N * NU * 8u) % 64u == 0) {
                #pragma unroll
                for (unsigned int nu = 0; nu < 4; nu++)
                    asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];\n"
                        : "=r"(sfb[nu]), "=r"(sfb[nu + 4]) : "r"(sfb_addr + nu * 128u));
            } else {
                #pragma unroll
                for (unsigned int nu = 0; nu < NU; nu++)
                    asm volatile("ld.shared.u32 %0, [%1];\n"
                        : "=r"(sfb[nu]) : "r"(sfb_addr + (nu & 3u) * 128u + (nu >> 2) * 4u));
            }
        };
        auto gemm_frag = [&](const unsigned int (&a)[MU][4], const unsigned int (&sfa)[MU],
                             const unsigned int (&b)[NU][2], const unsigned int (&sfb)[NU]) {
            constexpr unsigned short tidA = 0, bidA = 0, tidB = 0, bidB = 0;
            #pragma unroll
            for (unsigned int mu = 0; mu < MU; mu++) {
                #pragma unroll
                for (unsigned int nu = 0; nu < NU; nu++) {

                    asm volatile(
                      "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
                      "{%0, %1, %2, %3},"
                      "{%4, %5, %6, %7},"
                      "{%8, %9},"
                      "{%0, %1, %2, %3},"
                      "{%10},"
                      "{%11, %12},"
                      "{%13},"
                      "{%14, %15};\n"
                      : "+f"(d[mu][nu][0]), "+f"(d[mu][nu][1]), "+f"(d[mu][nu][2]), "+f"(d[mu][nu][3])
                      : "r"(a[mu][0]), "r"(a[mu][1]), "r"(a[mu][2]), "r"(a[mu][3]),
                        "r"(b[nu][0]), "r"(b[nu][1]),
                        "r"(sfa[mu]), "h"(bidA), "h"(tidA),
                        "r"(sfb[nu]), "h"(bidB), "h"(tidB));
                }
            }
        };

        asm volatile(
          "{\n.reg .pred p;\nWFR0_%=:\n"
          "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
          "@!p bra WFR0_%=;\n}\n" :: "r"(RFULL_A(0)), "r"(0u) : "memory");
        load_frag(0u, 0u, aR[0], sfaR[0], bR[0], sfbR[0]);

        auto body = [&](unsigned int cc, unsigned int buf, unsigned int nbuf,
                        unsigned int nph) {
            load_frag(buf, 1u, aR[1], sfaR[1], bR[1], sfbR[1]);
            gemm_frag(aR[0], sfaR[0], bR[0], sfbR[0]);
            unsigned long long st;
            asm volatile("mbarrier.arrive.shared::cta.b64 %0, [%1];\n"
                         : "=l"(st) : "r"(REMPTY_A(buf)) : "memory");
            if constexpr (PROD_WARPS == 0) {

                if (tid < 96u && (tid & 31u) == 0u) {
                    unsigned int g = cc + STAGES - 1u;
                    if (g < num_kt)
                        issue_chunk(g, tid >> 5);
                }
            }
            asm volatile(
              "{\n.reg .pred p;\nWFR_%=:\n"
              "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
              "@!p bra WFR_%=;\n}\n" :: "r"(RFULL_A(nbuf)), "r"(nph) : "memory");
            load_frag(nbuf, 0u, aR[0], sfaR[0], bR[0], sfbR[0]);
            gemm_frag(aR[1], sfaR[1], bR[1], sfbR[1]);
        };
        unsigned int c = 0;

        for (; c + STAGES < num_kt;) {
            unsigned int q0 = (c / STAGES) & 1u;
            unsigned int q1 = q0 ^ 1u;
            #pragma unroll
            for (unsigned int s = 0; s < STAGES; s++, c++) {
                body(c, s, (s + 1u == STAGES) ? 0u : s + 1u,
                     (s + 1u == STAGES) ? q1 : q0);
            }
        }
        for (; c + 1u < num_kt; c++) {
            body(c, c % STAGES, (c + 1u) % STAGES, ((c + 1u) / STAGES) & 1u);
        }
        {
            unsigned int buf = c % STAGES;
            load_frag(buf, 1u, aR[1], sfaR[1], bR[1], sfbR[1]);
            gemm_frag(aR[0], sfaR[0], bR[0], sfbR[0]);
            unsigned long long st;
            asm volatile("mbarrier.arrive.shared::cta.b64 %0, [%1];\n"
                         : "=l"(st) : "r"(REMPTY_A(buf)) : "memory");
            gemm_frag(aR[1], sfaR[1], bR[1], sfbR[1]);
        }

        constexpr unsigned int WROWS = NU * 8u;
        constexpr unsigned int WCOLS = MU * 16u;
        constexpr unsigned int WSLOT = WROWS * WCOLS * 2u;
        static_assert(NU % 2u == 0, "ROT: stmatrix.x4 берёт пары nu");
        static_assert(CONS_WARPS * WSLOT <= STAGES * (W_SZ + X_SZ + SFA_SZ + SFB_SZ),
                      "ROT: эпилог-слоты не влезают в smem стадий");
        asm volatile("bar.sync 7, %0;\n" :: "r"(CONS_THREADS) : "memory");
        unsigned int slot = sw_base_a + warp * WSLOT;
        unsigned int oct  = lane >> 3;
        unsigned int srow = lane & 7u;
        const float* rs = reinterpret_cast<const float*>((size_t)row_scale_ptr);
        #pragma unroll
        for (unsigned int mu = 0; mu < MU; mu++) {
            #pragma unroll
            for (unsigned int nu = 0; nu < NU; nu += 2u) {

                unsigned int t_nu   = nu + (oct >> 1);
                unsigned int t_half = oct & 1u;

                unsigned int soff = (t_nu * 8u + srow) * (WCOLS * 2u)
                                  + mu * 32u + t_half * 16u;
                if constexpr (WCOLS * 2u == 128u) {
                    soff ^= ((soff >> 7u) & 7u) << 4u;
                } else if constexpr (WCOLS * 2u == 64u) {
                    soff ^= ((soff >> 7u) & 3u) << 4u;
                }
                unsigned int addr = slot + soff;
                unsigned int c0 = base_n + nu * 8u + ((lane & 3u) << 1);
                unsigned int c1 = c0 + 1u;
                unsigned int c2 = c0 + 8u;
                unsigned int c3 = c1 + 8u;
                float sc0 = global_scale * ((rs && c0 < BATCH) ? rs[c0] : 1.0f);
                float sc1 = global_scale * ((rs && c1 < BATCH) ? rs[c1] : 1.0f);
                float sc2 = global_scale * ((rs && c2 < BATCH) ? rs[c2] : 1.0f);
                float sc3 = global_scale * ((rs && c3 < BATCH) ? rs[c3] : 1.0f);
                unsigned int v0 = pack_f2h2(d[mu][nu][0] * sc0, d[mu][nu][1] * sc1);
                unsigned int v1 = pack_f2h2(d[mu][nu][2] * sc0, d[mu][nu][3] * sc1);
                unsigned int v2 = pack_f2h2(d[mu][nu + 1][0] * sc2, d[mu][nu + 1][1] * sc3);
                unsigned int v3 = pack_f2h2(d[mu][nu + 1][2] * sc2, d[mu][nu + 1][3] * sc3);
                asm volatile(
                    "stmatrix.sync.aligned.m8n8.x4.trans.shared::cta.b16 [%0], {%1, %2, %3, %4};\n"
                    :: "r"(addr), "r"(v0), "r"(v1), "r"(v2), "r"(v3) : "memory");
            }
        }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        if (lane == 0) {
            unsigned int gx = (block_m0 + warp_m_idx * WCOLS) * 2u;
            unsigned int gy = block_n0 + warp_n_idx * WROWS;
            asm volatile(
              "cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group"
              " [%0, {%1, %2}], [%3];\n"
              :: "l"((unsigned long long)out_desc), "r"(gx), "r"(gy), "r"(slot) : "memory");
            asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
            asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        }
        return;
    } else {

    for (unsigned int c = 0; c < num_kt; c++) {
        if constexpr (PROD_WARPS == 0) {

            if (tid < 96u && (tid & 31u) == 0u) {
                unsigned int g = c + STAGES - 1u;
                if (g < num_kt)
                    issue_chunk(g, tid >> 5);
            }
        }
        unsigned int buf = c % STAGES;
        unsigned int ph  = (c / STAGES) & 1u;
        asm volatile(
          "{\n.reg .pred p;\nWF_%=:\n"
          "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
          "@!p bra WF_%=;\n}\n" :: "r"(FULL_A(buf)), "r"(ph) : "memory");

        unsigned int smem_w_addr = sw_base_a + buf * W_SZ;
        unsigned int smem_x_addr = sx_base_a + buf * X_SZ;
        const unsigned char* sfa_smem = sSFA_base + buf * SFA_SZ;
        const unsigned char* sfb_smem = sSFB_base + buf * SFB_SZ;
        constexpr unsigned short tidA = 0, bidA = 0, tidB = 0, bidB = 0;
        #pragma unroll
        for (unsigned int kk = 0; kk < KCH; kk++) {
            unsigned int koff  = kk * 32u;
            unsigned int sf_kk = kk * 512u;
            unsigned int a[MU][4];
            unsigned int sfa[MU];
            #pragma unroll
            for (unsigned int mu = 0; mu < MU; mu++) {
                unsigned int a_in_tile = (warp_m_idx * MU + mu) * (KCH * 512u) + kk * 512u + a_lane_off;
                unsigned int a_addr = smem_w_addr + a_in_tile;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.b16 {%0,%1,%2,%3}, [%4];\n"
                    : "=r"(a[mu][0]), "=r"(a[mu][1]), "=r"(a[mu][2]), "=r"(a[mu][3]) : "r"(a_addr));
                sfa[mu] = *(const unsigned int*)(sfa_smem + sf_kk + off_in_tile_w[mu]);
            }
            unsigned int b[NU][2];
            unsigned int sfb[NU];
            #pragma unroll
            for (unsigned int nu = 0; nu < NU; nu++) {
                unsigned int b_in_tile = (warp_n_idx * (NU * 8u) + nu * 8u) * ROWB + b_lane_off + koff;
                unsigned int b_addr = smem_x_addr + swz_tile_off<SWZ>(b_in_tile);
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.b16 {%0,%1}, [%2];\n"
                    : "=r"(b[nu][0]), "=r"(b[nu][1]) : "r"(b_addr));
                sfb[nu] = *(const unsigned int*)(sfb_smem + sf_kk + off_in_tile_x[nu]);
            }
            #pragma unroll
            for (unsigned int mu = 0; mu < MU; mu++) {
                #pragma unroll
                for (unsigned int nu = 0; nu < NU; nu++) {
                    float n0, n1, n2, n3;
                    asm volatile(
                      "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
                      "{%0, %1, %2, %3},"
                      "{%4, %5, %6, %7},"
                      "{%8, %9},"
                      "{%10, %11, %12, %13},"
                      "{%14},"
                      "{%15, %16},"
                      "{%17},"
                      "{%18, %19};\n"
                      : "=f"(n0), "=f"(n1), "=f"(n2), "=f"(n3)
                      : "r"(a[mu][0]), "r"(a[mu][1]), "r"(a[mu][2]), "r"(a[mu][3]),
                        "r"(b[nu][0]), "r"(b[nu][1]),
                        "f"(d[mu][nu][0]), "f"(d[mu][nu][1]), "f"(d[mu][nu][2]), "f"(d[mu][nu][3]),
                        "r"(sfa[mu]), "h"(bidA), "h"(tidA),
                        "r"(sfb[nu]), "h"(bidB), "h"(tidB));
                    d[mu][nu][0] = n0; d[mu][nu][1] = n1; d[mu][nu][2] = n2; d[mu][nu][3] = n3;
                }
            }
        }
        unsigned long long st;
        asm volatile("mbarrier.arrive.shared::cta.b64 %0, [%1];\n"
                     : "=l"(st) : "r"(EMPTY_A(buf)) : "memory");
    }
    }

    const float* rs = reinterpret_cast<const float*>((size_t)row_scale_ptr);
    #pragma unroll
    for (unsigned int mu = 0; mu < MU; mu++) {
        unsigned int m_row_top = base_m + mu * 16u + (lane >> 2);
        unsigned int m_row_bot = m_row_top + 8u;
        #pragma unroll
        for (unsigned int nu = 0; nu < NU; nu++) {
            unsigned int batch_col0 = base_n + nu * 8u + ((lane & 3u) << 1);
            unsigned int batch_col1 = batch_col0 + 1u;
            bool b0 = batch_col0 < BATCH, b1 = batch_col1 < BATCH;
            float sc0 = global_scale * ((rs && b0) ? rs[batch_col0] : 1.0f);
            float sc1 = global_scale * ((rs && b1) ? rs[batch_col1] : 1.0f);
            if (m_row_top < N) {
                if (b0) __stcs(out + (size_t)batch_col0 * N + m_row_top, SYN_TO_OUT(d[mu][nu][0] * sc0));
                if (b1) __stcs(out + (size_t)batch_col1 * N + m_row_top, SYN_TO_OUT(d[mu][nu][1] * sc1));
            }
            if (m_row_bot < N) {
                if (b0) __stcs(out + (size_t)batch_col0 * N + m_row_bot, SYN_TO_OUT(d[mu][nu][2] * sc0));
                if (b1) __stcs(out + (size_t)batch_col1 * N + m_row_bot, SYN_TO_OUT(d[mu][nu][3] * sc1));
            }
        }
    }
}
#undef FULL_A
#undef EMPTY_A
