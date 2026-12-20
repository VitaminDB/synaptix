template <unsigned int WARPS_M, unsigned int WARPS_N, unsigned int MU, unsigned int NU,
          unsigned int STAGES, unsigned int KCH, int RDEC, int RINC, unsigned int SWZ = 0u>
__device__ __forceinline__ void matmul_nvfp4_full_persistent_device(
    const void* __restrict__ w_desc,
    const void* __restrict__ x_desc,
    const void* __restrict__ sfa_desc,
    const void* __restrict__ sfb_desc,
    syn_out_t* __restrict__ out,
    unsigned int N,
    unsigned int K,
    unsigned int batch,
    unsigned int sf_inner_dim_w,
    unsigned int sf_inner_dim_x,
    unsigned int M_valid,
    float global_scale,
    unsigned long long row_scale_ptr)
{
    constexpr unsigned int CONS_WARPS   = WARPS_M * WARPS_N;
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

    unsigned int num_tiles_m = N / BLOCK_M;
    unsigned int num_tiles_n = batch / BLOCK_N;
    unsigned int total_tiles = num_tiles_m * num_tiles_n;

    if (tid == 0) {
        #pragma unroll
        for (unsigned int s = 0; s < STAGES; s++) {
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(FULL_A(s)));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n"
                         :: "r"(EMPTY_A(s)), "r"(CONS_THREADS));
        }
    }
    __syncthreads();

    if (is_prod) {
        setmaxnreg_dec<RDEC>();
        if (warp == CONS_WARPS && lane == 0) {

            unsigned int gc = 0;
            for (unsigned int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {

                unsigned int tile_n = tile % num_tiles_n;
                unsigned int tile_m = tile / num_tiles_n;
                unsigned int block_m0 = tile_m * BLOCK_M;
                unsigned int block_n0 = tile_n * BLOCK_N;
                unsigned int sf_row_w = (block_m0 >> 7) * (sf_inner_dim_w >> 1);
                unsigned int sf_row_x = (block_n0 >> 7) * (sf_inner_dim_x >> 1);
                for (unsigned int c = 0; c < num_kt; c++, gc++) {
                    unsigned int buf = gc % STAGES;
                    unsigned int pass = gc / STAGES;
                    unsigned int fa  = FULL_A(buf);
                    if (pass > 0) {
                        unsigned int ph = (pass - 1u) & 1u;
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
        }
        return;
    }

    setmaxnreg_inc<RINC>();
    unsigned int warp_m_idx = warp / WARPS_N;
    unsigned int warp_n_idx = warp % WARPS_N;
    unsigned int s_a = lane & 1u;
    unsigned int s_c = lane >> 2;
    unsigned int a_lane_off = (lane & 15u) * 32u + (lane >> 4) * 16u;
    unsigned int b_lane_off = (lane & 7u) * ROWB + ((lane & 8u) ? 16u : 0u);

    unsigned int gc = 0;
    for (unsigned int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        unsigned int tile_n = tile % num_tiles_n;
        unsigned int tile_m = tile / num_tiles_n;
        unsigned int block_m0 = tile_m * BLOCK_M;
        unsigned int block_n0 = tile_n * BLOCK_N;
        unsigned int base_m = block_m0 + warp_m_idx * (MU * 16u);
        unsigned int base_n = block_n0 + warp_n_idx * (NU * 8u);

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

        for (unsigned int c = 0; c < num_kt; c++, gc++) {
            unsigned int buf = gc % STAGES;
            unsigned int ph  = (gc / STAGES) & 1u;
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

        const float* rs = reinterpret_cast<const float*>((size_t)row_scale_ptr);
        #pragma unroll
        for (unsigned int mu = 0; mu < MU; mu++) {
            unsigned int m_row_top = base_m + mu * 16u + (lane >> 2);
            unsigned int m_row_bot = m_row_top + 8u;
            #pragma unroll
            for (unsigned int nu = 0; nu < NU; nu++) {
                unsigned int batch_col0 = base_n + nu * 8u + ((lane & 3u) << 1);
                unsigned int batch_col1 = batch_col0 + 1u;
                bool v0 = batch_col0 < M_valid, v1 = batch_col1 < M_valid;
                float sc0 = global_scale * ((rs && v0) ? rs[batch_col0] : 1.0f);
                float sc1 = global_scale * ((rs && v1) ? rs[batch_col1] : 1.0f);
                if (m_row_top < N) {
                    if (v0) __stcs(out + (size_t)batch_col0 * N + m_row_top, SYN_TO_OUT(d[mu][nu][0] * sc0));
                    if (v1) __stcs(out + (size_t)batch_col1 * N + m_row_top, SYN_TO_OUT(d[mu][nu][1] * sc1));
                }
                if (m_row_bot < N) {
                    if (v0) __stcs(out + (size_t)batch_col0 * N + m_row_bot, SYN_TO_OUT(d[mu][nu][2] * sc0));
                    if (v1) __stcs(out + (size_t)batch_col1 * N + m_row_bot, SYN_TO_OUT(d[mu][nu][3] * sc1));
                }
            }
        }
    }
}
#undef FULL_A
#undef EMPTY_A

#define GN_NVFP4_FULL(NAME, WM, WN, MU, NU, ST, KCH, RDEC, RINC)                            \
    extern "C" __global__ __launch_bounds__((WM * WN + 4) * 32u, 1) void NAME(              \
        const void* w_desc, const void* x_desc, const void* sfa_desc, const void* sfb_desc, \
        syn_out_t* out, unsigned int N, unsigned int K,                                     \
        unsigned int sf_inner_dim_w, unsigned int sf_inner_dim_x, unsigned int BATCH,       \
        const void* out_desc, float global_scale, unsigned long long row_scale_ptr) {       \
        matmul_nvfp4_full_device<WM, WN, MU, NU, ST, KCH, RDEC, RINC, 0u>(                  \
            w_desc, x_desc, sfa_desc, sfb_desc, out, N, K, sf_inner_dim_w, sf_inner_dim_x,  \
            BATCH, out_desc, global_scale, row_scale_ptr);                                  \
    }

#define GN_NVFP4_FULL_SWZ(NAME, WM, WN, MU, NU, ST, KCH, RDEC, RINC, SWZ)                   \
    extern "C" __global__ __launch_bounds__((WM * WN + 4) * 32u, 1) void NAME(              \
        const void* w_desc, const void* x_desc, const void* sfa_desc, const void* sfb_desc, \
        syn_out_t* out, unsigned int N, unsigned int K,                                     \
        unsigned int sf_inner_dim_w, unsigned int sf_inner_dim_x, unsigned int BATCH,       \
        const void* out_desc, float global_scale, unsigned long long row_scale_ptr) {       \
        matmul_nvfp4_full_device<WM, WN, MU, NU, ST, KCH, RDEC, RINC, SWZ>(                 \
            w_desc, x_desc, sfa_desc, sfb_desc, out, N, K, sf_inner_dim_w, sf_inner_dim_x,  \
            BATCH, out_desc, global_scale, row_scale_ptr);                                  \
    }

GN_NVFP4_FULL(gn_nvfp4_full_128x128_s2, 2, 2, 4, 8, 2, 2, 24, 240)
GN_NVFP4_FULL(gn_nvfp4_full_128x128_c256_s4, 4, 2, 2, 8, 4, 2, 40, 232)

GN_NVFP4_FULL_SWZ(gn_nvfp4_full_128x128_c256_s4_swz, 4, 2, 2, 8, 4, 2, 40, 232, 64)
GN_NVFP4_FULL_SWZ(gn_nvfp4_full_128x64_s3_swz, 4, 2, 2, 4, 3, 2, 40, 232, 64)
GN_NVFP4_FULL_SWZ(gn_nvfp4_full_128x64_s4_swz, 4, 2, 2, 4, 4, 2, 40, 232, 64)
GN_NVFP4_FULL_SWZ(gn_nvfp4_full_128x128_c256_s3_swz, 4, 2, 2, 8, 3, 2, 40, 232, 64)

#define GN_NVFP4_FULL_SWZ_FUSED(NAME, WM, WN, MU, NU, ST, KCH, SWZ)                         \
    extern "C" __global__ __launch_bounds__(WM * WN * 32u, 1) void NAME(                    \
        const void* w_desc, const void* x_desc, const void* sfa_desc, const void* sfb_desc, \
        syn_out_t* out, unsigned int N, unsigned int K,                                     \
        unsigned int sf_inner_dim_w, unsigned int sf_inner_dim_x, unsigned int BATCH,       \
        const void* out_desc, float global_scale, unsigned long long row_scale_ptr) {       \
        matmul_nvfp4_full_device<WM, WN, MU, NU, ST, KCH, 0, 0, SWZ, 0u>(                   \
            w_desc, x_desc, sfa_desc, sfb_desc, out, N, K, sf_inner_dim_w, sf_inner_dim_x,  \
            BATCH, out_desc, global_scale, row_scale_ptr);                                  \
    }

GN_NVFP4_FULL_SWZ_FUSED(gn_nvfp4_full_128x256_s3_swz, 2, 4, 4, 8, 3, 2, 64)
GN_NVFP4_FULL_SWZ(gn_nvfp4_full_256x128_s3_swz, 4, 2, 4, 8, 3, 2, 40, 232, 64)

#define GN_NVFP4_FULL_SWZ_FUSED_ROT(NAME, WM, WN, MU, NU, ST, KCH, SWZ)                     \
    extern "C" __global__ __launch_bounds__(WM * WN * 32u, 1) void NAME(                    \
        const void* w_desc, const void* x_desc, const void* sfa_desc, const void* sfb_desc, \
        syn_out_t* out, unsigned int N, unsigned int K,                                     \
        unsigned int sf_inner_dim_w, unsigned int sf_inner_dim_x, unsigned int BATCH,       \
        const void* out_desc, float global_scale, unsigned long long row_scale_ptr) {       \
        matmul_nvfp4_full_device<WM, WN, MU, NU, ST, KCH, 0, 0, SWZ, 0u, 1u>(               \
            w_desc, x_desc, sfa_desc, sfb_desc, out, N, K, sf_inner_dim_w, sf_inner_dim_x,  \
            BATCH, out_desc, global_scale, row_scale_ptr);                                  \
    }

#define GN_NVFP4_FULL_SWZ_DROT(NAME, WM, WN, MU, NU, ST, KCH, RDEC, RINC, SWZ)              \
    extern "C" __global__ __launch_bounds__((WM * WN + 4) * 32u, 1) void NAME(              \
        const void* w_desc, const void* x_desc, const void* sfa_desc, const void* sfb_desc, \
        syn_out_t* out, unsigned int N, unsigned int K,                                     \
        unsigned int sf_inner_dim_w, unsigned int sf_inner_dim_x, unsigned int BATCH,       \
        const void* out_desc, float global_scale, unsigned long long row_scale_ptr) {       \
        matmul_nvfp4_full_device<WM, WN, MU, NU, ST, KCH, RDEC, RINC, SWZ, 4u, 1u>(         \
            w_desc, x_desc, sfa_desc, sfb_desc, out, N, K, sf_inner_dim_w, sf_inner_dim_x,  \
            BATCH, out_desc, global_scale, row_scale_ptr);                                  \
    }

GN_NVFP4_FULL_SWZ_FUSED_ROT(gn_nvfp4_full_128x256_s3_swz_rot, 2, 4, 4, 8, 3, 2, 64)
GN_NVFP4_FULL_SWZ_DROT(gn_nvfp4_full_128x128_c256_s4_swz_drot, 4, 2, 2, 8, 4, 2, 40, 232, 64)

GN_NVFP4_FULL_SWZ_DROT(gn_nvfp4_full_128x256_s3_swz_drot, 2, 4, 4, 8, 3, 2, 40, 232, 64)
#define GN_NVFP4_FULL_PERSIST_SWZ(NAME, WM, WN, MU, NU, ST, KCH, RDEC, RINC, SWZ)            \
    extern "C" __global__ __launch_bounds__((WM * WN + 4) * 32u, 1) void NAME(              \
        const void* w_desc, const void* x_desc, const void* sfa_desc, const void* sfb_desc, \
        syn_out_t* out, unsigned int N, unsigned int K, unsigned int batch,                 \
        unsigned int sf_inner_dim_w, unsigned int sf_inner_dim_x,                           \
        unsigned int M_valid, float global_scale, unsigned long long row_scale_ptr) {       \
        matmul_nvfp4_full_persistent_device<WM, WN, MU, NU, ST, KCH, RDEC, RINC, SWZ>(      \
            w_desc, x_desc, sfa_desc, sfb_desc, out, N, K, batch,                           \
            sf_inner_dim_w, sf_inner_dim_x, M_valid, global_scale, row_scale_ptr);          \
    }

GN_NVFP4_FULL_PERSIST_SWZ(gn_nvfp4_full_persist_c256_s4_swz, 4, 2, 2, 8, 4, 2, 40, 232, 64)
GN_NVFP4_FULL_PERSIST_SWZ(gn_nvfp4_full_persist_c256_s3_swz, 4, 2, 2, 8, 3, 2, 40, 232, 64)
