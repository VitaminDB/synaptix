#define BM 16
#define BN 32
#define HD_WMMA 256
#define N_WARPS 4
#define WMMA_BLOCK_D 128

__device__ __forceinline__ unsigned int fa_smem_ptr(const void* ptr) {
    unsigned int smem_ptr;
    asm("{ .reg .u64 smem_ptr; cvta.to.shared.u64 smem_ptr, %1;"
        " cvt.u32.u64 %0, smem_ptr; }"
        : "=r"(smem_ptr) : "l"(ptr));
    return smem_ptr;
}

__device__ __forceinline__ void fa_cp_async_16(unsigned int smem_dst, const void* gmem_src) {

    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n"
                 :: "r"(smem_dst), "l"(gmem_src));
}

__device__ __forceinline__ void fa_cp_async_16_zero(unsigned int smem_dst) {

    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, 0;\n"
                 :: "r"(smem_dst), "l"((const void*)nullptr));
}

__device__ __forceinline__ void fa_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n");
}

#define FA_CP_ASYNC_WAIT_GROUP(N) \
    asm volatile("cp.async.wait_group " #N ";\n")

__device__ __forceinline__ void fa_mma_m16n8k16(
    float& d0, float& d1, float& d2, float& d3,
    unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
    unsigned int b0, unsigned int b1,
    float c0, float c1, float c2, float c3
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3)
    );
}

__device__ __forceinline__ unsigned int fa_pack_h2(__half a, __half b) {
    union { __half2 h; unsigned int u; } x;
    x.h = __halves2half2(a, b);
    return x.u;
}

__device__ __forceinline__ unsigned int fa_load_h2_smem(const __half* p) {
    union { __half2 h; unsigned int u; } x;
    x.h = *reinterpret_cast<const __half2*>(p);
    return x.u;
}

__global__ void flash_attn2_fwd_f16_wmma(
    const __half* __restrict__ q,
    const __half* __restrict__ k,
    const __half* __restrict__ v,
    __half* __restrict__       out,
    float scale,
    unsigned int B, unsigned int nh, unsigned int nkv,
    unsigned int T_chunk, unsigned int T_cache, unsigned int hd_param,
    unsigned int n_rep,
    unsigned int q_pos_base,
    int causal,
    unsigned int t_stride,
    const unsigned int* __restrict__ T_cache_ptr
) {

    constexpr int HD = HD_WMMA;

    unsigned int bh     = blockIdx.x;
    unsigned int b      = bh / nh;
    unsigned int h      = bh % nh;
    unsigned int q_tile = blockIdx.y;
    unsigned int tid    = threadIdx.x;
    int warp_id = (int)(tid >> 5);
    int lane    = (int)(tid & 31);

    if (b >= B) return;
    unsigned int q_base = q_tile * BM;
    if (q_base >= T_chunk) return;
    int q_count = (int)((T_chunk - q_base) < BM ? (T_chunk - q_base) : BM);

    if (T_cache_ptr != nullptr) {
        __shared__ unsigned int T_cache_sh;
        if (tid == 0) T_cache_sh = *T_cache_ptr;
        __syncthreads();
        T_cache = T_cache_sh;
    }

    unsigned int kv_h = h / n_rep;
    unsigned int t_stride_eff = (t_stride > 0) ? t_stride : T_cache;
    size_t kv_base_offset = ((size_t)b * nkv + kv_h) * (size_t)t_stride_eff * HD;
    size_t q_base_offset  = ((size_t)b * nh + h) * (size_t)T_chunk * HD;

    extern __shared__ unsigned char smem[];
    __half* q_sm  = (__half*)smem;
    __half* k_sm0 = q_sm + BM * HD;
    __half* v_sm0 = k_sm0 + BN * HD;
    __half* k_sm1 = v_sm0 + BN * HD;
    __half* v_sm1 = k_sm1 + BN * HD;
    float*  s_f32 = (float*)(v_sm1 + BN * HD);
    __half* p_sm  = (__half*)(s_f32 + BM * BN);
    float*  m_sm  = (float*)(p_sm + BM * BN);
    float*  l_sm  = m_sm + BM;
    float*  alpha_sm = l_sm + BM;

    __half* k_sm_pp[2] = { k_sm0, k_sm1 };
    __half* v_sm_pp[2] = { v_sm0, v_sm1 };

    {
        for (int pass = 0; pass < 16; ++pass) {
            int linear = pass * WMMA_BLOCK_D + (int)tid;
            int r = linear / (HD / 2);
            int d_h2 = linear % (HD / 2);
            int d = d_h2 * 2;
            __half v0, v1;
            if (r < q_count) {
                size_t off = q_base_offset + (size_t)(q_base + r) * HD + d;
                v0 = q[off];
                v1 = q[off + 1];
            } else {
                v0 = __float2half(0.0f);
                v1 = __float2half(0.0f);
            }
            q_sm[r * HD + d]     = v0;
            q_sm[r * HD + d + 1] = v1;
        }
    }

    if (tid < BM) {
        m_sm[tid] = FA_NEG_INF;
        l_sm[tid] = 0.0f;
    }

    auto issue_kv_load = [&](int kv_block_idx, int slot) {
        int kv_base_local = kv_block_idx * BN;
        __half* k_dst = k_sm_pp[slot];
        __half* v_dst = v_sm_pp[slot];
        for (int pass = 0; pass < 8; ++pass) {
            int chunk = pass * WMMA_BLOCK_D + (int)tid;
            int kv_t_local = chunk / (HD / 8);
            int d_chunk    = chunk % (HD / 8);
            int d = d_chunk * 8;
            unsigned int k_smem = fa_smem_ptr(k_dst + kv_t_local * HD + d);
            unsigned int v_smem = fa_smem_ptr(v_dst + kv_t_local * HD + d);
            int kv_t = kv_base_local + kv_t_local;
            if ((unsigned)kv_t < T_cache) {
                fa_cp_async_16(k_smem, &k[kv_base_offset + (size_t)kv_t * HD + d]);
                fa_cp_async_16(v_smem, &v[kv_base_offset + (size_t)kv_t * HD + d]);
            } else {
                fa_cp_async_16_zero(k_smem);
                fa_cp_async_16_zero(v_smem);
            }
        }
        fa_cp_async_commit();
    };

    int n_kv_blocks = (int)((T_cache + BN - 1) / BN);
    issue_kv_load(0, 0);
    __syncthreads();

    unsigned int q_frag[16][4];
    {
        int row_lo = lane / 4;
        int row_hi = row_lo + 8;
        int col_lo = (lane % 4) * 2;
        int col_hi = col_lo + 8;
        #pragma unroll
        for (int k_step = 0; k_step < 16; ++k_step) {
            int base_k = k_step * 16;
            const __half* p_row_lo = q_sm + row_lo * HD + base_k;
            const __half* p_row_hi = q_sm + row_hi * HD + base_k;
            q_frag[k_step][0] = fa_load_h2_smem(p_row_lo + col_lo);
            q_frag[k_step][1] = fa_load_h2_smem(p_row_hi + col_lo);
            q_frag[k_step][2] = fa_load_h2_smem(p_row_lo + col_hi);
            q_frag[k_step][3] = fa_load_h2_smem(p_row_hi + col_hi);
        }
    }

    float acc[8][4];
    #pragma unroll
    for (int n = 0; n < 8; ++n) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) acc[n][r] = 0.0f;
    }

    for (int kv_block = 0; kv_block < n_kv_blocks; ++kv_block) {

        if (kv_block + 1 < n_kv_blocks) {
            issue_kv_load(kv_block + 1, (kv_block + 1) & 1);
            FA_CP_ASYNC_WAIT_GROUP(1);
        } else {
            FA_CP_ASYNC_WAIT_GROUP(0);
        }
        __syncthreads();

        int slot = kv_block & 1;
        __half* k_tile = k_sm_pp[slot];
        __half* v_tile = v_sm_pp[slot];

        int kv_base_local = kv_block * BN;
        int rem = (int)T_cache - kv_base_local;
        int kv_count_local = rem < BN ? rem : BN;

        float s_frag[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

        int col_n_idx = lane / 4;
        int row_k_lo  = (lane % 4) * 2;
        int kv_col    = warp_id * 8 + col_n_idx;

        #pragma unroll
        for (int k_step = 0; k_step < 16; ++k_step) {
            int base_k = k_step * 16;
            const __half* k_row = k_tile + kv_col * HD + base_k;
            unsigned int b0 = fa_load_h2_smem(k_row + row_k_lo);
            unsigned int b1 = fa_load_h2_smem(k_row + row_k_lo + 8);
            float d0, d1, d2, d3;
            fa_mma_m16n8k16(
                d0, d1, d2, d3,
                q_frag[k_step][0], q_frag[k_step][1],
                q_frag[k_step][2], q_frag[k_step][3],
                b0, b1,
                s_frag[0], s_frag[1], s_frag[2], s_frag[3]
            );
            s_frag[0] = d0; s_frag[1] = d1; s_frag[2] = d2; s_frag[3] = d3;
        }

        {
            int row_lo = lane / 4;
            int row_hi = row_lo + 8;
            int col_a  = warp_id * 8 + (lane % 4) * 2;
            int col_b  = col_a + 1;
            int q_pos_lo = (int)q_pos_base + (int)q_base + row_lo;
            int q_pos_hi = (int)q_pos_base + (int)q_base + row_hi;

            auto apply_mask = [&](float s, int q_row_idx, int q_pos, int kv_col) {
                if (q_row_idx >= q_count) return FA_NEG_INF;
                if (kv_col >= kv_count_local) return FA_NEG_INF;
                if (causal && kv_col + kv_base_local > q_pos) return FA_NEG_INF;
                return s * scale;
            };
            s_frag[0] = apply_mask(s_frag[0], row_lo, q_pos_lo, col_a);
            s_frag[1] = apply_mask(s_frag[1], row_lo, q_pos_lo, col_b);
            s_frag[2] = apply_mask(s_frag[2], row_hi, q_pos_hi, col_a);
            s_frag[3] = apply_mask(s_frag[3], row_hi, q_pos_hi, col_b);
        }

        {
            int row_lo = lane / 4;
            int row_hi = row_lo + 8;
            int col_a  = warp_id * 8 + (lane % 4) * 2;
            int col_b  = col_a + 1;
            s_f32[row_lo * BN + col_a] = s_frag[0];
            s_f32[row_lo * BN + col_b] = s_frag[1];
            s_f32[row_hi * BN + col_a] = s_frag[2];
            s_f32[row_hi * BN + col_b] = s_frag[3];
        }
        __syncthreads();

        if (warp_id == 0 && lane < BM) {
            int r = lane;
            float row[BN];
            #pragma unroll
            for (int j = 0; j < BN; ++j) row[j] = s_f32[r * BN + j];

            float m_block = FA_NEG_INF;
            #pragma unroll
            for (int j = 0; j < BN; ++j) {
                if (row[j] > m_block) m_block = row[j];
            }

            float m_curr = m_sm[r];
            float m_new = (m_block > m_curr) ? m_block : m_curr;

            float alpha;
            if (!fa_is_finite(m_curr)) {
                alpha = 0.0f;
            } else if (!fa_is_finite(m_new)) {
                alpha = 1.0f;
            } else {
                alpha = expf(m_curr - m_new);
            }

            float row_sum = 0.0f;
            #pragma unroll
            for (int j = 0; j < BN; ++j) {
                float p;
                if (!fa_is_finite(m_new) || row[j] == FA_NEG_INF) {
                    p = 0.0f;
                } else {
                    p = expf(row[j] - m_new);
                }
                row[j] = p;
                row_sum += p;
            }

            float l_curr = l_sm[r];
            float l_new = l_curr * alpha + row_sum;
            m_sm[r] = m_new;
            l_sm[r] = l_new;
            alpha_sm[r] = alpha;

            #pragma unroll
            for (int j = 0; j < BN; ++j) {
                p_sm[r * BN + j] = __float2half(row[j]);
            }
        }
        __syncthreads();

        {
            int row_lo = lane / 4;
            int row_hi = row_lo + 8;
            float alpha_lo = alpha_sm[row_lo];
            float alpha_hi = alpha_sm[row_hi];
            #pragma unroll
            for (int n = 0; n < 8; ++n) {
                acc[n][0] *= alpha_lo;
                acc[n][1] *= alpha_lo;
                acc[n][2] *= alpha_hi;
                acc[n][3] *= alpha_hi;
            }
        }

        {
            int row_lo = lane / 4;
            int row_hi = row_lo + 8;
            int col_lo = (lane % 4) * 2;
            int col_hi = col_lo + 8;
            int v_col_n = lane / 4;
            int v_row_k_lo = (lane % 4) * 2;

            #pragma unroll
            for (int k_step = 0; k_step < 2; ++k_step) {
                int base_k = k_step * 16;
                unsigned int a0 = fa_load_h2_smem(p_sm + row_lo * BN + base_k + col_lo);
                unsigned int a1 = fa_load_h2_smem(p_sm + row_hi * BN + base_k + col_lo);
                unsigned int a2 = fa_load_h2_smem(p_sm + row_lo * BN + base_k + col_hi);
                unsigned int a3 = fa_load_h2_smem(p_sm + row_hi * BN + base_k + col_hi);

                #pragma unroll
                for (int n = 0; n < 8; ++n) {
                    int n_col = warp_id * 64 + n * 8 + v_col_n;
                    int k0 = base_k + v_row_k_lo;
                    int k1 = k0 + 1;
                    int k8 = k0 + 8;
                    int k9 = k1 + 8;

                    __half v0 = v_tile[k0 * HD + n_col];
                    __half v1 = v_tile[k1 * HD + n_col];
                    __half v8 = v_tile[k8 * HD + n_col];
                    __half v9 = v_tile[k9 * HD + n_col];
                    unsigned int b0 = fa_pack_h2(v0, v1);
                    unsigned int b1 = fa_pack_h2(v8, v9);

                    float d0, d1, d2, d3;
                    fa_mma_m16n8k16(
                        d0, d1, d2, d3,
                        a0, a1, a2, a3,
                        b0, b1,
                        acc[n][0], acc[n][1], acc[n][2], acc[n][3]
                    );
                    acc[n][0] = d0; acc[n][1] = d1; acc[n][2] = d2; acc[n][3] = d3;
                }
            }
        }
        __syncthreads();
    }

    {
        int row_lo = lane / 4;
        int row_hi = row_lo + 8;
        int col_lo = (lane % 4) * 2;
        int col_hi = col_lo + 1;

        float l_lo = l_sm[row_lo];
        float l_hi = l_sm[row_hi];
        float inv_lo = (l_lo > 0.0f) ? 1.0f / l_lo : 0.0f;
        float inv_hi = (l_hi > 0.0f) ? 1.0f / l_hi : 0.0f;

        bool row_lo_valid = row_lo < q_count;
        bool row_hi_valid = row_hi < q_count;

        #pragma unroll
        for (int n = 0; n < 8; ++n) {
            int d_lo = warp_id * 64 + n * 8 + col_lo;
            int d_hi = warp_id * 64 + n * 8 + col_hi;
            if (row_lo_valid) {
                out[q_base_offset + (size_t)(q_base + row_lo) * HD + d_lo]
                    = __float2half(acc[n][0] * inv_lo);
                out[q_base_offset + (size_t)(q_base + row_lo) * HD + d_hi]
                    = __float2half(acc[n][1] * inv_lo);
            }
            if (row_hi_valid) {
                out[q_base_offset + (size_t)(q_base + row_hi) * HD + d_lo]
                    = __float2half(acc[n][2] * inv_hi);
                out[q_base_offset + (size_t)(q_base + row_hi) * HD + d_hi]
                    = __float2half(acc[n][3] * inv_hi);
            }
        }
    }
}

__global__ void flash_attn2_fwd_f16_wmma_split(
    const __half* __restrict__ q,
    const __half* __restrict__ k,
    const __half* __restrict__ v,
    float* __restrict__ partial_acc,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    float scale,
    unsigned int B, unsigned int nh, unsigned int nkv,
    unsigned int T_chunk, unsigned int T_cache, unsigned int hd_param,
    unsigned int n_rep,
    unsigned int q_pos_base,
    int causal,
    unsigned int split_k,
    unsigned int t_stride,
    const unsigned int* __restrict__ T_cache_ptr
) {
    constexpr int HD = HD_WMMA;

    unsigned int bh       = blockIdx.x;
    unsigned int b        = bh / nh;
    unsigned int h        = bh % nh;
    unsigned int q_tile   = blockIdx.y;
    unsigned int split_id = blockIdx.z;
    unsigned int tid      = threadIdx.x;
    int warp_id = (int)(tid >> 5);
    int lane    = (int)(tid & 31);

    if (b >= B || split_id >= split_k) return;
    unsigned int q_base = q_tile * BM;
    if (q_base >= T_chunk) return;
    int q_count = (int)((T_chunk - q_base) < BM ? (T_chunk - q_base) : BM);

    if (T_cache_ptr != nullptr) {
        __shared__ unsigned int T_cache_sh;
        if (tid == 0) T_cache_sh = *T_cache_ptr;
        __syncthreads();
        T_cache = T_cache_sh;
    }

    unsigned int split_size = (T_cache + split_k - 1) / split_k;
    unsigned int kv_start   = split_id * split_size;
    unsigned int kv_end_unb = kv_start + split_size;
    unsigned int kv_end     = (kv_end_unb < T_cache) ? kv_end_unb : T_cache;

    auto write_partial_empty = [&]() {
        if (warp_id == 0 && lane < (unsigned)q_count) {
            int r = lane;
            size_t pidx = (((size_t)b * nh + h) * T_chunk + (q_base + r)) * split_k
                        + split_id;
            partial_m[pidx] = FA_NEG_INF;
            partial_l[pidx] = 0.0f;
        }
        for (int r = 0; r < q_count; ++r) {
            size_t pidx = (((size_t)b * nh + h) * T_chunk + (q_base + r)) * split_k
                        + split_id;
            #pragma unroll
            for (int dp = 0; dp < HD / WMMA_BLOCK_D; ++dp) {
                int d = (int)tid + dp * WMMA_BLOCK_D;
                if (d < HD) {
                    partial_acc[pidx * HD + d] = 0.0f;
                }
            }
        }
    };

    if (kv_start >= kv_end) {
        write_partial_empty();
        return;
    }

    unsigned int kv_h = h / n_rep;
    unsigned int t_stride_eff = (t_stride > 0) ? t_stride : T_cache;
    size_t kv_base_offset = ((size_t)b * nkv + kv_h) * (size_t)t_stride_eff * HD;

    extern __shared__ unsigned char smem[];
    __half* q_sm  = (__half*)smem;
    __half* k_sm0 = q_sm + BM * HD;
    __half* v_sm0 = k_sm0 + BN * HD;
    __half* k_sm1 = v_sm0 + BN * HD;
    __half* v_sm1 = k_sm1 + BN * HD;
    float*  s_f32 = (float*)(v_sm1 + BN * HD);
    __half* p_sm  = (__half*)(s_f32 + BM * BN);
    float*  m_sm  = (float*)(p_sm + BM * BN);
    float*  l_sm  = m_sm + BM;
    float*  alpha_sm = l_sm + BM;

    __half* k_sm_pp[2] = { k_sm0, k_sm1 };
    __half* v_sm_pp[2] = { v_sm0, v_sm1 };

    {
        size_t q_base_offset = ((size_t)b * nh + h) * (size_t)T_chunk * HD;
        for (int pass = 0; pass < 16; ++pass) {
            int linear = pass * WMMA_BLOCK_D + (int)tid;
            int r = linear / (HD / 2);
            int d_h2 = linear % (HD / 2);
            int d = d_h2 * 2;
            __half v0, v1;
            if (r < q_count) {
                size_t off = q_base_offset + (size_t)(q_base + r) * HD + d;
                v0 = q[off];
                v1 = q[off + 1];
            } else {
                v0 = __float2half(0.0f);
                v1 = __float2half(0.0f);
            }
            q_sm[r * HD + d]     = v0;
            q_sm[r * HD + d + 1] = v1;
        }
    }

    if (tid < BM) {
        m_sm[tid] = FA_NEG_INF;
        l_sm[tid] = 0.0f;
    }

    auto issue_kv_load = [&](int kv_block_idx, int slot) {
        int kv_base_local = (int)kv_start + kv_block_idx * BN;
        __half* k_dst = k_sm_pp[slot];
        __half* v_dst = v_sm_pp[slot];
        for (int pass = 0; pass < 8; ++pass) {
            int chunk = pass * WMMA_BLOCK_D + (int)tid;
            int kv_t_local = chunk / (HD / 8);
            int d_chunk    = chunk % (HD / 8);
            int d = d_chunk * 8;
            unsigned int k_smem = fa_smem_ptr(k_dst + kv_t_local * HD + d);
            unsigned int v_smem = fa_smem_ptr(v_dst + kv_t_local * HD + d);
            int kv_t = kv_base_local + kv_t_local;

            if ((unsigned)kv_t < kv_end) {
                fa_cp_async_16(k_smem, &k[kv_base_offset + (size_t)kv_t * HD + d]);
                fa_cp_async_16(v_smem, &v[kv_base_offset + (size_t)kv_t * HD + d]);
            } else {
                fa_cp_async_16_zero(k_smem);
                fa_cp_async_16_zero(v_smem);
            }
        }
        fa_cp_async_commit();
    };

    int n_kv_blocks = (int)((kv_end - kv_start + BN - 1) / BN);
    issue_kv_load(0, 0);
    __syncthreads();

    unsigned int q_frag[16][4];
    {
        int row_lo = lane / 4;
        int row_hi = row_lo + 8;
        int col_lo = (lane % 4) * 2;
        int col_hi = col_lo + 8;
        #pragma unroll
        for (int k_step = 0; k_step < 16; ++k_step) {
            int base_k = k_step * 16;
            const __half* p_row_lo = q_sm + row_lo * HD + base_k;
            const __half* p_row_hi = q_sm + row_hi * HD + base_k;
            q_frag[k_step][0] = fa_load_h2_smem(p_row_lo + col_lo);
            q_frag[k_step][1] = fa_load_h2_smem(p_row_hi + col_lo);
            q_frag[k_step][2] = fa_load_h2_smem(p_row_lo + col_hi);
            q_frag[k_step][3] = fa_load_h2_smem(p_row_hi + col_hi);
        }
    }

    float acc[8][4];
    #pragma unroll
    for (int n = 0; n < 8; ++n) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) acc[n][r] = 0.0f;
    }

    for (int kv_block = 0; kv_block < n_kv_blocks; ++kv_block) {
        if (kv_block + 1 < n_kv_blocks) {
            issue_kv_load(kv_block + 1, (kv_block + 1) & 1);
            FA_CP_ASYNC_WAIT_GROUP(1);
        } else {
            FA_CP_ASYNC_WAIT_GROUP(0);
        }
        __syncthreads();

        int slot = kv_block & 1;
        __half* k_tile = k_sm_pp[slot];
        __half* v_tile = v_sm_pp[slot];

        int kv_base_local = (int)kv_start + kv_block * BN;
        int rem = (int)kv_end - kv_base_local;
        int kv_count_local = rem < BN ? rem : BN;

        float s_frag[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

        int col_n_idx = lane / 4;
        int row_k_lo  = (lane % 4) * 2;
        int kv_col    = warp_id * 8 + col_n_idx;

        #pragma unroll
        for (int k_step = 0; k_step < 16; ++k_step) {
            int base_k = k_step * 16;
            const __half* k_row = k_tile + kv_col * HD + base_k;
            unsigned int b0 = fa_load_h2_smem(k_row + row_k_lo);
            unsigned int b1 = fa_load_h2_smem(k_row + row_k_lo + 8);
            float d0, d1, d2, d3;
            fa_mma_m16n8k16(
                d0, d1, d2, d3,
                q_frag[k_step][0], q_frag[k_step][1],
                q_frag[k_step][2], q_frag[k_step][3],
                b0, b1,
                s_frag[0], s_frag[1], s_frag[2], s_frag[3]
            );
            s_frag[0] = d0; s_frag[1] = d1; s_frag[2] = d2; s_frag[3] = d3;
        }

        {
            int row_lo = lane / 4;
            int row_hi = row_lo + 8;
            int col_a  = warp_id * 8 + (lane % 4) * 2;
            int col_b  = col_a + 1;
            int q_pos_lo = (int)q_pos_base + (int)q_base + row_lo;
            int q_pos_hi = (int)q_pos_base + (int)q_base + row_hi;

            auto apply_mask = [&](float s, int q_row_idx, int q_pos, int kv_col_idx) {
                if (q_row_idx >= q_count) return FA_NEG_INF;
                if (kv_col_idx >= kv_count_local) return FA_NEG_INF;
                int kv_t = kv_base_local + kv_col_idx;
                if (causal && kv_t > q_pos) return FA_NEG_INF;
                return s * scale;
            };
            s_frag[0] = apply_mask(s_frag[0], row_lo, q_pos_lo, col_a);
            s_frag[1] = apply_mask(s_frag[1], row_lo, q_pos_lo, col_b);
            s_frag[2] = apply_mask(s_frag[2], row_hi, q_pos_hi, col_a);
            s_frag[3] = apply_mask(s_frag[3], row_hi, q_pos_hi, col_b);
        }

        {
            int row_lo = lane / 4;
            int row_hi = row_lo + 8;
            int col_a  = warp_id * 8 + (lane % 4) * 2;
            int col_b  = col_a + 1;
            s_f32[row_lo * BN + col_a] = s_frag[0];
            s_f32[row_lo * BN + col_b] = s_frag[1];
            s_f32[row_hi * BN + col_a] = s_frag[2];
            s_f32[row_hi * BN + col_b] = s_frag[3];
        }
        __syncthreads();

        if (warp_id == 0 && lane < BM) {
            int r = lane;
            float row[BN];
            #pragma unroll
            for (int j = 0; j < BN; ++j) row[j] = s_f32[r * BN + j];

            float m_block = FA_NEG_INF;
            #pragma unroll
            for (int j = 0; j < BN; ++j) {
                if (row[j] > m_block) m_block = row[j];
            }

            float m_curr = m_sm[r];
            float m_new = (m_block > m_curr) ? m_block : m_curr;

            float alpha;
            if (!fa_is_finite(m_curr)) {
                alpha = 0.0f;
            } else if (!fa_is_finite(m_new)) {
                alpha = 1.0f;
            } else {
                alpha = expf(m_curr - m_new);
            }

            float row_sum = 0.0f;
            #pragma unroll
            for (int j = 0; j < BN; ++j) {
                float p;
                if (!fa_is_finite(m_new) || row[j] == FA_NEG_INF) {
                    p = 0.0f;
                } else {
                    p = expf(row[j] - m_new);
                }
                row[j] = p;
                row_sum += p;
            }

            float l_curr = l_sm[r];
            float l_new = l_curr * alpha + row_sum;
            m_sm[r] = m_new;
            l_sm[r] = l_new;
            alpha_sm[r] = alpha;

            #pragma unroll
            for (int j = 0; j < BN; ++j) {
                p_sm[r * BN + j] = __float2half(row[j]);
            }
        }
        __syncthreads();

        {
            int row_lo = lane / 4;
            int row_hi = row_lo + 8;
            float alpha_lo = alpha_sm[row_lo];
            float alpha_hi = alpha_sm[row_hi];
            #pragma unroll
            for (int n = 0; n < 8; ++n) {
                acc[n][0] *= alpha_lo;
                acc[n][1] *= alpha_lo;
                acc[n][2] *= alpha_hi;
                acc[n][3] *= alpha_hi;
            }
        }

        {
            int row_lo = lane / 4;
            int row_hi = row_lo + 8;
            int col_lo = (lane % 4) * 2;
            int col_hi = col_lo + 8;
            int v_col_n = lane / 4;
            int v_row_k_lo = (lane % 4) * 2;

            #pragma unroll
            for (int k_step = 0; k_step < 2; ++k_step) {
                int base_k = k_step * 16;
                unsigned int a0 = fa_load_h2_smem(p_sm + row_lo * BN + base_k + col_lo);
                unsigned int a1 = fa_load_h2_smem(p_sm + row_hi * BN + base_k + col_lo);
                unsigned int a2 = fa_load_h2_smem(p_sm + row_lo * BN + base_k + col_hi);
                unsigned int a3 = fa_load_h2_smem(p_sm + row_hi * BN + base_k + col_hi);

                #pragma unroll
                for (int n = 0; n < 8; ++n) {
                    int n_col = warp_id * 64 + n * 8 + v_col_n;
                    int k0 = base_k + v_row_k_lo;
                    int k1 = k0 + 1;
                    int k8 = k0 + 8;
                    int k9 = k1 + 8;
                    __half v0 = v_tile[k0 * HD + n_col];
                    __half v1 = v_tile[k1 * HD + n_col];
                    __half v8 = v_tile[k8 * HD + n_col];
                    __half v9 = v_tile[k9 * HD + n_col];
                    unsigned int b0 = fa_pack_h2(v0, v1);
                    unsigned int b1 = fa_pack_h2(v8, v9);

                    float d0, d1, d2, d3;
                    fa_mma_m16n8k16(
                        d0, d1, d2, d3,
                        a0, a1, a2, a3,
                        b0, b1,
                        acc[n][0], acc[n][1], acc[n][2], acc[n][3]
                    );
                    acc[n][0] = d0; acc[n][1] = d1; acc[n][2] = d2; acc[n][3] = d3;
                }
            }
        }
        __syncthreads();
    }

    {
        int row_lo = lane / 4;
        int row_hi = row_lo + 8;
        int col_lo = (lane % 4) * 2;
        int col_hi = col_lo + 1;
        bool row_lo_valid = row_lo < q_count;
        bool row_hi_valid = row_hi < q_count;

        size_t pidx_lo = (((size_t)b * nh + h) * T_chunk + (q_base + row_lo))
                       * split_k + split_id;
        size_t pidx_hi = (((size_t)b * nh + h) * T_chunk + (q_base + row_hi))
                       * split_k + split_id;

        #pragma unroll
        for (int n = 0; n < 8; ++n) {
            int d_lo = warp_id * 64 + n * 8 + col_lo;
            int d_hi = warp_id * 64 + n * 8 + col_hi;
            if (row_lo_valid) {
                partial_acc[pidx_lo * HD + d_lo] = acc[n][0];
                partial_acc[pidx_lo * HD + d_hi] = acc[n][1];
            }
            if (row_hi_valid) {
                partial_acc[pidx_hi * HD + d_lo] = acc[n][2];
                partial_acc[pidx_hi * HD + d_hi] = acc[n][3];
            }
        }
    }

    if (warp_id == 0 && lane < (unsigned)q_count) {
        int r = lane;
        size_t pidx = (((size_t)b * nh + h) * T_chunk + (q_base + r)) * split_k
                    + split_id;
        partial_m[pidx] = m_sm[r];
        partial_l[pidx] = l_sm[r];
    }
}

}
