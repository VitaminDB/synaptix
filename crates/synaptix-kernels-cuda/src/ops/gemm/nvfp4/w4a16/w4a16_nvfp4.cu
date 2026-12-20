#include <cuda_fp16.h>
#include <cuda_bf16.h>

#ifdef SYN_OUT_BF16
typedef __nv_bfloat16 syn_out_t;
#define SYN_TO_OUT(v) __float2bfloat16(v)
#else
typedef __half syn_out_t;
#define SYN_TO_OUT(v) __float2half(v)
#endif

__device__ __forceinline__ float e4m3_to_f32(unsigned char byte) {
    unsigned short hb = (unsigned short)(((byte & 0x80u) << 8) | ((byte & 0x7Fu) << 7));
    return __half2float(__ushort_as_half(hb)) * 256.0f;
}

__device__ __forceinline__ unsigned int e2m1_to_bf16_u16(unsigned int nib) {
    unsigned int m = nib & 7u;
    unsigned int v = (m == 0u) ? 0u : ((m + 0xFCu - (m == 1u)) << 6);
    return v | ((nib & 8u) << 12);
}

__device__ __forceinline__ unsigned int e2m1x2_to_bf16x2(unsigned int b) {
    return e2m1_to_bf16_u16(b & 0xFu) | (e2m1_to_bf16_u16((b >> 4) & 0xFu) << 16);
}

__device__ __forceinline__ float e2m1_to_f32(unsigned int nib) {
    unsigned int m = nib & 7u;
    unsigned int v = (m == 0u) ? 0u : ((m + 0xFCu - (m == 1u)) << 22);
    return __uint_as_float(v | ((nib & 8u) << 28));
}

__device__ __forceinline__ size_t scale_row_base(unsigned int row, unsigned int sf_inner) {
    unsigned int tile_row = row >> 7;
    unsigned int lo = row & 127u;
    return (size_t)tile_row * sf_inner * 128u + (lo & 31u) * 16u + (lo >> 5) * 4u;
}

__device__ __forceinline__ float dot8_fp4_bf16(unsigned int w, uint4 xv) {
    float acc = 0.0f;
    unsigned int x0 = xv.x, x1 = xv.y, x2 = xv.z, x3 = xv.w;
    acc = fmaf(e2m1_to_f32(w & 0xFu), __uint_as_float(x0 << 16), acc);
    acc = fmaf(e2m1_to_f32((w >> 4) & 0xFu), __uint_as_float(x0 & 0xFFFF0000u), acc);
    acc = fmaf(e2m1_to_f32((w >> 8) & 0xFu), __uint_as_float(x1 << 16), acc);
    acc = fmaf(e2m1_to_f32((w >> 12) & 0xFu), __uint_as_float(x1 & 0xFFFF0000u), acc);
    acc = fmaf(e2m1_to_f32((w >> 16) & 0xFu), __uint_as_float(x2 << 16), acc);
    acc = fmaf(e2m1_to_f32((w >> 20) & 0xFu), __uint_as_float(x2 & 0xFFFF0000u), acc);
    acc = fmaf(e2m1_to_f32((w >> 24) & 0xFu), __uint_as_float(x3 << 16), acc);
    acc = fmaf(e2m1_to_f32((w >> 28) & 0xFu), __uint_as_float(x3 & 0xFFFF0000u), acc);
    return acc;
}

__device__ __forceinline__ float gemv_half_chunk(
    const unsigned char* __restrict__ packed_w,
    const unsigned char* __restrict__ scales_w,
    const unsigned short* __restrict__ smem_x,
    size_t block_base,
    size_t sfa_base,
    unsigned int chunk,
    unsigned int row_in_tile,
    unsigned int half)
{
    uint4 w4 = *(const uint4*)(packed_w + block_base + (size_t)chunk * 512u + row_in_tile * 32u + half * 16u);
    unsigned short sc2 = *(const unsigned short*)(scales_w + sfa_base + (size_t)chunk * 512u + half * 2u);
    float sc0 = e4m3_to_f32((unsigned char)(sc2 & 0xFFu));
    float sc1 = e4m3_to_f32((unsigned char)(sc2 >> 8));
    const uint4* sx = (const uint4*)(smem_x + chunk * 64u + half * 32u);
    float p0 = dot8_fp4_bf16(w4.x, sx[0]) + dot8_fp4_bf16(w4.y, sx[1]);
    float p1 = dot8_fp4_bf16(w4.z, sx[2]) + dot8_fp4_bf16(w4.w, sx[3]);
    return fmaf(p0, sc0, p1 * sc1);
}

extern "C" __global__ void nvfp4_w4a16_gemv_w8(
    const unsigned char* __restrict__ packed_w,
    const unsigned char* __restrict__ scales_w,
    const unsigned short* __restrict__ x,
    syn_out_t* __restrict__ out,
    unsigned int N,
    unsigned int K,
    float global_scale)
{
    extern __shared__ unsigned char smem[];
    unsigned short* smem_x = (unsigned short*)smem;
    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31u;

    const uint4* gx = (const uint4*)x;
    uint4* sx = (uint4*)smem_x;
    unsigned int vecs = K >> 3;
    for (unsigned int i = tid; i < vecs; i += 256u) {
        sx[i] = gx[i];
    }
    __syncthreads();

    unsigned int m_block = blockIdx.x * 8u + warp;
    unsigned int row_in_tile = lane >> 1;
    unsigned int half = lane & 1u;
    unsigned int row = m_block * 16u + row_in_tile;
    if (row >= N) return;

    unsigned int num_chunks = K >> 6;
    unsigned int sf_inner = K >> 4;
    size_t block_base = (size_t)m_block * num_chunks * 512u;
    size_t sfa_base = scale_row_base(row, sf_inner);

    float acc = 0.0f;
    for (unsigned int chunk = 0; chunk < num_chunks; ++chunk) {
        acc += gemv_half_chunk(packed_w, scales_w, smem_x, block_base, sfa_base, chunk, row_in_tile, half);
    }
    acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    if (half == 0u) {
        out[row] = SYN_TO_OUT(acc * global_scale);
    }
}

__device__ __forceinline__ void gemv_splitk_tile(
    const unsigned char* __restrict__ packed_w,
    const unsigned char* __restrict__ scales_w,
    const unsigned short* __restrict__ smem_x,
    float* __restrict__ smem_red,
    syn_out_t* __restrict__ out,
    unsigned int m_block,
    unsigned int N,
    unsigned int K,
    float global_scale)
{
    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31u;
    unsigned int row_in_tile = lane >> 1;
    unsigned int half = lane & 1u;
    unsigned int row = m_block * 16u + row_in_tile;

    unsigned int num_chunks = K >> 6;
    unsigned int sf_inner = K >> 4;
    size_t block_base = (size_t)m_block * num_chunks * 512u;
    size_t sfa_base = (row < N) ? scale_row_base(row, sf_inner) : 0;

    float acc = 0.0f;
    if (row < N) {
        for (unsigned int chunk = warp; chunk < num_chunks; chunk += 8u) {
            acc += gemv_half_chunk(packed_w, scales_w, smem_x, block_base, sfa_base, chunk, row_in_tile, half);
        }
    }
    acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    if (half == 0u) {
        smem_red[warp * 16u + row_in_tile] = acc;
    }
    __syncthreads();
    if (tid < 16u) {
        unsigned int r = m_block * 16u + tid;
        if (r < N) {
            float sum = smem_red[tid] + smem_red[16u + tid] + smem_red[32u + tid] + smem_red[48u + tid]
                      + smem_red[64u + tid] + smem_red[80u + tid] + smem_red[96u + tid] + smem_red[112u + tid];
            out[r] = SYN_TO_OUT(sum * global_scale);
        }
    }
}

extern "C" __global__ void nvfp4_w4a16_gemv_splitk(
    const unsigned char* __restrict__ packed_w,
    const unsigned char* __restrict__ scales_w,
    const unsigned short* __restrict__ x,
    syn_out_t* __restrict__ out,
    unsigned int N,
    unsigned int K,
    float global_scale)
{
    extern __shared__ unsigned char smem[];
    float* smem_red = (float*)smem;
    unsigned short* smem_x = (unsigned short*)(smem + 512u);
    unsigned int tid = threadIdx.x;

    const uint4* gx = (const uint4*)x;
    uint4* sx = (uint4*)smem_x;
    unsigned int vecs = K >> 3;
    for (unsigned int i = tid; i < vecs; i += 256u) {
        sx[i] = gx[i];
    }
    __syncthreads();

    gemv_splitk_tile(packed_w, scales_w, smem_x, smem_red, out, blockIdx.x, N, K, global_scale);
}

extern "C" __global__ void nvfp4_w4a16_gemv_grouped_splitk(
    unsigned long long w0, unsigned long long s0, unsigned long long o0, unsigned int n0, float g0,
    unsigned long long w1, unsigned long long s1, unsigned long long o1, unsigned int n1, float g1,
    unsigned long long w2, unsigned long long s2, unsigned long long o2, unsigned int n2, float g2,
    unsigned int b0, unsigned int b1,
    const unsigned short* __restrict__ x,
    unsigned int K)
{
    extern __shared__ unsigned char smem[];
    float* smem_red = (float*)smem;
    unsigned short* smem_x = (unsigned short*)(smem + 512u);
    unsigned int tid = threadIdx.x;

    const uint4* gx = (const uint4*)x;
    uint4* sx = (uint4*)smem_x;
    unsigned int vecs = K >> 3;
    for (unsigned int i = tid; i < vecs; i += 256u) {
        sx[i] = gx[i];
    }
    __syncthreads();

    unsigned int blk = blockIdx.x;
    const unsigned char* pw;
    const unsigned char* sw;
    syn_out_t* out;
    unsigned int N;
    float gs;
    unsigned int m_block;
    if (blk < b0) {
        pw = (const unsigned char*)(size_t)w0;
        sw = (const unsigned char*)(size_t)s0;
        out = (syn_out_t*)(size_t)o0;
        N = n0;
        gs = g0;
        m_block = blk;
    } else if (blk < b0 + b1) {
        pw = (const unsigned char*)(size_t)w1;
        sw = (const unsigned char*)(size_t)s1;
        out = (syn_out_t*)(size_t)o1;
        N = n1;
        gs = g1;
        m_block = blk - b0;
    } else {
        pw = (const unsigned char*)(size_t)w2;
        sw = (const unsigned char*)(size_t)s2;
        out = (syn_out_t*)(size_t)o2;
        N = n2;
        gs = g2;
        m_block = blk - b0 - b1;
    }
    gemv_splitk_tile(pw, sw, smem_x, smem_red, out, m_block, N, K, gs);
}

__device__ __forceinline__ void mma_m16n8k16_bf16_zero(
    float& t0, float& t1, float& t2, float& t3,
    unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
    unsigned int b0, unsigned int b1)
{
    float z = 0.0f;
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(t0), "=f"(t1), "=f"(t2), "=f"(t3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "f"(z), "f"(z), "f"(z), "f"(z));
}

template <unsigned int WARPS, unsigned int NU>
__device__ __forceinline__ void w4a16_gemm_small_n_impl(
    const unsigned char* __restrict__ packed_w,
    const unsigned char* __restrict__ scales_w,
    const unsigned short* __restrict__ x,
    syn_out_t* __restrict__ out,
    unsigned int N,
    unsigned int K,
    unsigned int M_valid,
    float global_scale)
{
    constexpr unsigned int BN = NU * 8u;
    constexpr unsigned int STRIDE = 72u;
    constexpr unsigned int THREADS = WARPS * 32u;

    __shared__ unsigned short smem_x[BN * STRIDE];

    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31u;
    unsigned int group = lane >> 2;
    unsigned int tig = lane & 3u;

    unsigned int m_block = blockIdx.x * WARPS + warp;
    unsigned int m_warp_base = m_block * 16u;
    unsigned int row_top = m_warp_base + group;
    unsigned int row_bot = row_top + 8u;
    bool valid_tile = m_warp_base < N;

    unsigned int num_chunks = K >> 6;
    unsigned int sf_inner = K >> 4;
    size_t block_base = (size_t)m_block * num_chunks * 512u;
    size_t sfa_top_base = (row_top < N) ? scale_row_base(row_top, sf_inner) : 0;
    size_t sfa_bot_base = (row_bot < N) ? scale_row_base(row_bot, sf_inner) : 0;

    float d[NU][4];
    #pragma unroll
    for (unsigned int nu = 0; nu < NU; ++nu) {
        d[nu][0] = 0.0f; d[nu][1] = 0.0f; d[nu][2] = 0.0f; d[nu][3] = 0.0f;
    }

    unsigned int shift = tig * 8u;
    unsigned int total_vecs = BN * 8u;

    for (unsigned int chunk = 0; chunk < num_chunks; ++chunk) {
        unsigned int k_base = chunk * 64u;
        for (unsigned int idx = tid; idx < total_vecs; idx += THREADS) {
            unsigned int r = idx >> 3;
            unsigned int v = idx & 7u;
            unsigned int gr = (r < M_valid) ? r : (M_valid - 1u);
            *(uint4*)(smem_x + r * STRIDE + v * 8u) =
                *(const uint4*)(x + (size_t)gr * K + k_base + v * 8u);
        }
        __syncthreads();

        if (valid_tile) {
            size_t cb = block_base + (size_t)chunk * 512u;
            uint2 wt = *(const uint2*)(packed_w + cb + group * 32u + tig * 8u);
            uint2 wb = *(const uint2*)(packed_w + cb + (group + 8u) * 32u + tig * 8u);
            unsigned int sfa_top4 = (row_top < N)
                ? *(const unsigned int*)(scales_w + sfa_top_base + (size_t)chunk * 512u) : 0u;
            unsigned int sfa_bot4 = (row_bot < N)
                ? *(const unsigned int*)(scales_w + sfa_bot_base + (size_t)chunk * 512u) : 0u;

            #pragma unroll
            for (unsigned int b = 0; b < 4u; ++b) {
                unsigned int src_lane = (group << 2) | b;
                unsigned int wt_lo = __shfl_sync(0xffffffffu, wt.x, src_lane);
                unsigned int wt_hi = __shfl_sync(0xffffffffu, wt.y, src_lane);
                unsigned int wb_lo = __shfl_sync(0xffffffffu, wb.x, src_lane);
                unsigned int wb_hi = __shfl_sync(0xffffffffu, wb.y, src_lane);

                unsigned int a0 = e2m1x2_to_bf16x2((wt_lo >> shift) & 0xFFu);
                unsigned int a1 = e2m1x2_to_bf16x2((wb_lo >> shift) & 0xFFu);
                unsigned int a2 = e2m1x2_to_bf16x2((wt_hi >> shift) & 0xFFu);
                unsigned int a3 = e2m1x2_to_bf16x2((wb_hi >> shift) & 0xFFu);

                float sc_top = e4m3_to_f32((unsigned char)((sfa_top4 >> (8u * b)) & 0xFFu));
                float sc_bot = e4m3_to_f32((unsigned char)((sfa_bot4 >> (8u * b)) & 0xFFu));

                unsigned int kb = b * 16u + tig * 2u;
                #pragma unroll
                for (unsigned int nu = 0; nu < NU; ++nu) {
                    const unsigned short* xr = smem_x + (nu * 8u + group) * STRIDE + kb;
                    unsigned int b0 = *(const unsigned int*)(xr);
                    unsigned int b1 = *(const unsigned int*)(xr + 8u);
                    float t0, t1, t2, t3;
                    mma_m16n8k16_bf16_zero(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1);
                    d[nu][0] = fmaf(t0, sc_top, d[nu][0]);
                    d[nu][1] = fmaf(t1, sc_top, d[nu][1]);
                    d[nu][2] = fmaf(t2, sc_bot, d[nu][2]);
                    d[nu][3] = fmaf(t3, sc_bot, d[nu][3]);
                }
            }
        }
        __syncthreads();
    }

    if (!valid_tile) return;

    #pragma unroll
    for (unsigned int nu = 0; nu < NU; ++nu) {
        unsigned int c0 = nu * 8u + tig * 2u;
        unsigned int c1 = c0 + 1u;
        if (row_top < N) {
            if (c0 < M_valid) out[(size_t)c0 * N + row_top] = SYN_TO_OUT(d[nu][0] * global_scale);
            if (c1 < M_valid) out[(size_t)c1 * N + row_top] = SYN_TO_OUT(d[nu][1] * global_scale);
        }
        if (row_bot < N) {
            if (c0 < M_valid) out[(size_t)c0 * N + row_bot] = SYN_TO_OUT(d[nu][2] * global_scale);
            if (c1 < M_valid) out[(size_t)c1 * N + row_bot] = SYN_TO_OUT(d[nu][3] * global_scale);
        }
    }
}

extern "C" __global__ void nvfp4_w4a16_gemm_n8_w8(
    const unsigned char* __restrict__ packed_w,
    const unsigned char* __restrict__ scales_w,
    const unsigned short* __restrict__ x,
    syn_out_t* __restrict__ out,
    unsigned int N, unsigned int K, unsigned int M_valid, float global_scale)
{
    w4a16_gemm_small_n_impl<8, 1>(packed_w, scales_w, x, out, N, K, M_valid, global_scale);
}

extern "C" __global__ void nvfp4_w4a16_gemm_n16_w8(
    const unsigned char* __restrict__ packed_w,
    const unsigned char* __restrict__ scales_w,
    const unsigned short* __restrict__ x,
    syn_out_t* __restrict__ out,
    unsigned int N, unsigned int K, unsigned int M_valid, float global_scale)
{
    w4a16_gemm_small_n_impl<8, 2>(packed_w, scales_w, x, out, N, K, M_valid, global_scale);
}

template <unsigned int NU>
__device__ __forceinline__ void w4a16_gemm_small_n_splitk_tile(
    const unsigned char* __restrict__ packed_w,
    const unsigned char* __restrict__ scales_w,
    const unsigned short* __restrict__ x,
    float* __restrict__ smem_red,
    syn_out_t* __restrict__ out,
    unsigned int m_block,
    unsigned int N,
    unsigned int K,
    unsigned int M_valid,
    float global_scale)
{
    constexpr unsigned int BN = NU * 8u;
    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31u;
    unsigned int group = lane >> 2;
    unsigned int tig = lane & 3u;
    unsigned int shift = tig * 8u;

    unsigned int m_warp_base = m_block * 16u;
    unsigned int row_top = m_warp_base + group;
    unsigned int row_bot = row_top + 8u;
    if (m_warp_base >= N) return;

    unsigned int num_chunks = K >> 6;
    unsigned int sf_inner = K >> 4;
    size_t block_base = (size_t)m_block * num_chunks * 512u;
    size_t sfa_top_base = (row_top < N) ? scale_row_base(row_top, sf_inner) : 0;
    size_t sfa_bot_base = (row_bot < N) ? scale_row_base(row_bot, sf_inner) : 0;

    float d[NU][4];
    #pragma unroll
    for (unsigned int nu = 0; nu < NU; ++nu) {
        d[nu][0] = 0.0f; d[nu][1] = 0.0f; d[nu][2] = 0.0f; d[nu][3] = 0.0f;
    }

    for (unsigned int chunk = warp; chunk < num_chunks; chunk += 8u) {
        size_t cb = block_base + (size_t)chunk * 512u;
        uint2 wt = *(const uint2*)(packed_w + cb + group * 32u + tig * 8u);
        uint2 wb = *(const uint2*)(packed_w + cb + (group + 8u) * 32u + tig * 8u);
        unsigned int sfa_top4 = (row_top < N)
            ? *(const unsigned int*)(scales_w + sfa_top_base + (size_t)chunk * 512u) : 0u;
        unsigned int sfa_bot4 = (row_bot < N)
            ? *(const unsigned int*)(scales_w + sfa_bot_base + (size_t)chunk * 512u) : 0u;
        unsigned int k_base = chunk * 64u;

        #pragma unroll
        for (unsigned int b = 0; b < 4u; ++b) {
            unsigned int src_lane = (group << 2) | b;
            unsigned int wt_lo = __shfl_sync(0xffffffffu, wt.x, src_lane);
            unsigned int wt_hi = __shfl_sync(0xffffffffu, wt.y, src_lane);
            unsigned int wb_lo = __shfl_sync(0xffffffffu, wb.x, src_lane);
            unsigned int wb_hi = __shfl_sync(0xffffffffu, wb.y, src_lane);

            unsigned int a0 = e2m1x2_to_bf16x2((wt_lo >> shift) & 0xFFu);
            unsigned int a1 = e2m1x2_to_bf16x2((wb_lo >> shift) & 0xFFu);
            unsigned int a2 = e2m1x2_to_bf16x2((wt_hi >> shift) & 0xFFu);
            unsigned int a3 = e2m1x2_to_bf16x2((wb_hi >> shift) & 0xFFu);

            float sc_top = e4m3_to_f32((unsigned char)((sfa_top4 >> (8u * b)) & 0xFFu));
            float sc_bot = e4m3_to_f32((unsigned char)((sfa_bot4 >> (8u * b)) & 0xFFu));

            unsigned int kb = k_base + b * 16u + tig * 2u;
            #pragma unroll
            for (unsigned int nu = 0; nu < NU; ++nu) {
                unsigned int r_x = nu * 8u + group;
                unsigned int gr = (r_x < M_valid) ? r_x : (M_valid - 1u);
                const unsigned short* xr = x + (size_t)gr * K + kb;
                unsigned int b0 = *(const unsigned int*)(xr);
                unsigned int b1 = *(const unsigned int*)(xr + 8u);
                float t0, t1, t2, t3;
                mma_m16n8k16_bf16_zero(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1);
                d[nu][0] = fmaf(t0, sc_top, d[nu][0]);
                d[nu][1] = fmaf(t1, sc_top, d[nu][1]);
                d[nu][2] = fmaf(t2, sc_bot, d[nu][2]);
                d[nu][3] = fmaf(t3, sc_bot, d[nu][3]);
            }
        }
    }

    float* wr = smem_red + warp * (16u * BN);
    #pragma unroll
    for (unsigned int nu = 0; nu < NU; ++nu) {
        unsigned int c0 = nu * 8u + tig * 2u;
        unsigned int c1 = c0 + 1u;
        wr[group * BN + c0] = d[nu][0];
        wr[group * BN + c1] = d[nu][1];
        wr[(group + 8u) * BN + c0] = d[nu][2];
        wr[(group + 8u) * BN + c1] = d[nu][3];
    }
    __syncthreads();

    if (tid < 16u * BN) {
        unsigned int r_loc = tid / BN;
        unsigned int c = tid % BN;
        unsigned int r = m_warp_base + r_loc;
        if (r < N && c < M_valid) {
            float sum = 0.0f;
            #pragma unroll
            for (unsigned int w = 0; w < 8u; ++w) {
                sum += smem_red[w * (16u * BN) + tid];
            }
            out[(size_t)c * N + r] = SYN_TO_OUT(sum * global_scale);
        }
    }
}

extern "C" __global__ void nvfp4_w4a16_gemm_n8_splitk(
    const unsigned char* __restrict__ packed_w,
    const unsigned char* __restrict__ scales_w,
    const unsigned short* __restrict__ x,
    syn_out_t* __restrict__ out,
    unsigned int N, unsigned int K, unsigned int M_valid, float global_scale)
{
    __shared__ float smem_red[8u * 16u * 8u];
    w4a16_gemm_small_n_splitk_tile<1>(
        packed_w, scales_w, x, smem_red, out, blockIdx.x, N, K, M_valid, global_scale);
}

extern "C" __global__ void nvfp4_w4a16_gemm_n16_splitk(
    const unsigned char* __restrict__ packed_w,
    const unsigned char* __restrict__ scales_w,
    const unsigned short* __restrict__ x,
    syn_out_t* __restrict__ out,
    unsigned int N, unsigned int K, unsigned int M_valid, float global_scale)
{
    __shared__ float smem_red[8u * 16u * 16u];
    w4a16_gemm_small_n_splitk_tile<2>(
        packed_w, scales_w, x, smem_red, out, blockIdx.x, N, K, M_valid, global_scale);
}

template <unsigned int NU>
__device__ __forceinline__ void w4a16_gemm_small_n_grouped_impl(
    unsigned long long w0, unsigned long long s0, unsigned long long o0, unsigned int n0, float g0,
    unsigned long long w1, unsigned long long s1, unsigned long long o1, unsigned int n1, float g1,
    unsigned long long w2, unsigned long long s2, unsigned long long o2, unsigned int n2, float g2,
    unsigned int b0, unsigned int b1,
    const unsigned short* __restrict__ x,
    unsigned int K,
    unsigned int M_valid)
{
    constexpr unsigned int BN = NU * 8u;
    __shared__ float smem_red[8u * 16u * BN];
    unsigned int blk = blockIdx.x;
    const unsigned char* pw;
    const unsigned char* sw;
    syn_out_t* out;
    unsigned int N;
    float gs;
    unsigned int m_block;
    if (blk < b0) {
        pw = (const unsigned char*)(size_t)w0;
        sw = (const unsigned char*)(size_t)s0;
        out = (syn_out_t*)(size_t)o0;
        N = n0;
        gs = g0;
        m_block = blk;
    } else if (blk < b0 + b1) {
        pw = (const unsigned char*)(size_t)w1;
        sw = (const unsigned char*)(size_t)s1;
        out = (syn_out_t*)(size_t)o1;
        N = n1;
        gs = g1;
        m_block = blk - b0;
    } else {
        pw = (const unsigned char*)(size_t)w2;
        sw = (const unsigned char*)(size_t)s2;
        out = (syn_out_t*)(size_t)o2;
        N = n2;
        gs = g2;
        m_block = blk - b0 - b1;
    }
    w4a16_gemm_small_n_splitk_tile<NU>(pw, sw, x, smem_red, out, m_block, N, K, M_valid, gs);
}

extern "C" __global__ void nvfp4_w4a16_gemm_n8_grouped_splitk(
    unsigned long long w0, unsigned long long s0, unsigned long long o0, unsigned int n0, float g0,
    unsigned long long w1, unsigned long long s1, unsigned long long o1, unsigned int n1, float g1,
    unsigned long long w2, unsigned long long s2, unsigned long long o2, unsigned int n2, float g2,
    unsigned int b0, unsigned int b1,
    const unsigned short* __restrict__ x,
    unsigned int K,
    unsigned int M_valid)
{
    w4a16_gemm_small_n_grouped_impl<1>(
        w0, s0, o0, n0, g0, w1, s1, o1, n1, g1, w2, s2, o2, n2, g2, b0, b1, x, K, M_valid);
}

extern "C" __global__ void nvfp4_w4a16_gemm_n16_grouped_splitk(
    unsigned long long w0, unsigned long long s0, unsigned long long o0, unsigned int n0, float g0,
    unsigned long long w1, unsigned long long s1, unsigned long long o1, unsigned int n1, float g1,
    unsigned long long w2, unsigned long long s2, unsigned long long o2, unsigned int n2, float g2,
    unsigned int b0, unsigned int b1,
    const unsigned short* __restrict__ x,
    unsigned int K,
    unsigned int M_valid)
{
    w4a16_gemm_small_n_grouped_impl<2>(
        w0, s0, o0, n0, g0, w1, s1, o1, n1, g1, w2, s2, o2, n2, g2, b0, b1, x, K, M_valid);
}

extern "C" __global__ void nvfp4_w4a16_gemm_tiled(
    const unsigned char* __restrict__ packed_w,
    const unsigned char* __restrict__ scales_w,
    const unsigned short* __restrict__ x,
    syn_out_t* __restrict__ out,
    unsigned int N,
    unsigned int K,
    unsigned int M_valid,
    float global_scale)
{
    constexpr unsigned int WARPS_M = 4u;
    constexpr unsigned int WARPS_N = 2u;
    constexpr unsigned int MU = 2u;
    constexpr unsigned int NU = 4u;
    constexpr unsigned int BM = WARPS_M * MU * 16u;
    constexpr unsigned int BN = WARPS_N * NU * 8u;
    constexpr unsigned int STRIDE = 72u;
    constexpr unsigned int THREADS = WARPS_M * WARPS_N * 32u;

    __shared__ unsigned short smem_x[BN * STRIDE];

    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31u;
    unsigned int wm = warp % WARPS_M;
    unsigned int wn = warp / WARPS_M;
    unsigned int group = lane >> 2;
    unsigned int tig = lane & 3u;

    unsigned int cta_m = blockIdx.x * BM;
    unsigned int cta_n = blockIdx.y * BN;
    unsigned int warp_m = cta_m + wm * (MU * 16u);
    unsigned int warp_n = wn * (NU * 8u);

    unsigned int num_chunks = K >> 6;
    unsigned int sf_inner = K >> 4;
    unsigned int shift = tig * 8u;

    unsigned int m_blk[MU];
    unsigned int row_top[MU], row_bot[MU];
    size_t block_base[MU], sfa_top_base[MU], sfa_bot_base[MU];
    bool valid_mu[MU];
    #pragma unroll
    for (unsigned int mu = 0; mu < MU; ++mu) {
        unsigned int mb = (warp_m >> 4) + mu;
        m_blk[mu] = mb;
        row_top[mu] = mb * 16u + group;
        row_bot[mu] = row_top[mu] + 8u;
        valid_mu[mu] = (mb * 16u) < N;
        block_base[mu] = (size_t)mb * num_chunks * 512u;
        sfa_top_base[mu] = (row_top[mu] < N) ? scale_row_base(row_top[mu], sf_inner) : 0;
        sfa_bot_base[mu] = (row_bot[mu] < N) ? scale_row_base(row_bot[mu], sf_inner) : 0;
    }

    float d[MU][NU][4];
    #pragma unroll
    for (unsigned int mu = 0; mu < MU; ++mu) {
        #pragma unroll
        for (unsigned int nu = 0; nu < NU; ++nu) {
            d[mu][nu][0] = 0.0f; d[mu][nu][1] = 0.0f; d[mu][nu][2] = 0.0f; d[mu][nu][3] = 0.0f;
        }
    }

    unsigned int total_vecs = BN * 8u;
    for (unsigned int chunk = 0; chunk < num_chunks; ++chunk) {
        unsigned int k_base = chunk * 64u;
        for (unsigned int idx = tid; idx < total_vecs; idx += THREADS) {
            unsigned int r = idx >> 3;
            unsigned int v = idx & 7u;
            unsigned int gr = cta_n + r;
            if (gr >= M_valid) gr = M_valid - 1u;
            *(uint4*)(smem_x + r * STRIDE + v * 8u) =
                *(const uint4*)(x + (size_t)gr * K + k_base + v * 8u);
        }
        __syncthreads();

        uint2 wt[MU], wb[MU];
        unsigned int sfa_top4[MU], sfa_bot4[MU];
        #pragma unroll
        for (unsigned int mu = 0; mu < MU; ++mu) {
            if (valid_mu[mu]) {
                size_t cb = block_base[mu] + (size_t)chunk * 512u;
                wt[mu] = *(const uint2*)(packed_w + cb + group * 32u + tig * 8u);
                wb[mu] = *(const uint2*)(packed_w + cb + (group + 8u) * 32u + tig * 8u);
                sfa_top4[mu] = (row_top[mu] < N)
                    ? *(const unsigned int*)(scales_w + sfa_top_base[mu] + (size_t)chunk * 512u) : 0u;
                sfa_bot4[mu] = (row_bot[mu] < N)
                    ? *(const unsigned int*)(scales_w + sfa_bot_base[mu] + (size_t)chunk * 512u) : 0u;
            }
        }

        #pragma unroll
        for (unsigned int b = 0; b < 4u; ++b) {
            unsigned int src_lane = (group << 2) | b;
            unsigned int kb = b * 16u + tig * 2u;
            unsigned int b0[NU], b1[NU];
            #pragma unroll
            for (unsigned int nu = 0; nu < NU; ++nu) {
                const unsigned short* xr = smem_x + (warp_n + nu * 8u + group) * STRIDE + kb;
                b0[nu] = *(const unsigned int*)(xr);
                b1[nu] = *(const unsigned int*)(xr + 8u);
            }

            #pragma unroll
            for (unsigned int mu = 0; mu < MU; ++mu) {
                if (!valid_mu[mu]) continue;
                unsigned int wt_lo = __shfl_sync(0xffffffffu, wt[mu].x, src_lane);
                unsigned int wt_hi = __shfl_sync(0xffffffffu, wt[mu].y, src_lane);
                unsigned int wb_lo = __shfl_sync(0xffffffffu, wb[mu].x, src_lane);
                unsigned int wb_hi = __shfl_sync(0xffffffffu, wb[mu].y, src_lane);

                unsigned int a0 = e2m1x2_to_bf16x2((wt_lo >> shift) & 0xFFu);
                unsigned int a1 = e2m1x2_to_bf16x2((wb_lo >> shift) & 0xFFu);
                unsigned int a2 = e2m1x2_to_bf16x2((wt_hi >> shift) & 0xFFu);
                unsigned int a3 = e2m1x2_to_bf16x2((wb_hi >> shift) & 0xFFu);

                float sc_top = e4m3_to_f32((unsigned char)((sfa_top4[mu] >> (8u * b)) & 0xFFu));
                float sc_bot = e4m3_to_f32((unsigned char)((sfa_bot4[mu] >> (8u * b)) & 0xFFu));

                #pragma unroll
                for (unsigned int nu = 0; nu < NU; ++nu) {
                    float t0, t1, t2, t3;
                    mma_m16n8k16_bf16_zero(t0, t1, t2, t3, a0, a1, a2, a3, b0[nu], b1[nu]);
                    d[mu][nu][0] = fmaf(t0, sc_top, d[mu][nu][0]);
                    d[mu][nu][1] = fmaf(t1, sc_top, d[mu][nu][1]);
                    d[mu][nu][2] = fmaf(t2, sc_bot, d[mu][nu][2]);
                    d[mu][nu][3] = fmaf(t3, sc_bot, d[mu][nu][3]);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (unsigned int mu = 0; mu < MU; ++mu) {
        if (!valid_mu[mu]) continue;
        #pragma unroll
        for (unsigned int nu = 0; nu < NU; ++nu) {
            unsigned int c0 = cta_n + warp_n + nu * 8u + tig * 2u;
            unsigned int c1 = c0 + 1u;
            if (row_top[mu] < N) {
                if (c0 < M_valid) out[(size_t)c0 * N + row_top[mu]] = SYN_TO_OUT(d[mu][nu][0] * global_scale);
                if (c1 < M_valid) out[(size_t)c1 * N + row_top[mu]] = SYN_TO_OUT(d[mu][nu][1] * global_scale);
            }
            if (row_bot[mu] < N) {
                if (c0 < M_valid) out[(size_t)c0 * N + row_bot[mu]] = SYN_TO_OUT(d[mu][nu][2] * global_scale);
                if (c1 < M_valid) out[(size_t)c1 * N + row_bot[mu]] = SYN_TO_OUT(d[mu][nu][3] * global_scale);
            }
        }
    }
}
