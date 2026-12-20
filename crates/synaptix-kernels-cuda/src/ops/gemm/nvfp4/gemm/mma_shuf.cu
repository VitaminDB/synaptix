#include <cuda_fp16.h>

#ifdef SYN_OUT_BF16
#include <cuda_bf16.h>
typedef __nv_bfloat16 syn_out_t;
#define SYN_TO_OUT(v) __float2bfloat16(v)
#else
typedef __half syn_out_t;
#define SYN_TO_OUT(v) __float2half(v)
#endif

template <unsigned int WARPS>
__device__ __forceinline__ void mma_gemm_shuf_impl(
    const unsigned char* __restrict__ packed_w,
    const unsigned char* __restrict__ scales_w,
    const unsigned char* __restrict__ packed_x,
    const unsigned char* __restrict__ scales_x,
    syn_out_t*           __restrict__ out,
    unsigned int N,
    unsigned int K,
    unsigned int sf_inner_dim_w,
    unsigned int sf_inner_dim_x,
    float global_scale,
    unsigned long long row_scale_ptr)
{
    constexpr unsigned int M_TILE = WARPS * 16;
    constexpr unsigned int THREADS = WARPS * 32;

    extern __shared__ unsigned char smem[];
    unsigned char* smem_x = smem;
    unsigned int k_half = K >> 1;

    unsigned int tid  = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31u;
    unsigned int batch_row = blockIdx.y;

    unsigned int x_u32_count = k_half >> 2;
    unsigned int*       smem_x_u32 = (unsigned int*)smem_x;
    const unsigned int* gmem_x_u32 =
        (const unsigned int*)(packed_x + batch_row * k_half);
    for (unsigned int i = tid; i < x_u32_count; i += THREADS) {
        smem_x_u32[i] = gmem_x_u32[i];
    }
    __syncthreads();

    unsigned int m_warp_base = blockIdx.x * M_TILE + warp * 16u;
    if (m_warp_base >= N) return;

    unsigned int m_t = lane & 3u;
    unsigned int k_t = lane >> 2;
    unsigned int s_a = lane & 1u;
    unsigned int s_c = lane >> 2;
    unsigned int m_for_sfa = m_warp_base + s_a * 8u + s_c;

    unsigned int m_block_warp = m_warp_base >> 4;
    unsigned int block_base = m_block_warp * (K >> 6) * 512u;
    unsigned int top_off = k_t * 32u + m_t * 4u;
    unsigned int bot_off = (k_t + 8u) * 32u + m_t * 4u;

    unsigned int k_lo_off    = m_t * 4u;
    unsigned int k_hi_off    = k_lo_off + 16u;

    unsigned int tile_row_w   = m_for_sfa >> 7;
    unsigned int local_outer_w  = m_for_sfa & 127u;
    unsigned int off_in_tile_w  = (local_outer_w & 31u) * 16u + (local_outer_w >> 5) * 4u;
    unsigned int sfa_row_base = tile_row_w * sf_inner_dim_w * 128u + off_in_tile_w;

    unsigned int tile_row_x   = batch_row >> 7;
    unsigned int local_outer_x  = batch_row & 127u;
    unsigned int off_in_tile_x  = (local_outer_x & 31u) * 16u + (local_outer_x >> 5) * 4u;
    unsigned int sfb_row_base = tile_row_x * sf_inner_dim_x * 128u + off_in_tile_x;

    float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
    unsigned int num_chunks = K >> 6;

    for (unsigned int chunk = 0; chunk < num_chunks; chunk++) {
        unsigned int chunk_base = block_base + chunk * 512u;
        unsigned int k_chunk_b  = chunk << 5;

        unsigned int a0 = *(const unsigned int*)(packed_w + chunk_base + top_off);
        unsigned int a1 = *(const unsigned int*)(packed_w + chunk_base + bot_off);
        unsigned int a2 = *(const unsigned int*)(packed_w + chunk_base + top_off + 16u);
        unsigned int a3 = *(const unsigned int*)(packed_w + chunk_base + bot_off + 16u);

        unsigned int b0 = *(const unsigned int*)(smem_x + k_chunk_b + k_lo_off);
        unsigned int b1 = *(const unsigned int*)(smem_x + k_chunk_b + k_hi_off);

        unsigned int sfa0 = *(const unsigned int*)(scales_w + sfa_row_base + chunk * 512u);
        unsigned int sfb0 = *(const unsigned int*)(scales_x + sfb_row_base + chunk * 512u);

        constexpr unsigned short tidA = 0, bidA = 0, tidB = 0, bidB = 0;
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
          : "r"(a0),  "r"(a1),  "r"(a2),  "r"(a3),
            "r"(b0),  "r"(b1),
            "f"(d0),  "f"(d1),  "f"(d2),  "f"(d3),
            "r"(sfa0), "h"(bidA), "h"(tidA),
            "r"(sfb0), "h"(bidB), "h"(tidB));
        d0 = n0; d1 = n1; d2 = n2; d3 = n3;
    }

    if ((lane & 3u) == 0u) {
        const float* rs = reinterpret_cast<const float*>((size_t)row_scale_ptr);
        float sc = global_scale * (rs ? rs[batch_row] : 1.0f);
        unsigned int row_top = lane >> 2;
        unsigned int m_top_g = m_warp_base + row_top;
        unsigned int m_bot_g = m_top_g + 8u;
        syn_out_t* out_row = out + batch_row * N;
        if (m_top_g < N) out_row[m_top_g] = SYN_TO_OUT(d0 * sc);
        if (m_bot_g < N) out_row[m_bot_g] = SYN_TO_OUT(d2 * sc);
    }
}

extern "C" __global__ void nvfp4_mma_gemm_shuf_f16_w4(
    const unsigned char* __restrict__ packed_w,
    const unsigned char* __restrict__ scales_w,
    const unsigned char* __restrict__ packed_x,
    const unsigned char* __restrict__ scales_x,
    syn_out_t*           __restrict__ out,
    unsigned int N, unsigned int K,
    unsigned int sf_inner_dim_w, unsigned int sf_inner_dim_x,
    float global_scale, unsigned long long row_scale_ptr)
{
    mma_gemm_shuf_impl<4>(packed_w, scales_w, packed_x, scales_x, out,
                          N, K, sf_inner_dim_w, sf_inner_dim_x, global_scale, row_scale_ptr);
}

extern "C" __global__ void nvfp4_mma_gemm_shuf_f16_w8(
    const unsigned char* __restrict__ packed_w,
    const unsigned char* __restrict__ scales_w,
    const unsigned char* __restrict__ packed_x,
    const unsigned char* __restrict__ scales_x,
    syn_out_t*           __restrict__ out,
    unsigned int N, unsigned int K,
    unsigned int sf_inner_dim_w, unsigned int sf_inner_dim_x,
    float global_scale, unsigned long long row_scale_ptr)
{
    mma_gemm_shuf_impl<8>(packed_w, scales_w, packed_x, scales_x, out,
                          N, K, sf_inner_dim_w, sf_inner_dim_x, global_scale, row_scale_ptr);
}

template <unsigned int WARPS>
__device__ __forceinline__ void mma_gemm_shuf_n8_impl(
    const unsigned char* __restrict__ packed_w,
    const unsigned char* __restrict__ scales_w,
    const unsigned char* __restrict__ packed_x,
    const unsigned char* __restrict__ scales_x,
    syn_out_t*           __restrict__ out,
    unsigned int N,
    unsigned int K,
    unsigned int sf_inner_dim_w,
    unsigned int sf_inner_dim_x,
    unsigned int M_valid,
    float global_scale,
    unsigned long long row_scale_ptr)
{
    constexpr unsigned int M_TILE = WARPS * 16;
    constexpr unsigned int BATCH_TILE = 8;

    unsigned int k_half = K >> 1;
    unsigned int batch_tile_base = blockIdx.y * BATCH_TILE;

    unsigned int tid  = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31u;

    unsigned int m_warp_base = blockIdx.x * M_TILE + warp * 16u;
    if (m_warp_base >= N) return;

    unsigned int m_t = lane & 3u;
    unsigned int n_t = lane >> 2;

    unsigned int s_a = lane & 1u;
    unsigned int s_c = lane >> 2;
    unsigned int m_for_sfa = m_warp_base + s_a * 8u + s_c;
    unsigned int tile_row_w   = m_for_sfa >> 7;
    unsigned int local_outer_w  = m_for_sfa & 127u;
    unsigned int off_in_tile_w  = (local_outer_w & 31u) * 16u + (local_outer_w >> 5) * 4u;
    unsigned int sfa_row_base = tile_row_w * sf_inner_dim_w * 128u + off_in_tile_w;

    unsigned int r_clamped = min(batch_tile_base + n_t, M_valid - 1u);
    unsigned int tile_row_x   = r_clamped >> 7;
    unsigned int local_outer_x  = r_clamped & 127u;
    unsigned int off_in_tile_x  = (local_outer_x & 31u) * 16u + (local_outer_x >> 5) * 4u;
    unsigned int sfb_row_base = tile_row_x * sf_inner_dim_x * 128u + off_in_tile_x;

    unsigned int m_block_warp = m_warp_base >> 4;
    unsigned int block_base = m_block_warp * (K >> 6) * 512u;
    unsigned int k_t = lane >> 2;
    unsigned int top_off = k_t * 32u + m_t * 4u;
    unsigned int bot_off = (k_t + 8u) * 32u + m_t * 4u;

    const unsigned char* x_row_ptr = packed_x + (size_t)r_clamped * k_half;
    unsigned int k_lo_off  = m_t * 4u;
    unsigned int k_hi_off  = k_lo_off + 16u;

    float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
    unsigned int num_chunks = K >> 6;

    #pragma unroll 4
    for (unsigned int chunk = 0; chunk < num_chunks; chunk++) {
        unsigned int chunk_base = block_base + chunk * 512u;
        unsigned int k_chunk_b  = chunk << 5;

        unsigned int a0 = *(const unsigned int*)(packed_w + chunk_base + top_off);
        unsigned int a1 = *(const unsigned int*)(packed_w + chunk_base + bot_off);
        unsigned int a2 = *(const unsigned int*)(packed_w + chunk_base + top_off + 16u);
        unsigned int a3 = *(const unsigned int*)(packed_w + chunk_base + bot_off + 16u);

        unsigned int b0 = *(const unsigned int*)(x_row_ptr + k_chunk_b + k_lo_off);
        unsigned int b1 = *(const unsigned int*)(x_row_ptr + k_chunk_b + k_hi_off);

        unsigned int sfa0 = *(const unsigned int*)(scales_w + sfa_row_base + chunk * 512u);
        unsigned int sfb0 = *(const unsigned int*)(scales_x + sfb_row_base + chunk * 512u);

        constexpr unsigned short tidA = 0, bidA = 0, tidB = 0, bidB = 0;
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
          : "r"(a0),  "r"(a1),  "r"(a2),  "r"(a3),
            "r"(b0),  "r"(b1),
            "f"(d0),  "f"(d1),  "f"(d2),  "f"(d3),
            "r"(sfa0), "h"(bidA), "h"(tidA),
            "r"(sfb0), "h"(bidB), "h"(tidB));
        d0 = n0; d1 = n1; d2 = n2; d3 = n3;
    }

    const float* rs = reinterpret_cast<const float*>((size_t)row_scale_ptr);
    unsigned int m_row_top = m_warp_base + (lane >> 2);
    unsigned int m_row_bot = m_row_top + 8u;
    unsigned int batch_col0 = batch_tile_base + ((lane & 3u) << 1);
    unsigned int batch_col1 = batch_col0 + 1u;
    bool v0 = batch_col0 < M_valid;
    bool v1 = batch_col1 < M_valid;
    float sc0 = global_scale * ((rs && v0) ? rs[batch_col0] : 1.0f);
    float sc1 = global_scale * ((rs && v1) ? rs[batch_col1] : 1.0f);
    if (m_row_top < N) {
        if (v0) __stcs(out + (size_t)batch_col0 * N + m_row_top, SYN_TO_OUT(d0 * sc0));
        if (v1) __stcs(out + (size_t)batch_col1 * N + m_row_top, SYN_TO_OUT(d1 * sc1));
    }
    if (m_row_bot < N) {
        if (v0) __stcs(out + (size_t)batch_col0 * N + m_row_bot, SYN_TO_OUT(d2 * sc0));
        if (v1) __stcs(out + (size_t)batch_col1 * N + m_row_bot, SYN_TO_OUT(d3 * sc1));
    }
}

extern "C" __global__ void nvfp4_mma_gemm_shuf_n8_f16_w2(
    const unsigned char* __restrict__ packed_w,
    const unsigned char* __restrict__ scales_w,
    const unsigned char* __restrict__ packed_x,
    const unsigned char* __restrict__ scales_x,
    syn_out_t*           __restrict__ out,
    unsigned int N, unsigned int K,
    unsigned int sf_inner_dim_w, unsigned int sf_inner_dim_x,
    unsigned int M_valid, float global_scale, unsigned long long row_scale_ptr)
{
    mma_gemm_shuf_n8_impl<2>(packed_w, scales_w, packed_x, scales_x, out,
                             N, K, sf_inner_dim_w, sf_inner_dim_x, M_valid, global_scale, row_scale_ptr);
}

extern "C" __global__ void nvfp4_mma_gemm_shuf_n8_f16_w4(
    const unsigned char* __restrict__ packed_w,
    const unsigned char* __restrict__ scales_w,
    const unsigned char* __restrict__ packed_x,
    const unsigned char* __restrict__ scales_x,
    syn_out_t*           __restrict__ out,
    unsigned int N, unsigned int K,
    unsigned int sf_inner_dim_w, unsigned int sf_inner_dim_x,
    unsigned int M_valid, float global_scale, unsigned long long row_scale_ptr)
{
    mma_gemm_shuf_n8_impl<4>(packed_w, scales_w, packed_x, scales_x, out,
                             N, K, sf_inner_dim_w, sf_inner_dim_x, M_valid, global_scale, row_scale_ptr);
}

extern "C" __global__ void nvfp4_mma_gemm_shuf_n8_f16_w8(
    const unsigned char* __restrict__ packed_w,
    const unsigned char* __restrict__ scales_w,
    const unsigned char* __restrict__ packed_x,
    const unsigned char* __restrict__ scales_x,
    syn_out_t*           __restrict__ out,
    unsigned int N, unsigned int K,
    unsigned int sf_inner_dim_w, unsigned int sf_inner_dim_x,
    unsigned int M_valid, float global_scale, unsigned long long row_scale_ptr)
{
    mma_gemm_shuf_n8_impl<8>(packed_w, scales_w, packed_x, scales_x, out,
                             N, K, sf_inner_dim_w, sf_inner_dim_x, M_valid, global_scale, row_scale_ptr);
}

template <unsigned int WARPS>
__device__ __forceinline__ void mma_gemm_shuf_n16_impl(
    const unsigned char* __restrict__ packed_w,
    const unsigned char* __restrict__ scales_w,
    const unsigned char* __restrict__ packed_x,
    const unsigned char* __restrict__ scales_x,
    syn_out_t*           __restrict__ out,
    unsigned int N,
    unsigned int K,
    unsigned int sf_inner_dim_w,
    unsigned int sf_inner_dim_x,
    unsigned int M_valid,
    float global_scale,
    unsigned long long row_scale_ptr)
{
    constexpr unsigned int M_TILE = WARPS * 16;
    constexpr unsigned int BATCH_TILE = 16;

    unsigned int k_half = K >> 1;
    unsigned int batch_tile_base = blockIdx.y * BATCH_TILE;

    unsigned int tid  = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31u;

    unsigned int m_warp_base = blockIdx.x * M_TILE + warp * 16u;
    if (m_warp_base >= N) return;

    unsigned int m_t = lane & 3u;
    unsigned int n_t = lane >> 2;

    unsigned int s_a = lane & 1u;
    unsigned int s_c = lane >> 2;
    unsigned int m_for_sfa = m_warp_base + s_a * 8u + s_c;
    unsigned int tile_row_w   = m_for_sfa >> 7;
    unsigned int local_outer_w  = m_for_sfa & 127u;
    unsigned int off_in_tile_w  = (local_outer_w & 31u) * 16u + (local_outer_w >> 5) * 4u;
    unsigned int sfa_row_base = tile_row_w * sf_inner_dim_w * 128u + off_in_tile_w;

    unsigned int r0 = min(batch_tile_base + n_t, M_valid - 1u);
    unsigned int r1 = min(batch_tile_base + 8u + n_t, M_valid - 1u);
    unsigned int sfb_row_base0 = (r0 >> 7) * sf_inner_dim_x * 128u + ((r0 & 31u) * 16u + ((r0 & 127u) >> 5) * 4u);
    unsigned int sfb_row_base1 = (r1 >> 7) * sf_inner_dim_x * 128u + ((r1 & 31u) * 16u + ((r1 & 127u) >> 5) * 4u);

    unsigned int m_block_warp = m_warp_base >> 4;
    unsigned int block_base = m_block_warp * (K >> 6) * 512u;
    unsigned int k_t = lane >> 2;
    unsigned int top_off = k_t * 32u + m_t * 4u;
    unsigned int bot_off = (k_t + 8u) * 32u + m_t * 4u;

    const unsigned char* x_ptr0 = packed_x + (size_t)r0 * k_half;
    const unsigned char* x_ptr1 = packed_x + (size_t)r1 * k_half;
    unsigned int k_lo_off  = m_t * 4u;
    unsigned int k_hi_off  = k_lo_off + 16u;

    float d00 = 0.f, d01 = 0.f, d02 = 0.f, d03 = 0.f;
    float d10 = 0.f, d11 = 0.f, d12 = 0.f, d13 = 0.f;
    unsigned int num_chunks = K >> 6;

    #pragma unroll 4
    for (unsigned int chunk = 0; chunk < num_chunks; chunk++) {
        unsigned int chunk_base = block_base + chunk * 512u;
        unsigned int k_chunk_b  = chunk << 5;

        unsigned int a0 = *(const unsigned int*)(packed_w + chunk_base + top_off);
        unsigned int a1 = *(const unsigned int*)(packed_w + chunk_base + bot_off);
        unsigned int a2 = *(const unsigned int*)(packed_w + chunk_base + top_off + 16u);
        unsigned int a3 = *(const unsigned int*)(packed_w + chunk_base + bot_off + 16u);
        unsigned int sfa0 = *(const unsigned int*)(scales_w + sfa_row_base + chunk * 512u);

        unsigned int b00 = *(const unsigned int*)(x_ptr0 + k_chunk_b + k_lo_off);
        unsigned int b01 = *(const unsigned int*)(x_ptr0 + k_chunk_b + k_hi_off);
        unsigned int sfb0 = *(const unsigned int*)(scales_x + sfb_row_base0 + chunk * 512u);

        unsigned int b10 = *(const unsigned int*)(x_ptr1 + k_chunk_b + k_lo_off);
        unsigned int b11 = *(const unsigned int*)(x_ptr1 + k_chunk_b + k_hi_off);
        unsigned int sfb1 = *(const unsigned int*)(scales_x + sfb_row_base1 + chunk * 512u);

        constexpr unsigned short tidA = 0, bidA = 0, tidB = 0, bidB = 0;
        asm volatile(
          "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
          "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
          : "+f"(d00), "+f"(d01), "+f"(d02), "+f"(d03)
          : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b00), "r"(b01),
            "r"(sfa0), "h"(bidA), "h"(tidA), "r"(sfb0), "h"(bidB), "h"(tidB));
        asm volatile(
          "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
          "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
          : "+f"(d10), "+f"(d11), "+f"(d12), "+f"(d13)
          : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b10), "r"(b11),
            "r"(sfa0), "h"(bidA), "h"(tidA), "r"(sfb1), "h"(bidB), "h"(tidB));
    }

    const float* rs = reinterpret_cast<const float*>((size_t)row_scale_ptr);
    unsigned int m_row_top = m_warp_base + (lane >> 2);
    unsigned int m_row_bot = m_row_top + 8u;
    unsigned int c0 = batch_tile_base + ((lane & 3u) << 1);
    unsigned int c1 = c0 + 1u;
    unsigned int c2 = c0 + 8u;
    unsigned int c3 = c1 + 8u;
    bool v0 = c0 < M_valid, v1 = c1 < M_valid, v2 = c2 < M_valid, v3 = c3 < M_valid;
    float sc0 = global_scale * ((rs && v0) ? rs[c0] : 1.0f);
    float sc1 = global_scale * ((rs && v1) ? rs[c1] : 1.0f);
    float sc2 = global_scale * ((rs && v2) ? rs[c2] : 1.0f);
    float sc3 = global_scale * ((rs && v3) ? rs[c3] : 1.0f);
    if (m_row_top < N) {
        if (v0) __stcs(out + (size_t)c0 * N + m_row_top, SYN_TO_OUT(d00 * sc0));
        if (v1) __stcs(out + (size_t)c1 * N + m_row_top, SYN_TO_OUT(d01 * sc1));
        if (v2) __stcs(out + (size_t)c2 * N + m_row_top, SYN_TO_OUT(d10 * sc2));
        if (v3) __stcs(out + (size_t)c3 * N + m_row_top, SYN_TO_OUT(d11 * sc3));
    }
    if (m_row_bot < N) {
        if (v0) __stcs(out + (size_t)c0 * N + m_row_bot, SYN_TO_OUT(d02 * sc0));
        if (v1) __stcs(out + (size_t)c1 * N + m_row_bot, SYN_TO_OUT(d03 * sc1));
        if (v2) __stcs(out + (size_t)c2 * N + m_row_bot, SYN_TO_OUT(d12 * sc2));
        if (v3) __stcs(out + (size_t)c3 * N + m_row_bot, SYN_TO_OUT(d13 * sc3));
    }
}

extern "C" __global__ void nvfp4_mma_gemm_shuf_n16_f16_w2(
    const unsigned char* __restrict__ packed_w,
    const unsigned char* __restrict__ scales_w,
    const unsigned char* __restrict__ packed_x,
    const unsigned char* __restrict__ scales_x,
    syn_out_t*           __restrict__ out,
    unsigned int N, unsigned int K,
    unsigned int sf_inner_dim_w, unsigned int sf_inner_dim_x,
    unsigned int M_valid, float global_scale, unsigned long long row_scale_ptr)
{
    mma_gemm_shuf_n16_impl<2>(packed_w, scales_w, packed_x, scales_x, out,
                              N, K, sf_inner_dim_w, sf_inner_dim_x, M_valid, global_scale, row_scale_ptr);
}

extern "C" __global__ void nvfp4_mma_gemm_shuf_n16_f16_w4(
    const unsigned char* __restrict__ packed_w,
    const unsigned char* __restrict__ scales_w,
    const unsigned char* __restrict__ packed_x,
    const unsigned char* __restrict__ scales_x,
    syn_out_t*           __restrict__ out,
    unsigned int N, unsigned int K,
    unsigned int sf_inner_dim_w, unsigned int sf_inner_dim_x,
    unsigned int M_valid, float global_scale, unsigned long long row_scale_ptr)
{
    mma_gemm_shuf_n16_impl<4>(packed_w, scales_w, packed_x, scales_x, out,
                              N, K, sf_inner_dim_w, sf_inner_dim_x, M_valid, global_scale, row_scale_ptr);
}

extern "C" __global__ void nvfp4_mma_gemm_shuf_n16_f16_w8(
    const unsigned char* __restrict__ packed_w,
    const unsigned char* __restrict__ scales_w,
    const unsigned char* __restrict__ packed_x,
    const unsigned char* __restrict__ scales_x,
    syn_out_t*           __restrict__ out,
    unsigned int N, unsigned int K,
    unsigned int sf_inner_dim_w, unsigned int sf_inner_dim_x,
    unsigned int M_valid, float global_scale, unsigned long long row_scale_ptr)
{
    mma_gemm_shuf_n16_impl<8>(packed_w, scales_w, packed_x, scales_x, out,
                              N, K, sf_inner_dim_w, sf_inner_dim_x, M_valid, global_scale, row_scale_ptr);
}

template <unsigned int WARPS_M, unsigned int WARPS_N>
__device__ __forceinline__ void mma_gemm_shuf_2d_impl(
    const unsigned char* __restrict__ packed_w,
    const unsigned char* __restrict__ scales_w,
    const unsigned char* __restrict__ packed_x,
    const unsigned char* __restrict__ scales_x,
    syn_out_t*           __restrict__ out,
    unsigned int N,
    unsigned int K,
    unsigned int sf_inner_dim_w,
    unsigned int sf_inner_dim_x,
    unsigned int M_valid,
    float global_scale,
    unsigned long long row_scale_ptr)
{
    constexpr unsigned int BLOCK_M = WARPS_M * 16;
    constexpr unsigned int BLOCK_N = WARPS_N * 8;
    constexpr unsigned int WARPS_TOTAL = WARPS_M * WARPS_N;
    (void)BLOCK_M; (void)WARPS_TOTAL;

    unsigned int k_half = K >> 1;

    unsigned int tid  = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31u;

    unsigned int warp_m_idx = warp / WARPS_N;
    unsigned int warp_n_idx = warp % WARPS_N;

    unsigned int m_warp_base = blockIdx.x * (WARPS_M * 16u) + warp_m_idx * 16u;
    unsigned int batch_warp_base = blockIdx.y * (WARPS_N * 8u) + warp_n_idx * 8u;

    if (m_warp_base >= N) return;

    unsigned int m_t = lane & 3u;
    unsigned int n_t = lane >> 2;

    unsigned int s_a = lane & 1u;
    unsigned int s_c = lane >> 2;
    unsigned int m_for_sfa = m_warp_base + s_a * 8u + s_c;
    unsigned int tile_row_w   = m_for_sfa >> 7;
    unsigned int local_outer_w  = m_for_sfa & 127u;
    unsigned int off_in_tile_w  = (local_outer_w & 31u) * 16u + (local_outer_w >> 5) * 4u;
    unsigned int sfa_row_base = tile_row_w * sf_inner_dim_w * 128u + off_in_tile_w;

    unsigned int sfb_row_global = batch_warp_base + (lane >> 2);
    unsigned int tile_row_x   = sfb_row_global >> 7;
    unsigned int local_outer_x  = sfb_row_global & 127u;
    unsigned int off_in_tile_x  = (local_outer_x & 31u) * 16u + (local_outer_x >> 5) * 4u;
    unsigned int sfb_row_base = tile_row_x * sf_inner_dim_x * 128u + off_in_tile_x;

    unsigned int m_block_warp = m_warp_base >> 4;
    unsigned int block_base = m_block_warp * (K >> 6) * 512u;
    unsigned int k_t = lane >> 2;
    unsigned int top_off = k_t * 32u + m_t * 4u;
    unsigned int bot_off = (k_t + 8u) * 32u + m_t * 4u;

    unsigned int x_row_off = (batch_warp_base + n_t) * k_half;
    unsigned int k_lo_off  = m_t * 4u;
    unsigned int k_hi_off  = k_lo_off + 16u;

    float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
    unsigned int num_chunks = K >> 6;

    for (unsigned int chunk = 0; chunk < num_chunks; chunk++) {
        unsigned int chunk_base = block_base + chunk * 512u;
        unsigned int k_chunk_b  = chunk << 5;

        unsigned int a0 = *(const unsigned int*)(packed_w + chunk_base + top_off);
        unsigned int a1 = *(const unsigned int*)(packed_w + chunk_base + bot_off);
        unsigned int a2 = *(const unsigned int*)(packed_w + chunk_base + top_off + 16u);
        unsigned int a3 = *(const unsigned int*)(packed_w + chunk_base + bot_off + 16u);

        unsigned int b0 = *(const unsigned int*)(packed_x + x_row_off + k_chunk_b + k_lo_off);
        unsigned int b1 = *(const unsigned int*)(packed_x + x_row_off + k_chunk_b + k_hi_off);

        unsigned int sfa0 = *(const unsigned int*)(scales_w + sfa_row_base + chunk * 512u);
        unsigned int sfb0 = *(const unsigned int*)(scales_x + sfb_row_base + chunk * 512u);

        constexpr unsigned short tidA = 0, bidA = 0, tidB = 0, bidB = 0;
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
          : "r"(a0),  "r"(a1),  "r"(a2),  "r"(a3),
            "r"(b0),  "r"(b1),
            "f"(d0),  "f"(d1),  "f"(d2),  "f"(d3),
            "r"(sfa0), "h"(bidA), "h"(tidA),
            "r"(sfb0), "h"(bidB), "h"(tidB));
        d0 = n0; d1 = n1; d2 = n2; d3 = n3;
    }

    const float* rs = reinterpret_cast<const float*>((size_t)row_scale_ptr);
    unsigned int m_row_top = m_warp_base + (lane >> 2);
    unsigned int m_row_bot = m_row_top + 8u;
    unsigned int batch_col0 = batch_warp_base + ((lane & 3u) << 1);
    unsigned int batch_col1 = batch_col0 + 1u;
    bool v0 = batch_col0 < M_valid, v1 = batch_col1 < M_valid;
    float sc0 = global_scale * ((rs && v0) ? rs[batch_col0] : 1.0f);
    float sc1 = global_scale * ((rs && v1) ? rs[batch_col1] : 1.0f);
    if (m_row_top < N) {
        if (v0) __stcs(out + (size_t)batch_col0 * N + m_row_top, SYN_TO_OUT(d0 * sc0));
        if (v1) __stcs(out + (size_t)batch_col1 * N + m_row_top, SYN_TO_OUT(d1 * sc1));
    }
    if (m_row_bot < N) {
        if (v0) __stcs(out + (size_t)batch_col0 * N + m_row_bot, SYN_TO_OUT(d2 * sc0));
        if (v1) __stcs(out + (size_t)batch_col1 * N + m_row_bot, SYN_TO_OUT(d3 * sc1));
    }
}

extern "C" __global__ void nvfp4_mma_gemm_shuf_2d_f16_2x2(
    const unsigned char* __restrict__ packed_w,
    const unsigned char* __restrict__ scales_w,
    const unsigned char* __restrict__ packed_x,
    const unsigned char* __restrict__ scales_x,
    syn_out_t*           __restrict__ out,
    unsigned int N, unsigned int K,
    unsigned int sf_inner_dim_w, unsigned int sf_inner_dim_x,
    unsigned int M_valid, float global_scale, unsigned long long row_scale_ptr)
{
    mma_gemm_shuf_2d_impl<2, 2>(packed_w, scales_w, packed_x, scales_x, out,
                                N, K, sf_inner_dim_w, sf_inner_dim_x, M_valid, global_scale, row_scale_ptr);
}

extern "C" __global__ void nvfp4_mma_gemm_shuf_2d_f16_4x2(
    const unsigned char* __restrict__ packed_w,
    const unsigned char* __restrict__ scales_w,
    const unsigned char* __restrict__ packed_x,
    const unsigned char* __restrict__ scales_x,
    syn_out_t*           __restrict__ out,
    unsigned int N, unsigned int K,
    unsigned int sf_inner_dim_w, unsigned int sf_inner_dim_x,
    unsigned int M_valid, float global_scale, unsigned long long row_scale_ptr)
{
    mma_gemm_shuf_2d_impl<4, 2>(packed_w, scales_w, packed_x, scales_x, out,
                                N, K, sf_inner_dim_w, sf_inner_dim_x, M_valid, global_scale, row_scale_ptr);
}

extern "C" __global__ void nvfp4_mma_gemm_shuf_2d_f16_4x4(
    const unsigned char* __restrict__ packed_w,
    const unsigned char* __restrict__ scales_w,
    const unsigned char* __restrict__ packed_x,
    const unsigned char* __restrict__ scales_x,
    syn_out_t*           __restrict__ out,
    unsigned int N, unsigned int K,
    unsigned int sf_inner_dim_w, unsigned int sf_inner_dim_x,
    unsigned int M_valid, float global_scale, unsigned long long row_scale_ptr)
{
    mma_gemm_shuf_2d_impl<4, 4>(packed_w, scales_w, packed_x, scales_x, out,
                                N, K, sf_inner_dim_w, sf_inner_dim_x, M_valid, global_scale, row_scale_ptr);
}

extern "C" __global__ void nvfp4_mma_gemm_shuf_2d_f16_8x4(
    const unsigned char* __restrict__ packed_w,
    const unsigned char* __restrict__ scales_w,
    const unsigned char* __restrict__ packed_x,
    const unsigned char* __restrict__ scales_x,
    syn_out_t*           __restrict__ out,
    unsigned int N, unsigned int K,
    unsigned int sf_inner_dim_w, unsigned int sf_inner_dim_x,
    unsigned int M_valid, float global_scale, unsigned long long row_scale_ptr)
{
    mma_gemm_shuf_2d_impl<8, 4>(packed_w, scales_w, packed_x, scales_x, out,
                                N, K, sf_inner_dim_w, sf_inner_dim_x, M_valid, global_scale, row_scale_ptr);
}

extern "C" __global__ void nvfp4_mma_gemm_shuf_2d_f16_4x8(
    const unsigned char* __restrict__ packed_w,
    const unsigned char* __restrict__ scales_w,
    const unsigned char* __restrict__ packed_x,
    const unsigned char* __restrict__ scales_x,
    syn_out_t*           __restrict__ out,
    unsigned int N, unsigned int K,
    unsigned int sf_inner_dim_w, unsigned int sf_inner_dim_x,
    unsigned int M_valid, float global_scale, unsigned long long row_scale_ptr)
{
    mma_gemm_shuf_2d_impl<4, 8>(packed_w, scales_w, packed_x, scales_x, out,
                                N, K, sf_inner_dim_w, sf_inner_dim_x, M_valid, global_scale, row_scale_ptr);
}

__device__ __forceinline__ unsigned int sf_off_in_tile(unsigned int row) {
    unsigned int lo = row & 127u;
    return (lo & 31u) * 16u + (lo >> 5) * 4u;
}

template <unsigned int WARPS_M, unsigned int WARPS_N, unsigned int MU, unsigned int NU>
__device__ __forceinline__ void mma_gemm_shuf_2dr_impl(
    const unsigned char* __restrict__ packed_w,
    const unsigned char* __restrict__ scales_w,
    const unsigned char* __restrict__ packed_x,
    const unsigned char* __restrict__ scales_x,
    syn_out_t*           __restrict__ out,
    unsigned int N,
    unsigned int K,
    unsigned int sf_inner_dim_w,
    unsigned int sf_inner_dim_x,
    unsigned int M_valid,
    float global_scale,
    unsigned long long row_scale_ptr)
{
    constexpr unsigned int BLOCK_M = WARPS_M * MU * 16u;
    constexpr unsigned int BLOCK_N = WARPS_N * NU * 8u;
    (void)BLOCK_M; (void)BLOCK_N;

    unsigned int k_half = K >> 1;
    unsigned int num_chunks = K >> 6;

    unsigned int tid  = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31u;

    unsigned int warp_m_idx = warp / WARPS_N;
    unsigned int warp_n_idx = warp % WARPS_N;

    unsigned int base_m = blockIdx.x * (WARPS_M * MU * 16u) + warp_m_idx * (MU * 16u);
    unsigned int base_n = blockIdx.y * (WARPS_N * NU * 8u) + warp_n_idx * (NU * 8u);

    unsigned int m_t = lane & 3u;
    unsigned int n_t = lane >> 2;
    unsigned int k_t = lane >> 2;
    unsigned int s_a = lane & 1u;
    unsigned int s_c = lane >> 2;

    unsigned int top_off = k_t * 32u + m_t * 4u;
    unsigned int bot_off = (k_t + 8u) * 32u + m_t * 4u;
    unsigned int k_lo_off = m_t * 4u;
    unsigned int k_hi_off = k_lo_off + 16u;

    unsigned int w_block_base[MU];
    unsigned int sfa_row_base[MU];
    #pragma unroll
    for (unsigned int mu = 0; mu < MU; mu++) {
        unsigned int m_sub = base_m + mu * 16u;
        w_block_base[mu] = (m_sub >> 4) * num_chunks * 512u;
        unsigned int m_for_sfa = m_sub + s_a * 8u + s_c;
        sfa_row_base[mu] = (m_for_sfa >> 7) * sf_inner_dim_w * 128u + sf_off_in_tile(m_for_sfa);
    }

    unsigned int x_row_off[NU];
    unsigned int sfb_row_base[NU];
    #pragma unroll
    for (unsigned int nu = 0; nu < NU; nu++) {
        unsigned int n_sub = base_n + nu * 8u;
        x_row_off[nu] = (n_sub + n_t) * k_half;

        unsigned int sfb_row_global = n_sub + n_t;
        sfb_row_base[nu] = (sfb_row_global >> 7) * sf_inner_dim_x * 128u + sf_off_in_tile(sfb_row_global);
    }

    float d[MU][NU][4];
    #pragma unroll
    for (unsigned int mu = 0; mu < MU; mu++)
        #pragma unroll
        for (unsigned int nu = 0; nu < NU; nu++) {
            d[mu][nu][0] = 0.f; d[mu][nu][1] = 0.f; d[mu][nu][2] = 0.f; d[mu][nu][3] = 0.f;
        }

    for (unsigned int chunk = 0; chunk < num_chunks; chunk++) {
        unsigned int chunk_off = chunk * 512u;
        unsigned int k_chunk_b = chunk << 5;

        unsigned int a[MU][4];
        unsigned int sfa[MU];
        #pragma unroll
        for (unsigned int mu = 0; mu < MU; mu++) {
            const unsigned char* wp = packed_w + w_block_base[mu] + chunk_off;
            a[mu][0] = *(const unsigned int*)(wp + top_off);
            a[mu][1] = *(const unsigned int*)(wp + bot_off);
            a[mu][2] = *(const unsigned int*)(wp + top_off + 16u);
            a[mu][3] = *(const unsigned int*)(wp + bot_off + 16u);
            sfa[mu] = *(const unsigned int*)(scales_w + sfa_row_base[mu] + chunk_off);
        }
        unsigned int b[NU][2];
        unsigned int sfb[NU];
        #pragma unroll
        for (unsigned int nu = 0; nu < NU; nu++) {
            const unsigned char* xp = packed_x + x_row_off[nu] + k_chunk_b;
            b[nu][0] = *(const unsigned int*)(xp + k_lo_off);
            b[nu][1] = *(const unsigned int*)(xp + k_hi_off);
            sfb[nu] = *(const unsigned int*)(scales_x + sfb_row_base[nu] + chunk_off);
        }

        constexpr unsigned short tidA = 0, bidA = 0, tidB = 0, bidB = 0;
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

extern "C" __global__ void nvfp4_mma_gemm_shuf_2dr_f16_2x2_m4n8_grouped(
    const unsigned long long* __restrict__ table,
    const unsigned char* __restrict__ packed_x, const unsigned char* __restrict__ scales_x,
    syn_out_t* __restrict__ out, unsigned int N, unsigned int K,
    unsigned int sf_inner_dim_w, unsigned int sf_inner_dim_x, unsigned int groups)
{
    unsigned int g = blockIdx.z;
    if (g >= groups) return;
    unsigned long long rr = table[2u * groups + g];
    unsigned int rows = (unsigned int)(rr & 0xffffffffull);
    unsigned int row_off = (unsigned int)(rr >> 32);
    if (blockIdx.y * 128u >= rows) return;
    const unsigned char* w  = reinterpret_cast<const unsigned char*>(table[g]);
    const unsigned char* ws = reinterpret_cast<const unsigned char*>(table[groups + g]);
    mma_gemm_shuf_2dr_impl<2, 2, 4, 8>(
        w, ws,
        packed_x + (size_t)row_off * (size_t)(K >> 1),
        scales_x + (size_t)(row_off >> 7) * (size_t)sf_inner_dim_x * 128u,
        out + (size_t)row_off * (size_t)N,
        N, K, sf_inner_dim_w, sf_inner_dim_x, rows, 1.0f, 0ull);
}

extern "C" __global__ void nvfp4_mma_gemm_shuf_2dr_f16_4x4_m2n2(
    const unsigned char* __restrict__ packed_w, const unsigned char* __restrict__ scales_w,
    const unsigned char* __restrict__ packed_x, const unsigned char* __restrict__ scales_x,
    syn_out_t* __restrict__ out, unsigned int N, unsigned int K,
    unsigned int sf_inner_dim_w, unsigned int sf_inner_dim_x,
    unsigned int M_valid, float global_scale, unsigned long long row_scale_ptr)
{
    mma_gemm_shuf_2dr_impl<4, 4, 2, 2>(packed_w, scales_w, packed_x, scales_x, out,
                                       N, K, sf_inner_dim_w, sf_inner_dim_x, M_valid, global_scale, row_scale_ptr);
}

extern "C" __global__ void nvfp4_mma_gemm_shuf_2dr_f16_4x2_m2n4(
    const unsigned char* __restrict__ packed_w, const unsigned char* __restrict__ scales_w,
    const unsigned char* __restrict__ packed_x, const unsigned char* __restrict__ scales_x,
    syn_out_t* __restrict__ out, unsigned int N, unsigned int K,
    unsigned int sf_inner_dim_w, unsigned int sf_inner_dim_x,
    unsigned int M_valid, float global_scale, unsigned long long row_scale_ptr)
{
    mma_gemm_shuf_2dr_impl<4, 2, 2, 4>(packed_w, scales_w, packed_x, scales_x, out,
                                       N, K, sf_inner_dim_w, sf_inner_dim_x, M_valid, global_scale, row_scale_ptr);
}

extern "C" __global__ void nvfp4_mma_gemm_shuf_2dr_f16_2x2_m2n2(
    const unsigned char* __restrict__ packed_w, const unsigned char* __restrict__ scales_w,
    const unsigned char* __restrict__ packed_x, const unsigned char* __restrict__ scales_x,
    syn_out_t* __restrict__ out, unsigned int N, unsigned int K,
    unsigned int sf_inner_dim_w, unsigned int sf_inner_dim_x,
    unsigned int M_valid, float global_scale, unsigned long long row_scale_ptr)
{
    mma_gemm_shuf_2dr_impl<2, 2, 2, 2>(packed_w, scales_w, packed_x, scales_x, out,
                                       N, K, sf_inner_dim_w, sf_inner_dim_x, M_valid, global_scale, row_scale_ptr);
}

extern "C" __global__ void nvfp4_mma_gemm_shuf_2dr_f16_2x2_m4n4(
    const unsigned char* __restrict__ packed_w, const unsigned char* __restrict__ scales_w,
    const unsigned char* __restrict__ packed_x, const unsigned char* __restrict__ scales_x,
    syn_out_t* __restrict__ out, unsigned int N, unsigned int K,
    unsigned int sf_inner_dim_w, unsigned int sf_inner_dim_x,
    unsigned int M_valid, float global_scale, unsigned long long row_scale_ptr)
{
    mma_gemm_shuf_2dr_impl<2, 2, 4, 4>(packed_w, scales_w, packed_x, scales_x, out,
                                       N, K, sf_inner_dim_w, sf_inner_dim_x, M_valid, global_scale, row_scale_ptr);
}

extern "C" __global__ void nvfp4_mma_gemm_shuf_2dr_f16_4x2_m2n8(
    const unsigned char* __restrict__ packed_w, const unsigned char* __restrict__ scales_w,
    const unsigned char* __restrict__ packed_x, const unsigned char* __restrict__ scales_x,
    syn_out_t* __restrict__ out, unsigned int N, unsigned int K,
    unsigned int sf_inner_dim_w, unsigned int sf_inner_dim_x,
    unsigned int M_valid, float global_scale, unsigned long long row_scale_ptr)
{
    mma_gemm_shuf_2dr_impl<4, 2, 2, 8>(packed_w, scales_w, packed_x, scales_x, out,
                                       N, K, sf_inner_dim_w, sf_inner_dim_x, M_valid, global_scale, row_scale_ptr);
}

extern "C" __global__ void nvfp4_mma_gemm_shuf_2dr_f16_2x2_m4n8(
    const unsigned char* __restrict__ packed_w, const unsigned char* __restrict__ scales_w,
    const unsigned char* __restrict__ packed_x, const unsigned char* __restrict__ scales_x,
    syn_out_t* __restrict__ out, unsigned int N, unsigned int K,
    unsigned int sf_inner_dim_w, unsigned int sf_inner_dim_x,
    unsigned int M_valid, float global_scale, unsigned long long row_scale_ptr)
{
    mma_gemm_shuf_2dr_impl<2, 2, 4, 8>(packed_w, scales_w, packed_x, scales_x, out,
                                       N, K, sf_inner_dim_w, sf_inner_dim_x, M_valid, global_scale, row_scale_ptr);
}
