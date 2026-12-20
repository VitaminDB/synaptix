#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

#ifndef SYN_MX_SCALE_BYTE
#define SYN_MX_SCALE_BYTE
__device__ __forceinline__ unsigned char syn_mx_scale_byte(float amax) {
    unsigned b = __float_as_uint(amax / 448.0f);
    unsigned e = (b >> 23) & 0xFFu;
    if ((b & 0x7FFFFFu) && e < 254u) e += 1u;
    return (unsigned char)e;
}
#endif

__device__ __forceinline__ float dr_ld(const __half* p) { return __half2float(*p); }
__device__ __forceinline__ float dr_ld(const __nv_bfloat16* p) { return __bfloat162float(*p); }
__device__ __forceinline__ __half dr_from_f32(float v, __half) { return __float2half(v); }
__device__ __forceinline__ __nv_bfloat16 dr_from_f32(float v, __nv_bfloat16) { return __float2bfloat16(v); }
__device__ __forceinline__ float dr_round(float v, __half) { return __half2float(__float2half(v)); }
__device__ __forceinline__ float dr_round(float v, __nv_bfloat16) { return __bfloat162float(__float2bfloat16(v)); }

__device__ __forceinline__ float dr_block_sum(float val, float* sm) {
    unsigned lane = threadIdx.x & 31u;
    unsigned warp = threadIdx.x >> 5;
    unsigned nwarps = blockDim.x >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        val += __shfl_xor_sync(0xFFFFFFFFu, val, off);
    }
    if (lane == 0u) sm[warp] = val;
    __syncthreads();
    if (warp == 0u) {
        float acc = (lane < nwarps) ? sm[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
        }
        if (lane == 0u) sm[0] = acc;
    }
    __syncthreads();
    return sm[0];
}

template <typename T>
__device__ __forceinline__ void rms_w_scale_quant_mxfp8_impl(
    const T* __restrict__ x,
    const T* __restrict__ w,
    const T* __restrict__ scale,
    unsigned char* __restrict__ out_fp8,
    unsigned char* __restrict__ out_scales,
    int M, int D, float eps)
{
    __shared__ float sm[32];
    int row = (int)blockIdx.x;
    if (row >= M) return;

    const T* xr = x + (long long)row * D;
    int tid = (int)threadIdx.x;
    int bdim = (int)blockDim.x;

    float sumsq = 0.0f;
    int n_vec = D >> 3;
    const uint4* xv = reinterpret_cast<const uint4*>(xr);
    for (int v = tid; v < n_vec; v += bdim) {
        uint4 u = xv[v];
        T elems[8];
        *reinterpret_cast<uint4*>(elems) = u;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float f = dr_ld(&elems[k]);
            sumsq = fmaf(f, f, sumsq);
        }
    }
    float total = dr_block_sum(sumsq, sm);
    float inv_rms = rsqrtf(total / (float)D + eps);

    int kb_total = D >> 5;
    int warp = tid >> 5;
    int lane = tid & 31;
    int nwarps = bdim >> 5;
    unsigned char* dst_fp8 = out_fp8 + (long long)row * D;
    unsigned char* dst_sc = out_scales + (long long)row * kb_total;

    for (int kb = warp; kb < kb_total; kb += nwarps) {
        int col = (kb << 5) + lane;
        float xn = dr_round(dr_ld(xr + col) * inv_rms * dr_ld(w + col), T{});
        float val = dr_round(xn * (1.0f + dr_ld(scale + col)), T{});
        float amax = fabsf(val);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        }
        unsigned char sbyte = syn_mx_scale_byte(amax);
        float sv = fmaxf(__uint_as_float(((unsigned)sbyte) << 23), 1e-12f);
        dst_fp8[col] = __nv_fp8_e4m3(fminf(fmaxf(val / sv, -448.0f), 448.0f)).__x;
        if (lane == 0) {
            dst_sc[kb] = sbyte;
        }
    }
}

template <typename T>
__device__ __forceinline__ void rms_gate_res_rms_mod_quant_mxfp8_impl(
    const T* __restrict__ x,
    const T* __restrict__ o,
    const T* __restrict__ w_o,
    const T* __restrict__ gate_raw,
    T* __restrict__ x_out,
    const T* __restrict__ w_next,
    const T* __restrict__ scale_next,
    unsigned char* __restrict__ out_fp8,
    unsigned char* __restrict__ out_scales,
    int M, int D, float eps)
{
    __shared__ float sm[32];
    int row = (int)blockIdx.x;
    if (row >= M) return;

    const T* xr = x + (long long)row * D;
    const T* orow = o + (long long)row * D;
    T* xout_r = x_out + (long long)row * D;
    int tid = (int)threadIdx.x;
    int bdim = (int)blockDim.x;
    int n_vec = D >> 3;

    float sumsq_o = 0.0f;
    const uint4* ov = reinterpret_cast<const uint4*>(orow);
    for (int v = tid; v < n_vec; v += bdim) {
        uint4 u = ov[v];
        T elems[8];
        *reinterpret_cast<uint4*>(elems) = u;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float f = dr_ld(&elems[k]);
            sumsq_o = fmaf(f, f, sumsq_o);
        }
    }
    float total_o = dr_block_sum(sumsq_o, sm);
    float inv_rms_o = rsqrtf(total_o / (float)D + eps);

    const uint4* xv = reinterpret_cast<const uint4*>(xr);
    const uint4* wov = reinterpret_cast<const uint4*>(w_o);
    const uint4* gv = reinterpret_cast<const uint4*>(gate_raw);
    uint4* outv = reinterpret_cast<uint4*>(xout_r);

    float sumsq_x = 0.0f;
    bool do_next = (w_next != nullptr);
    for (int v = tid; v < n_vec; v += bdim) {
        T xe[8], oe[8], we[8], ge[8], re[8];
        *reinterpret_cast<uint4*>(xe) = xv[v];
        *reinterpret_cast<uint4*>(oe) = ov[v];
        *reinterpret_cast<uint4*>(we) = wov[v];
        *reinterpret_cast<uint4*>(ge) = gv[v];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float on = dr_round(dr_ld(&oe[k]) * inv_rms_o * dr_ld(&we[k]), T{});
            float g = dr_round(tanhf(dr_ld(&ge[k])), T{});
            float yg = dr_round(on * g, T{});
            T xr_t = dr_from_f32(dr_ld(&xe[k]) + yg, T{});
            re[k] = xr_t;
            if (do_next) {
                float xf = dr_ld(&xr_t);
                sumsq_x = fmaf(xf, xf, sumsq_x);
            }
        }
        outv[v] = *reinterpret_cast<uint4*>(re);
    }

    if (!do_next) return;

    float total_x = dr_block_sum(sumsq_x, sm);
    float inv_rms_x = rsqrtf(total_x / (float)D + eps);

    int kb_total = D >> 5;
    int warp = tid >> 5;
    int lane = tid & 31;
    int nwarps = bdim >> 5;
    unsigned char* dst_fp8 = out_fp8 + (long long)row * D;
    unsigned char* dst_sc = out_scales + (long long)row * kb_total;

    for (int kb = warp; kb < kb_total; kb += nwarps) {
        int col = (kb << 5) + lane;
        float xn = dr_round(dr_ld(xout_r + col) * inv_rms_x * dr_ld(w_next + col), T{});
        float val = dr_round(xn * (1.0f + dr_ld(scale_next + col)), T{});
        float amax = fabsf(val);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        }
        unsigned char sbyte = syn_mx_scale_byte(amax);
        float sv = fmaxf(__uint_as_float(((unsigned)sbyte) << 23), 1e-12f);
        dst_fp8[col] = __nv_fp8_e4m3(fminf(fmaxf(val / sv, -448.0f), 448.0f)).__x;
        if (lane == 0) {
            dst_sc[kb] = sbyte;
        }
    }
}

template <typename T>
__device__ __forceinline__ void qkv_qk_norm_rope_inplace_impl(
    T* __restrict__ qkv,
    const T* __restrict__ norm_q,
    const T* __restrict__ norm_k,
    const float* __restrict__ cos_t,
    const float* __restrict__ sin_t,
    int S, int H, int D, float eps)
{
    int warp = (int)(threadIdx.x >> 5);
    int lane = (int)(threadIdx.x & 31);
    long long wid = (long long)blockIdx.x * (long long)(blockDim.x >> 5) + warp;
    long long total_warps = 2LL * (long long)S * (long long)H;
    if (wid >= total_warps) return;

    int h = (int)(wid % H);
    long long tmp = wid / H;
    int is_k = (int)(tmp & 1LL);
    int s = (int)(tmp >> 1);

    int half = D >> 1;
    int passes = half >> 5;
    T* vec = qkv + ((long long)s * 3LL + (long long)is_k) * (long long)H * (long long)D + (long long)h * (long long)D;
    const T* w = is_k ? norm_k : norm_q;

    float x_lo[8];
    float x_hi[8];
    float sumsq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        if (k < passes) {
            int j = (k << 5) + lane;
            float a = dr_ld(vec + j);
            float b = dr_ld(vec + j + half);
            x_lo[k] = a;
            x_hi[k] = b;
            sumsq = fmaf(a, a, sumsq);
            sumsq = fmaf(b, b, sumsq);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sumsq += __shfl_xor_sync(0xFFFFFFFFu, sumsq, off);
    }
    float inv_rms = rsqrtf(sumsq / (float)D + eps);

    const float* cs = cos_t + (long long)s * half;
    const float* sn = sin_t + (long long)s * half;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        if (k < passes) {
            int j = (k << 5) + lane;
            float a = dr_round(x_lo[k] * inv_rms * dr_ld(w + j), T{});
            float b = dr_round(x_hi[k] * inv_rms * dr_ld(w + j + half), T{});
            float c = cs[j];
            float si = sn[j];
            vec[j] = dr_from_f32(a * c - b * si, T{});
            vec[j + half] = dr_from_f32(b * c + a * si, T{});
        }
    }
}

extern "C" {

__global__ void rms_w_scale_quant_mxfp8_bf16(
    const __nv_bfloat16* x, const __nv_bfloat16* w, const __nv_bfloat16* scale,
    unsigned char* out_fp8, unsigned char* out_scales, int M, int D, float eps) {
    rms_w_scale_quant_mxfp8_impl<__nv_bfloat16>(x, w, scale, out_fp8, out_scales, M, D, eps);
}

__global__ void rms_w_scale_quant_mxfp8_f16(
    const __half* x, const __half* w, const __half* scale,
    unsigned char* out_fp8, unsigned char* out_scales, int M, int D, float eps) {
    rms_w_scale_quant_mxfp8_impl<__half>(x, w, scale, out_fp8, out_scales, M, D, eps);
}

__global__ void rms_gate_res_rms_mod_quant_mxfp8_bf16(
    const __nv_bfloat16* x, const __nv_bfloat16* o, const __nv_bfloat16* w_o, const __nv_bfloat16* gate_raw,
    __nv_bfloat16* x_out, const __nv_bfloat16* w_next, const __nv_bfloat16* scale_next,
    unsigned char* out_fp8, unsigned char* out_scales, int M, int D, float eps) {
    rms_gate_res_rms_mod_quant_mxfp8_impl<__nv_bfloat16>(
        x, o, w_o, gate_raw, x_out, w_next, scale_next, out_fp8, out_scales, M, D, eps);
}

__global__ void rms_gate_res_rms_mod_quant_mxfp8_f16(
    const __half* x, const __half* o, const __half* w_o, const __half* gate_raw,
    __half* x_out, const __half* w_next, const __half* scale_next,
    unsigned char* out_fp8, unsigned char* out_scales, int M, int D, float eps) {
    rms_gate_res_rms_mod_quant_mxfp8_impl<__half>(
        x, o, w_o, gate_raw, x_out, w_next, scale_next, out_fp8, out_scales, M, D, eps);
}

__global__ void qkv_qk_norm_rope_inplace_bf16(
    __nv_bfloat16* qkv, const __nv_bfloat16* norm_q, const __nv_bfloat16* norm_k,
    const float* cos_t, const float* sin_t, int S, int H, int D, float eps) {
    qkv_qk_norm_rope_inplace_impl<__nv_bfloat16>(qkv, norm_q, norm_k, cos_t, sin_t, S, H, D, eps);
}

__global__ void qkv_qk_norm_rope_inplace_f16(
    __half* qkv, const __half* norm_q, const __half* norm_k,
    const float* cos_t, const float* sin_t, int S, int H, int D, float eps) {
    qkv_qk_norm_rope_inplace_impl<__half>(qkv, norm_q, norm_k, cos_t, sin_t, S, H, D, eps);
}

}
