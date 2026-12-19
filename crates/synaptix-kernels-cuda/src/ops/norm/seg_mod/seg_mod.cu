#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

#ifndef SYN_MX_SCALE_BYTE
#define SYN_MX_SCALE_BYTE
// Шкала блока MXFP8 (E8M0): 2^ceil(log2(amax/448)) — без обрезки максимума
// блока (как vLLM/обучение Mistral). Прежняя формула OCP 2^(floor(log2 amax)-8)
// обрезала до 12,5 % крупнейших значений блока (x/шкала до 511 > 448).
__device__ __forceinline__ unsigned char syn_mx_scale_byte(float amax) {
    unsigned b = __float_as_uint(amax / 448.0f);
    unsigned e = (b >> 23) & 0xFFu;
    if ((b & 0x7FFFFFu) && e < 254u) e += 1u;
    return (unsigned char)e;
}
#endif

__device__ __forceinline__ float qk_ld(const __half* p) { return __half2float(*p); }
__device__ __forceinline__ float qk_ld(const __nv_bfloat16* p) { return __bfloat162float(*p); }
__device__ __forceinline__ void qk_st(__half* p, float v) { *p = __float2half(v); }
__device__ __forceinline__ void qk_st(__nv_bfloat16* p, float v) { *p = __float2bfloat16(v); }

template <typename T, int VEC_N>
__device__ __forceinline__ void gate_residual_seg_impl(
    const T* __restrict__ x, const T* __restrict__ y, const T* __restrict__ g,
    const int* __restrict__ ridx, T* __restrict__ out, long long numel, int d)
{
    long long i = ((long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x) * VEC_N;
    if (i >= numel) return;
    long long row = i / d;
    int j = (int)(i - row * d);
    const T* g_row = g + (long long)ridx[row] * d;
    if (i + VEC_N <= numel && j + VEC_N <= d) {
        uint4 xv = *reinterpret_cast<const uint4*>(x + i);
        uint4 yv = *reinterpret_cast<const uint4*>(y + i);
        uint4 gv = *reinterpret_cast<const uint4*>(g_row + j);
        T xe[VEC_N], ye[VEC_N], ge[VEC_N], oe[VEC_N];
        *reinterpret_cast<uint4*>(xe) = xv;
        *reinterpret_cast<uint4*>(ye) = yv;
        *reinterpret_cast<uint4*>(ge) = gv;
        #pragma unroll
        for (int k = 0; k < VEC_N; ++k) {
            float yg = qk_ld(&ye[k]) * qk_ld(&ge[k]);
            T ygt; qk_st(&ygt, yg);
            float o = qk_ld(&xe[k]) + qk_ld(&ygt);
            qk_st(&oe[k], o);
        }
        *reinterpret_cast<uint4*>(out + i) = *reinterpret_cast<uint4*>(oe);
    } else {
        for (int k = 0; k < VEC_N && i + k < numel; ++k) {
            long long ii = i + k;
            long long r = ii / d;
            int jj = (int)(ii - r * d);
            float yg = qk_ld(y + ii) * qk_ld(g + (long long)ridx[r] * d + jj);
            T ygt; qk_st(&ygt, yg);
            qk_st(out + ii, qk_ld(x + ii) + qk_ld(&ygt));
        }
    }
}

extern "C" __global__ void gate_residual_seg_bf16(
    const __nv_bfloat16* x, const __nv_bfloat16* y, const __nv_bfloat16* g, const int* ridx,
    __nv_bfloat16* out, long long numel, int d)
{ gate_residual_seg_impl<__nv_bfloat16, 8>(x, y, g, ridx, out, numel, d); }

extern "C" __global__ void gate_residual_seg_f16(
    const __half* x, const __half* y, const __half* g, const int* ridx,
    __half* out, long long numel, int d)
{ gate_residual_seg_impl<__half, 8>(x, y, g, ridx, out, numel, d); }

template <typename T>
__device__ __forceinline__ void qk_norm_rope_impl(
    const T* __restrict__ x, const float* __restrict__ w,
    const float* __restrict__ cos_t, const float* __restrict__ sin_t,
    T* __restrict__ out, long long rows, int heads, int d, int rot_dim,
    int pos_off, float eps, int interleaved)
{
    __shared__ float s_n[8][256];
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    long long row = (long long)blockIdx.x * 8 + warp;
    if (row >= rows) return;
    const T* xr = x + row * d;
    int nw = d >> 5;

    float xv[8];
    float part[8];
    unsigned int mask = 0xFFFFFFFFu;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float v = (k < nw) ? qk_ld(xr + k * 32 + lane) : 0.0f;
        xv[k] = v;
        float local = v * v;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) local += __shfl_down_sync(mask, local, off, 32);
        part[k] = local;
    }
    float v = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float pk = __shfl_sync(mask, part[k], 0, 32);
        if (lane == k) v = pk;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(mask, v, off, 32);
    float sumsq = __shfl_sync(mask, v, 0, 32);
    float mean = sumsq / (float)d;
    float rms = rsqrtf(mean + eps);

    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        if (k < nw) {
            int t = k * 32 + lane;
            float wv = w[t];
            s_n[warp][t] = wv * xv[k] * rms;
        }
    }
    __syncwarp();

    int s = pos_off + (int)(row / heads);
    int half = rot_dim >> 1;
    T* orow = out + row * d;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        if (k < nw) {
            int t = k * 32 + lane;
            float result;
            if (t >= rot_dim) {
                result = s_n[warp][t];
            } else if (interleaved) {

                float c = cos_t[(size_t)s * rot_dim + t];
                float sn = sin_t[(size_t)s * rot_dim + t];
                float xn = s_n[warp][t];
                float xp = s_n[warp][t ^ 1];
                result = (t & 1) ? (xn * c + xp * sn) : (xn * c - xp * sn);
            } else {
                int idx = (t < half) ? t : (t - half);
                float c = cos_t[(size_t)s * half + idx];
                float sn = sin_t[(size_t)s * half + idx];
                float xn = s_n[warp][t];
                if (t < half) {
                    float xp = s_n[warp][t + half];
                    result = xn * c - xp * sn;
                } else {
                    float xp = s_n[warp][t - half];
                    result = xn * c + xp * sn;
                }
            }
            qk_st(orow + t, result);
        }
    }
}

extern "C" __global__ void qk_norm_rope_bf16(
    const __nv_bfloat16* x, const float* w, const float* cos_t, const float* sin_t,
    __nv_bfloat16* out, long long rows, int heads, int d, int rot_dim, int pos_off, float eps, int interleaved)
{ qk_norm_rope_impl<__nv_bfloat16>(x, w, cos_t, sin_t, out, rows, heads, d, rot_dim, pos_off, eps, interleaved); }

extern "C" __global__ void qk_norm_rope_f16(
    const __half* x, const float* w, const float* cos_t, const float* sin_t,
    __half* out, long long rows, int heads, int d, int rot_dim, int pos_off, float eps, int interleaved)
{ qk_norm_rope_impl<__half>(x, w, cos_t, sin_t, out, rows, heads, d, rot_dim, pos_off, eps, interleaved); }

__device__ __forceinline__ float smq_silu(float v) { return v / (1.0f + __expf(-v)); }

template <typename T>
__device__ __forceinline__ void silu_mul_quant_mxfp8_impl(
    const T* __restrict__ h, unsigned char* __restrict__ out_fp8,
    unsigned char* __restrict__ out_scales, int rows, int F)
{
    const int kb_total = F / 32;
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (long)rows * kb_total) return;
    const int row = (int)(idx / kb_total);
    const int kb = (int)(idx % kb_total);
    const T* g = h + (long)row * 2 * F + (long)kb * 32;
    const T* u = g + F;
    float v[32];
    float amax = 0.f;
    #pragma unroll
    for (int i = 0; i < 32; i++) {
        float a = smq_silu(qk_ld(g + i)) * qk_ld(u + i);
        T at; qk_st(&at, a);
        v[i] = qk_ld(&at);
        amax = fmaxf(amax, fabsf(v[i]));
    }
    unsigned char sbyte = syn_mx_scale_byte(amax);
    float sv = fmaxf(__uint_as_float(((unsigned)sbyte) << 23), 1e-12f);
    unsigned char ob[32];
    #pragma unroll
    for (int i = 0; i < 32; i++)
        ob[i] = __nv_fp8_e4m3(fminf(fmaxf(v[i] / sv, -448.0f), 448.0f)).__x;
    uint4* dst = reinterpret_cast<uint4*>(out_fp8 + (long)row * F + (long)kb * 32);
    dst[0] = *reinterpret_cast<uint4*>(&ob[0]);
    dst[1] = *reinterpret_cast<uint4*>(&ob[16]);
    out_scales[(long)row * kb_total + kb] = sbyte;
}

extern "C" __global__ void silu_mul_quant_mxfp8_bf16(
    const __nv_bfloat16* h, unsigned char* out_fp8, unsigned char* out_scales, int rows, int F)
{ silu_mul_quant_mxfp8_impl<__nv_bfloat16>(h, out_fp8, out_scales, rows, F); }

extern "C" __global__ void silu_mul_quant_mxfp8_f16(
    const __half* h, unsigned char* out_fp8, unsigned char* out_scales, int rows, int F)
{ silu_mul_quant_mxfp8_impl<__half>(h, out_fp8, out_scales, rows, F); }

__device__ __forceinline__ float lnp_block_sum(float acc, float* part) {
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
  unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5, nwarps = (blockDim.x + 31u) >> 5;
  if (lane == 0u) part[warp] = acc;
  __syncthreads();
  if (warp == 0u) {
    acc = (lane < nwarps) ? part[lane] : 0.0f;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
  }
  return acc;
}

template <typename T>
__device__ __forceinline__ void layer_norm_plain_impl(const T* __restrict__ x, T* __restrict__ y, long long n, float eps) {
  __shared__ float part[32];
  __shared__ float s_val;
  const T* xr = x + (long long)blockIdx.x * n;
  T* yr = y + (long long)blockIdx.x * n;
  float acc = 0.0f;
  for (long long j = threadIdx.x; j < n; j += blockDim.x) acc += qk_ld(xr + j);
  acc = lnp_block_sum(acc, part);
  if (threadIdx.x == 0) s_val = acc / (float)n;
  __syncthreads();
  float mean = s_val;
  __syncthreads();
  acc = 0.0f;
  for (long long j = threadIdx.x; j < n; j += blockDim.x) {
    float c = qk_ld(xr + j) - mean;
    acc += __fmul_rn(c, c);
  }
  acc = lnp_block_sum(acc, part);
  if (threadIdx.x == 0) {
    float var = acc / (float)n;
    float v = 1.0f * var + eps;
    s_val = 1.0f / sqrtf(v);
  }
  __syncthreads();
  float inv = s_val;
  for (long long j = threadIdx.x; j < n; j += blockDim.x) {
    float c = qk_ld(xr + j) - mean;
    qk_st(yr + j, c * inv);
  }
}

extern "C" __global__ void layer_norm_plain_bf16(const __nv_bfloat16* x, __nv_bfloat16* y, long long n, float eps)
{ layer_norm_plain_impl<__nv_bfloat16>(x, y, n, eps); }
extern "C" __global__ void layer_norm_plain_f16(const __half* x, __half* y, long long n, float eps)
{ layer_norm_plain_impl<__half>(x, y, n, eps); }
