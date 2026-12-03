// Слитые шаги блока DiT с AdaLN-модуляцией (Kandinsky 5/6 и похожие): по строке
// `[d]` потока остатка BF16/F16 одним запуском
//   v = x                       (если y == 0)
//   v = rnd(x + gate · y)       (gate == 0 → 1)
//   v = rnd(v + bias)           (если bias != 0)
//   xout = v                    (если xout != 0)
//   nout = rnd(LN(v) · (1 + scale) + shift)   (если nout != 0; scale/shift могут быть 0)
// rnd — округление к типу потока, как `(a.float() + g.float() * b.float()).to(dtype)`
// у torch: каждое сложение отдельно, без FMA. LN без аффинных весов, дисперсия
// смещённая, eps — параметр. gate/bias/scale/shift — F32 `[d]`.
#include <cuda_fp16.h>
#include <cuda_bf16.h>

__device__ __forceinline__ float dm_f(__half v) { return __half2float(v); }
__device__ __forceinline__ float dm_f(__nv_bfloat16 v) { return __bfloat162float(v); }
template <typename T> __device__ __forceinline__ T dm_t(float v);
template <> __device__ __forceinline__ __half dm_t<__half>(float v) { return __float2half_rn(v); }
template <> __device__ __forceinline__ __nv_bfloat16 dm_t<__nv_bfloat16>(float v) { return __float2bfloat16_rn(v); }

__device__ __forceinline__ float dm_block_sum(float v, float* red) {
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
  __syncthreads();
  if (l == 0) red[w] = v;
  __syncthreads();
  const int nw = blockDim.x >> 5;
  float s = 0.f;
  for (int i = 0; i < nw; ++i) s += red[i];
  return s;
}

template <typename T>
__device__ __forceinline__ void dit_mod_impl(const T* __restrict__ x, const T* __restrict__ y, const float* __restrict__ gate,
                                             const float* __restrict__ bias, const float* __restrict__ scale,
                                             const float* __restrict__ shift, T* __restrict__ xout, T* __restrict__ nout,
                                             unsigned d, float eps) {
  extern __shared__ float row[];
  __shared__ float red[32];
  const size_t base = (size_t)blockIdx.x * d;
  float s = 0.f;
  for (unsigned c = threadIdx.x; c < d; c += blockDim.x) {
    float v = dm_f(x[base + c]);
    if (y) {
      const float g = gate ? gate[c] : 1.f;
      v = dm_f(dm_t<T>(__fadd_rn(v, __fmul_rn(g, dm_f(y[base + c])))));
    }
    if (bias) v = dm_f(dm_t<T>(__fadd_rn(v, bias[c])));
    if (xout) xout[base + c] = dm_t<T>(v);
    row[c] = v;
    s += v;
  }
  if (!nout) return;
  const float mean = dm_block_sum(s, red) / (float)d;
  float q = 0.f;
  for (unsigned c = threadIdx.x; c < d; c += blockDim.x) {
    const float t = row[c] - mean;
    q += t * t;
  }
  const float rstd = rsqrtf(dm_block_sum(q, red) / (float)d + eps);
  for (unsigned c = threadIdx.x; c < d; c += blockDim.x) {
    float n = (row[c] - mean) * rstd;
    if (scale) n = __fmul_rn(n, __fadd_rn(scale[c], 1.f));
    if (shift) n = __fadd_rn(n, shift[c]);
    nout[base + c] = dm_t<T>(n);
  }
}

#define DM_ENTRY(NAME, T)                                                                                          \
  extern "C" __global__ void __launch_bounds__(512) NAME(const T* x, const T* y, const float* gate, const float* bias, \
                                                         const float* scale, const float* shift, T* xout, T* nout,  \
                                                         unsigned d, float eps) {                                   \
    dit_mod_impl<T>(x, y, gate, bias, scale, shift, xout, nout, d, eps);                                            \
  }
DM_ENTRY(dit_mod_bf16, __nv_bfloat16)
DM_ENTRY(dit_mod_f16, __half)
