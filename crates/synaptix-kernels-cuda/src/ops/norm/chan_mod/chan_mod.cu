// Канальная RMS-норма видео-VAE (K-VAE Kandinsky 6 и похожие) одним проходом:
//   n   = rnd(x / max(‖x[:, p]‖₂, 1e-12))      — норма по каналам в F32
//   v   = rnd(rnd(n · scale) · γ[c])           — `F.normalize(x)·√C·γ`
//   v   = rnd(rnd(v · y[c, q]) + b[c, q])      — модуляция латентом (если y)
//   out = rnd(silu(v))                          — если silu
// x — `[C, T, H, W]` (батч 1) BF16/F16, γ — `[C]` того же типа; y/b — малый
// латент `[C, Tz, Hz, Wz]`, позиция q = (tmap[t], h / fh, w / fw): «ближайший»
// без растяжения в памяти. Поток — одна позиция p, цикл по каналам (чтение
// сливается по позициям).
#include <cuda_fp16.h>
#include <cuda_bf16.h>

__device__ __forceinline__ float cm_f(__half v) { return __half2float(v); }
__device__ __forceinline__ float cm_f(__nv_bfloat16 v) { return __bfloat162float(v); }
template <typename T> __device__ __forceinline__ T cm_t(float v);
template <> __device__ __forceinline__ __half cm_t<__half>(float v) { return __float2half_rn(v); }
template <> __device__ __forceinline__ __nv_bfloat16 cm_t<__nv_bfloat16>(float v) { return __float2bfloat16_rn(v); }
template <typename T> __device__ __forceinline__ float cm_r(float v) { return cm_f(cm_t<T>(v)); }

template <typename T>
__device__ __forceinline__ void chan_mod_impl(const T* __restrict__ x, const T* __restrict__ gamma, const T* __restrict__ y,
                                              const T* __restrict__ b, const int* __restrict__ tmap, T* __restrict__ out,
                                              int C, int Tn, int H, int W, int Tz, int Hz, int Wz, int fh, int fw,
                                              float scale, int silu) {
  const long P = (long)Tn * H * W;
  const long p = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= P) return;
  float ss = 0.f;
  for (int c = 0; c < C; c++) {
    const float v = cm_f(x[(long)c * P + p]);
    ss += v * v;
  }
  const float inv = 1.f / fmaxf(sqrtf(ss), 1e-12f);
  long q = 0, Pz = 0;
  if (y) {
    const int t = (int)(p / ((long)H * W));
    const int hw = (int)(p % ((long)H * W));
    const int h = hw / W, w = hw % W;
    const int tz = tmap ? tmap[t] : t;
    q = ((long)tz * Hz + h / fh) * Wz + w / fw;
    Pz = (long)Tz * Hz * Wz;
  }
  for (int c = 0; c < C; c++) {
    float v = cm_r<T>(cm_f(x[(long)c * P + p]) * inv);
    v = cm_r<T>(v * scale);
    v = cm_r<T>(v * cm_f(gamma[c]));
    if (y) {
      v = cm_r<T>(v * cm_f(y[(long)c * Pz + q]));
      v = cm_r<T>(v + cm_f(b[(long)c * Pz + q]));
    }
    if (silu) v = v / (1.f + __expf(-v));
    out[(long)c * P + p] = cm_t<T>(v);
  }
}

#define CM_ENTRY(NAME, T)                                                                                            \
  extern "C" __global__ void __launch_bounds__(256) NAME(const T* x, const T* gamma, const T* y, const T* b, const int* tmap, \
                                                         T* out, int C, int Tn, int H, int W, int Tz, int Hz, int Wz, \
                                                         int fh, int fw, float scale, int silu) {                       \
    chan_mod_impl<T>(x, gamma, y, b, tmap, out, C, Tn, H, W, Tz, Hz, Wz, fh, fw, scale, silu);                         \
  }
CM_ENTRY(chan_mod_bf16, __nv_bfloat16)
CM_ENTRY(chan_mod_f16, __half)

// То же в раскладке «каналы последними»: x `[T, H, W, C]`, y/b `[Tz, Hz, Wz, C]`.
// Варп на позицию, каналы — по линиям варпа (чтение подряд).
template <typename T>
__device__ __forceinline__ void chan_mod_cl_impl(const T* __restrict__ x, const T* __restrict__ gamma, const T* __restrict__ y,
                                                 const T* __restrict__ b, const int* __restrict__ tmap, T* __restrict__ out,
                                                 int C, int Tn, int H, int W, int Tz, int Hz, int Wz, int fh, int fw,
                                                 float scale, int silu) {
  const long P = (long)Tn * H * W;
  const long p = ((long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (p >= P) return;
  const T* xr = x + p * C;
  float ss = 0.f;
  for (int c = lane; c < C; c += 32) {
    const float v = cm_f(xr[c]);
    ss += v * v;
  }
  for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  const float inv = 1.f / fmaxf(sqrtf(ss), 1e-12f);
  const T* yr = nullptr;
  const T* br = nullptr;
  if (y) {
    const int t = (int)(p / ((long)H * W));
    const int hw = (int)(p % ((long)H * W));
    const int h = hw / W, w = hw % W;
    const int tz = tmap ? tmap[t] : t;
    const long q = ((long)tz * Hz + h / fh) * Wz + w / fw;
    yr = y + q * C;
    br = b + q * C;
  }
  T* orow = out + p * C;
  for (int c = lane; c < C; c += 32) {
    float v = cm_r<T>(cm_f(xr[c]) * inv);
    v = cm_r<T>(v * scale);
    v = cm_r<T>(v * cm_f(gamma[c]));
    if (yr) {
      v = cm_r<T>(v * cm_f(yr[c]));
      v = cm_r<T>(v + cm_f(br[c]));
    }
    if (silu) v = v / (1.f + __expf(-v));
    orow[c] = cm_t<T>(v);
  }
}

#define CM_CL_ENTRY(NAME, T)                                                                                         \
  extern "C" __global__ void __launch_bounds__(256) NAME(const T* x, const T* gamma, const T* y, const T* b, const int* tmap, \
                                                         T* out, int C, int Tn, int H, int W, int Tz, int Hz, int Wz, \
                                                         int fh, int fw, float scale, int silu) {                       \
    chan_mod_cl_impl<T>(x, gamma, y, b, tmap, out, C, Tn, H, W, Tz, Hz, Wz, fh, fw, scale, silu);                      \
  }
CM_CL_ENTRY(chan_mod_cl_bf16, __nv_bfloat16)
CM_CL_ENTRY(chan_mod_cl_f16, __half)
