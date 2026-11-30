#include <cuda_fp16.h>
#include <cuda_bf16.h>

__device__ __forceinline__ float cf_ld(const float* p) { return *p; }
__device__ __forceinline__ float cf_ld(const __half* p) { return __half2float(*p); }
__device__ __forceinline__ float cf_ld(const __nv_bfloat16* p) { return __bfloat162float(*p); }

__device__ __forceinline__ void cf_st(float* p, float v) { *p = v; }
__device__ __forceinline__ void cf_st(__half* p, float v) { *p = __float2half(v); }
__device__ __forceinline__ void cf_st(__nv_bfloat16* p, float v) { *p = __float2bfloat16(v); }

template <typename T>
__device__ __forceinline__ void chunk_compute_impl(
    const T* __restrict__ x,
    const T* __restrict__ state,
    const T* __restrict__ w,
    T* __restrict__ out,
    int T_in, int C, int K, int apply_silu) {
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  int t = blockIdx.y;
  if (c >= C || t >= T_in) return;
  int km1 = K - 1;
  const T* wc = w + (long)c * K;
  float acc = 0.0f;

  for (int j = 0; j < K; ++j) {
    int e = t + j;
    float val;
    if (e < km1) {
      val = cf_ld(state + (long)e * C + c);
    } else {
      val = cf_ld(x + (long)(e - km1) * C + c);
    }
    acc += cf_ld(wc + j) * val;
  }
  if (apply_silu) acc = acc / (1.0f + expf(-acc));
  cf_st(out + (long)t * C + c, acc);
}

template <typename T>
__device__ __forceinline__ void chunk_state_update_impl(
    const T* __restrict__ x,
    T* __restrict__ state,
    int T_in, int C, int K) {
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= C) return;
  int km1 = K - 1;

  float buf[8];
  for (int j = 0; j < km1; ++j) {
    int e = T_in + j;
    if (e < km1) {
      buf[j] = cf_ld(state + (long)e * C + c);
    } else {
      buf[j] = cf_ld(x + (long)(e - km1) * C + c);
    }
  }
  for (int j = 0; j < km1; ++j) {
    cf_st(state + (long)j * C + c, buf[j]);
  }
}

extern "C" __global__ void causal_conv1d_chunk_compute_f32(
    const float* x, const float* state, const float* w, float* out,
    int T_in, int C, int K, int apply_silu) {
  chunk_compute_impl<float>(x, state, w, out, T_in, C, K, apply_silu);
}
extern "C" __global__ void causal_conv1d_chunk_compute_f16(
    const __half* x, const __half* state, const __half* w, __half* out,
    int T_in, int C, int K, int apply_silu) {
  chunk_compute_impl<__half>(x, state, w, out, T_in, C, K, apply_silu);
}
extern "C" __global__ void causal_conv1d_chunk_compute_bf16(
    const __nv_bfloat16* x, const __nv_bfloat16* state, const __nv_bfloat16* w,
    __nv_bfloat16* out, int T_in, int C, int K, int apply_silu) {
  chunk_compute_impl<__nv_bfloat16>(x, state, w, out, T_in, C, K, apply_silu);
}

extern "C" __global__ void causal_conv1d_chunk_update_state_f32(
    const float* x, float* state, int T_in, int C, int K) {
  chunk_state_update_impl<float>(x, state, T_in, C, K);
}
extern "C" __global__ void causal_conv1d_chunk_update_state_f16(
    const __half* x, __half* state, int T_in, int C, int K) {
  chunk_state_update_impl<__half>(x, state, T_in, C, K);
}
extern "C" __global__ void causal_conv1d_chunk_update_state_bf16(
    const __nv_bfloat16* x, __nv_bfloat16* state, int T_in, int C, int K) {
  chunk_state_update_impl<__nv_bfloat16>(x, state, T_in, C, K);
}
