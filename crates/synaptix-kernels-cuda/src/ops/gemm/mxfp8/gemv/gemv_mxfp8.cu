#include <cuda_fp16.h>
#include <cuda_fp8.h>

#ifdef SYN_OUT_BF16
#include <cuda_bf16.h>
typedef __nv_bfloat16 syn_out_t;
typedef __nv_bfloat162 syn_out2_t;
#define SYN_TO_OUT(v) __float2bfloat16(v)
#define SYN_ACT2_TO_F2(v) __bfloat1622float2(v)
#else
typedef __half syn_out_t;
typedef __half2 syn_out2_t;
#define SYN_TO_OUT(v) __float2half(v)
#define SYN_ACT2_TO_F2(v) __half22float2(v)
#endif

__device__ __forceinline__ float gemv_mxfp8_row(const __nv_fp8_e4m3 *__restrict__ w,
                                                const unsigned char *__restrict__ sw,
                                                const __nv_fp8_e4m3 *__restrict__ x,
                                                const unsigned char *__restrict__ sx,
                                                int row, int K, int lane) {
  const int kb = K / 32;

  float acc = 0.f;
  for (int b = lane; b < kb; b += 32) {
    float sw_v = __uint_as_float((unsigned)sw[(long)row * kb + b] << 23);
    float sx_v = __uint_as_float((unsigned)sx[b] << 23);

    const uint4 *wp = reinterpret_cast<const uint4 *>(w + (long)row * K + (long)b * 32);
    const uint4 *xp = reinterpret_cast<const uint4 *>(x + (long)b * 32);
    uint4 wv0 = wp[0], wv1 = wp[1];
    uint4 xv0 = xp[0], xv1 = xp[1];
    const __nv_fp8_e4m3 *wb0 = reinterpret_cast<const __nv_fp8_e4m3 *>(&wv0);
    const __nv_fp8_e4m3 *wb1 = reinterpret_cast<const __nv_fp8_e4m3 *>(&wv1);
    const __nv_fp8_e4m3 *xb0 = reinterpret_cast<const __nv_fp8_e4m3 *>(&xv0);
    const __nv_fp8_e4m3 *xb1 = reinterpret_cast<const __nv_fp8_e4m3 *>(&xv1);
    float dot = 0.f;
#pragma unroll
    for (int i = 0; i < 16; i++)
      dot += float(wb0[i]) * float(xb0[i]);
#pragma unroll
    for (int i = 0; i < 16; i++)
      dot += float(wb1[i]) * float(xb1[i]);
    acc += sw_v * sx_v * dot;
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    acc += __shfl_down_sync(0xffffffffu, acc, o);
  return acc;
}

extern "C" __global__ void gemv_mxfp8_e4m3(const __nv_fp8_e4m3 *__restrict__ w,
                                           const unsigned char *__restrict__ sw,
                                           const __nv_fp8_e4m3 *__restrict__ x,
                                           const unsigned char *__restrict__ sx,
                                           syn_out_t *__restrict__ out, int N, int K) {
  const int warps = blockDim.x >> 5;
  const int row = blockIdx.x * warps + (threadIdx.x >> 5);
  if (row >= N)
    return;
  const int lane = threadIdx.x & 31;
  float acc = gemv_mxfp8_row(w, sw, x, sx, row, K, lane);
  if (lane == 0)
    out[row] = SYN_TO_OUT(acc);
}

extern "C" __global__ void gemv_mxfp8_e4m3_grouped(
    unsigned long long w0, unsigned long long sw0, unsigned long long o0, int n0,
    unsigned long long w1, unsigned long long sw1, unsigned long long o1, int n1,
    unsigned long long w2, unsigned long long sw2, unsigned long long o2, int n2,
    const __nv_fp8_e4m3 *__restrict__ x, const unsigned char *__restrict__ sx, int K) {
  const int warps = blockDim.x >> 5;
  int grow = blockIdx.x * warps + (threadIdx.x >> 5);
  unsigned long long wu, su, ou; int n;
  if (grow < n0) { wu = w0; su = sw0; ou = o0; n = n0; }
  else if (grow < n0 + n1) { grow -= n0; wu = w1; su = sw1; ou = o1; n = n1; }
  else { grow -= n0 + n1; wu = w2; su = sw2; ou = o2; n = n2; }
  if (grow >= n)
    return;
  const __nv_fp8_e4m3 *w = (const __nv_fp8_e4m3 *)(size_t)wu;
  const unsigned char *sw = (const unsigned char *)(size_t)su;
  syn_out_t *out = (syn_out_t *)(size_t)ou;
  const int lane = threadIdx.x & 31;
  float acc = gemv_mxfp8_row(w, sw, x, sx, grow, K, lane);
  if (lane == 0)
    out[grow] = SYN_TO_OUT(acc);
}

__device__ __forceinline__ float gemv_mxfp8_a16_row(const __nv_fp8_e4m3 *__restrict__ w,
                                                    const unsigned char *__restrict__ sw,
                                                    const syn_out_t *__restrict__ x,
                                                    int row, int K, int lane) {
  const int kb = K / 32;
  float acc = 0.f;
  for (int b = lane; b < kb; b += 32) {
    const float sw_v = __uint_as_float((unsigned)sw[(long)row * kb + b] << 23);
    const uint4 *wp = reinterpret_cast<const uint4 *>(w + (long)row * K + (long)b * 32);
    const uint4 *xp = reinterpret_cast<const uint4 *>(x + (long)b * 32);
    uint4 wv0 = wp[0], wv1 = wp[1];
    uint4 xv0 = xp[0], xv1 = xp[1], xv2 = xp[2], xv3 = xp[3];
    const __nv_fp8_e4m3 *wb0 = reinterpret_cast<const __nv_fp8_e4m3 *>(&wv0);
    const __nv_fp8_e4m3 *wb1 = reinterpret_cast<const __nv_fp8_e4m3 *>(&wv1);
    const syn_out2_t *xh0 = reinterpret_cast<const syn_out2_t *>(&xv0);
    const syn_out2_t *xh1 = reinterpret_cast<const syn_out2_t *>(&xv1);
    const syn_out2_t *xh2 = reinterpret_cast<const syn_out2_t *>(&xv2);
    const syn_out2_t *xh3 = reinterpret_cast<const syn_out2_t *>(&xv3);
    float dot = 0.f;
#pragma unroll
    for (int i = 0; i < 4; i++) {
      float2 f = SYN_ACT2_TO_F2(xh0[i]);
      dot = fmaf(float(wb0[2 * i]), f.x, dot);
      dot = fmaf(float(wb0[2 * i + 1]), f.y, dot);
    }
#pragma unroll
    for (int i = 0; i < 4; i++) {
      float2 f = SYN_ACT2_TO_F2(xh1[i]);
      dot = fmaf(float(wb0[8 + 2 * i]), f.x, dot);
      dot = fmaf(float(wb0[8 + 2 * i + 1]), f.y, dot);
    }
#pragma unroll
    for (int i = 0; i < 4; i++) {
      float2 f = SYN_ACT2_TO_F2(xh2[i]);
      dot = fmaf(float(wb1[2 * i]), f.x, dot);
      dot = fmaf(float(wb1[2 * i + 1]), f.y, dot);
    }
#pragma unroll
    for (int i = 0; i < 4; i++) {
      float2 f = SYN_ACT2_TO_F2(xh3[i]);
      dot = fmaf(float(wb1[8 + 2 * i]), f.x, dot);
      dot = fmaf(float(wb1[8 + 2 * i + 1]), f.y, dot);
    }
    acc += sw_v * dot;
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    acc += __shfl_down_sync(0xffffffffu, acc, o);
  return acc;
}

template <int M>
__device__ __forceinline__ void gemv_mxfp8_a16_impl(const __nv_fp8_e4m3 *__restrict__ w,
                                                    const unsigned char *__restrict__ sw,
                                                    const syn_out_t *__restrict__ x,
                                                    syn_out_t *__restrict__ out, int N, int K) {
  const int warps = blockDim.x >> 5;
  const int row = blockIdx.x * warps + (threadIdx.x >> 5);
  if (row >= N)
    return;
  const int lane = threadIdx.x & 31;
  if (M == 1) {
    float a = gemv_mxfp8_a16_row(w, sw, x, row, K, lane);
    if (lane == 0)
      out[row] = SYN_TO_OUT(a);
    return;
  }
  const int kb = K / 32;
  float acc[M];
#pragma unroll
  for (int r = 0; r < M; r++)
    acc[r] = 0.f;
  for (int b = lane; b < kb; b += 32) {
    const float sw_v = __uint_as_float((unsigned)sw[(long)row * kb + b] << 23);
    const uint4 *wp = reinterpret_cast<const uint4 *>(w + (long)row * K + (long)b * 32);
    uint4 wv[2] = {wp[0], wp[1]};
    const __nv_fp8_e4m3 *wb = reinterpret_cast<const __nv_fp8_e4m3 *>(wv);
    float wf[32];
#pragma unroll
    for (int i = 0; i < 32; i++)
      wf[i] = float(wb[i]);
#pragma unroll
    for (int r = 0; r < M; r++) {
      const uint4 *xp = reinterpret_cast<const uint4 *>(x + (long)r * K + (long)b * 32);
      uint4 xv[4] = {xp[0], xp[1], xp[2], xp[3]};
      const syn_out2_t *xh = reinterpret_cast<const syn_out2_t *>(xv);
      float dot = 0.f;
#pragma unroll
      for (int i = 0; i < 16; i++) {
        float2 f = SYN_ACT2_TO_F2(xh[i]);
        dot = fmaf(wf[2 * i], f.x, dot);
        dot = fmaf(wf[2 * i + 1], f.y, dot);
      }
      acc[r] += sw_v * dot;
    }
  }
#pragma unroll
  for (int r = 0; r < M; r++) {
    float a = acc[r];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
      a += __shfl_down_sync(0xffffffffu, a, o);
    if (lane == 0)
      out[(long)r * N + row] = SYN_TO_OUT(a);
  }
}

#define GEMV_MXFP8_A16(NAME, M)                                                                 \
  extern "C" __global__ void NAME(const __nv_fp8_e4m3 *__restrict__ w,                          \
                                  const unsigned char *__restrict__ sw,                         \
                                  const syn_out_t *__restrict__ x, syn_out_t *__restrict__ out, \
                                  int N, int K) {                                               \
    gemv_mxfp8_a16_impl<M>(w, sw, x, out, N, K);                                                \
  }
GEMV_MXFP8_A16(gemv_mxfp8_a16_m1, 1)
GEMV_MXFP8_A16(gemv_mxfp8_a16_m2, 2)
GEMV_MXFP8_A16(gemv_mxfp8_a16_m3, 3)
GEMV_MXFP8_A16(gemv_mxfp8_a16_m4, 4)

extern "C" __global__ void gemv_mxfp8_a16_m1_f32out(const __nv_fp8_e4m3 *__restrict__ w,
                                                    const unsigned char *__restrict__ sw,
                                                    const syn_out_t *__restrict__ x,
                                                    float *__restrict__ out,
                                                    int N, int K) {
  const int warps = blockDim.x >> 5;
  const int row = blockIdx.x * warps + (threadIdx.x >> 5);
  if (row >= N)
    return;
  const int lane = threadIdx.x & 31;
  float a = gemv_mxfp8_a16_row(w, sw, x, row, K, lane);
  if (lane == 0)
    out[row] = a;
}

extern "C" __global__ void gemv_mxfp8_a16_grouped(
    unsigned long long w0, unsigned long long sw0, unsigned long long o0, int n0,
    unsigned long long w1, unsigned long long sw1, unsigned long long o1, int n1,
    unsigned long long w2, unsigned long long sw2, unsigned long long o2, int n2,
    const syn_out_t *__restrict__ x, int K) {
  const int warps = blockDim.x >> 5;
  int grow = blockIdx.x * warps + (threadIdx.x >> 5);
  unsigned long long wu, su, ou; int n;
  if (grow < n0) { wu = w0; su = sw0; ou = o0; n = n0; }
  else if (grow < n0 + n1) { grow -= n0; wu = w1; su = sw1; ou = o1; n = n1; }
  else { grow -= n0 + n1; wu = w2; su = sw2; ou = o2; n = n2; }
  if (grow >= n)
    return;
  const __nv_fp8_e4m3 *w = (const __nv_fp8_e4m3 *)(size_t)wu;
  const unsigned char *sw = (const unsigned char *)(size_t)su;
  syn_out_t *out = (syn_out_t *)(size_t)ou;
  const int lane = threadIdx.x & 31;
  float a = gemv_mxfp8_a16_row(w, sw, x, grow, K, lane);
  if (lane == 0)
    out[grow] = SYN_TO_OUT(a);
}
