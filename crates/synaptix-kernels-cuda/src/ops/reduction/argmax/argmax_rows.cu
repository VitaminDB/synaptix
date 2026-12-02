// argmax по строкам [rows, cols] → U32[rows] с правилом жадного сэмплера
// движка (`GreedySampler`): NaN не участвует, порядок — `f32::total_cmp`, при
// равных значениях побеждает БОЛЬШИЙ индекс (`Iterator::max_by` берёт
// последний максимум). Нет ни одного не-NaN — 0xFFFFFFFF.
#include <cuda_fp16.h>
#include <cuda_bf16.h>

__device__ __forceinline__ float am_f(float v) { return v; }
__device__ __forceinline__ float am_f(__half v) { return __half2float(v); }
__device__ __forceinline__ float am_f(__nv_bfloat16 v) { return __bfloat162float(v); }

// Ключ полного порядка total_cmp: монотонное отображение битов f32 в u32.
__device__ __forceinline__ unsigned am_key(float v) {
  unsigned b = __float_as_uint(v);
  return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

__device__ __forceinline__ bool am_better(unsigned k, unsigned i, unsigned bk, unsigned bi) {
  return bi == 0xFFFFFFFFu || k > bk || (k == bk && i > bi);
}

template <typename T>
__device__ __forceinline__ void argmax_rows_impl(const T* __restrict__ x, unsigned* __restrict__ out, unsigned cols) {
  const unsigned row = blockIdx.x;
  const T* r = x + (size_t)row * cols;
  unsigned bk = 0, bi = 0xFFFFFFFFu;
  for (unsigned c = threadIdx.x; c < cols; c += blockDim.x) {
    const float v = am_f(r[c]);
    if (v != v) continue;
    const unsigned k = am_key(v);
    if (am_better(k, c, bk, bi)) { bk = k; bi = c; }
  }
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const unsigned ok = __shfl_xor_sync(0xffffffffu, bk, o);
    const unsigned oi = __shfl_xor_sync(0xffffffffu, bi, o);
    if (oi != 0xFFFFFFFFu && am_better(ok, oi, bk, bi)) { bk = ok; bi = oi; }
  }
  __shared__ unsigned sk[32], si[32];
  const unsigned lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  if (lane == 0) { sk[warp] = bk; si[warp] = bi; }
  __syncthreads();
  if (warp == 0) {
    const unsigned nw = (blockDim.x + 31) >> 5;
    bk = lane < nw ? sk[lane] : 0;
    bi = lane < nw ? si[lane] : 0xFFFFFFFFu;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const unsigned ok = __shfl_xor_sync(0xffffffffu, bk, o);
      const unsigned oi = __shfl_xor_sync(0xffffffffu, bi, o);
      if (oi != 0xFFFFFFFFu && am_better(ok, oi, bk, bi)) { bk = ok; bi = oi; }
    }
    if (lane == 0) out[row] = bi;
  }
}

extern "C" {
__global__ void argmax_rows_f32(const float* x, unsigned* out, unsigned cols) { argmax_rows_impl<float>(x, out, cols); }
__global__ void argmax_rows_f16(const __half* x, unsigned* out, unsigned cols) { argmax_rows_impl<__half>(x, out, cols); }
__global__ void argmax_rows_bf16(const __nv_bfloat16* x, unsigned* out, unsigned cols) { argmax_rows_impl<__nv_bfloat16>(x, out, cols); }
}
