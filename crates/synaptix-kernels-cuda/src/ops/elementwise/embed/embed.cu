#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

__device__ __forceinline__ float ld(const float* p) { return *p; }
__device__ __forceinline__ float ld(const __half* p) { return __half2float(*p); }
__device__ __forceinline__ float ld(const __nv_bfloat16* p) { return __bfloat162float(*p); }

__device__ __forceinline__ void st(float* p, float v) { *p = v; }
__device__ __forceinline__ void st(__half* p, float v) { *p = __float2half(v); }
__device__ __forceinline__ void st(__nv_bfloat16* p, float v) { *p = __float2bfloat16(v); }

template <typename T>
__device__ __forceinline__ void embed_gather_impl(
    const T* __restrict__ table, const unsigned int* __restrict__ ids,
    T* __restrict__ out, int n_ids, int dim, int vocab) {
  long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
  long total = (long)n_ids * dim;
  if (idx >= total) return;
  int t = (int)(idx / dim);
  int d = (int)(idx % dim);
  unsigned int row = ids[t];
  if (row >= (unsigned int)vocab) {
    st(out + idx, 0.0f);
    return;
  }
  st(out + idx, ld(table + (long)row * dim + d));
}

extern "C" __global__ void embed_gather_f32(
    const float* table, const unsigned int* ids, float* out, int n_ids, int dim, int vocab) {
  embed_gather_impl<float>(table, ids, out, n_ids, dim, vocab);
}
extern "C" __global__ void embed_gather_f16(
    const __half* table, const unsigned int* ids, __half* out, int n_ids, int dim, int vocab) {
  embed_gather_impl<__half>(table, ids, out, n_ids, dim, vocab);
}
extern "C" __global__ void embed_gather_bf16(
    const __nv_bfloat16* table, const unsigned int* ids, __nv_bfloat16* out, int n_ids, int dim, int vocab) {
  embed_gather_impl<__nv_bfloat16>(table, ids, out, n_ids, dim, vocab);
}

extern "C" __global__ void embed_gather_mxfp8_f16(
    const __nv_fp8_e4m3* __restrict__ table, const unsigned char* __restrict__ scales,
    const unsigned int* __restrict__ ids, __half* __restrict__ out,
    int n_ids, int dim, int vocab) {
  long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
  long total = (long)n_ids * dim;
  if (idx >= total) return;
  int t = (int)(idx / dim);
  int d = (int)(idx % dim);
  unsigned int row = ids[t];
  if (row >= (unsigned int)vocab) {
    out[idx] = __float2half(0.0f);
    return;
  }
  float sv = __uint_as_float(((unsigned)scales[(long)row * (dim / 32) + (d / 32)]) << 23);
  out[idx] = __float2half(float(table[(long)row * dim + d]) * sv);
}

// NVFP4-таблица `[vocab, dim]`: коды e2m1 по два в байте (чётный столбец —
// младший полубайт), шкалы e4m3 на блок 16 в тайловой раскладке движка
// (тайлы 128 строк × 4 блока), `global` — общий множитель тензора.
__device__ __forceinline__ float nvfp4_e2m1(unsigned v) {
  const float t[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
  float m = t[v & 7];
  return (v & 8) ? -m : m;
}

extern "C" __global__ void embed_gather_nvfp4_f16(
    const unsigned char* __restrict__ table, const __nv_fp8_e4m3* __restrict__ scales,
    const unsigned int* __restrict__ ids, __half* __restrict__ out,
    int n_ids, int dim, int vocab, float global, int shuffled) {
  long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
  long total = (long)n_ids * dim;
  if (idx >= total) return;
  int t = (int)(idx / dim);
  int d = (int)(idx % dim);
  unsigned int row = ids[t];
  if (row >= (unsigned int)vocab) {
    out[idx] = __float2half(0.0f);
    return;
  }
  int sf_inner = ((dim + 63) / 64) * 4;
  int blk = d >> 4;
  long si = ((long)(blk >> 2) * 4 + (long)(row >> 7) * sf_inner) * 128 + (row & 31) * 16 + ((row & 127) >> 5) * 4 + (blk & 3);
  // Перемешанная раскладка GEMV: тайлы 16 строк × 64 значения (512 байт),
  // внутри тайла строки по 32 байта.
  long bi = shuffled
      ? ((long)(row >> 4) * (dim >> 6) + (d >> 6)) * 512 + (row & 15) * 32 + ((d & 63) >> 1)
      : (long)row * (dim / 2) + (d >> 1);
  unsigned char b = table[bi];
  unsigned code = (d & 1) ? (b >> 4) : (b & 15);
  out[idx] = __float2half(nvfp4_e2m1(code) * float(scales[si]) * global);
}
