#include <cuda_fp16.h>
#include <cuda_bf16.h>

__device__ __forceinline__ unsigned long long sm64(unsigned long long x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

__device__ __forceinline__ void box_muller(unsigned long long seed, unsigned long long pair_idx, float& z0, float& z1) {
  unsigned long long h0 = sm64(seed + pair_idx * 0x9e3779b97f4a7c15ULL);
  unsigned long long h1 = sm64(h0 ^ 0xd1b54a32d192ed03ULL);
  float u1 = (float)((h0 >> 40) | 1ULL) * (1.0f / 16777216.0f);
  float u2 = (float)(h1 >> 40) * (1.0f / 16777216.0f);
  float r = sqrtf(-2.0f * logf(u1));
  float s, c;
  sincosf(6.2831853071795864769f * u2, &s, &c);
  z0 = r * c;
  z1 = r * s;
}

extern "C" {

__global__ void randn_normal_f32(float* __restrict__ out, unsigned long long n, unsigned long long seed) {
  unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
  unsigned long long pairs = (n + 1ULL) >> 1;
  for (unsigned long long p = tid; p < pairs; p += stride) {
    float z0, z1;
    box_muller(seed, p, z0, z1);
    unsigned long long i0 = p << 1;
    out[i0] = z0;
    if (i0 + 1ULL < n) out[i0 + 1ULL] = z1;
  }
}

__global__ void randn_normal_f16(__half* __restrict__ out, unsigned long long n, unsigned long long seed) {
  unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
  unsigned long long pairs = (n + 1ULL) >> 1;
  for (unsigned long long p = tid; p < pairs; p += stride) {
    float z0, z1;
    box_muller(seed, p, z0, z1);
    unsigned long long i0 = p << 1;
    out[i0] = __float2half(z0);
    if (i0 + 1ULL < n) out[i0 + 1ULL] = __float2half(z1);
  }
}

__global__ void randn_normal_bf16(__nv_bfloat16* __restrict__ out, unsigned long long n, unsigned long long seed) {
  unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
  unsigned long long pairs = (n + 1ULL) >> 1;
  for (unsigned long long p = tid; p < pairs; p += stride) {
    float z0, z1;
    box_muller(seed, p, z0, z1);
    unsigned long long i0 = p << 1;
    out[i0] = __float2bfloat16(z0);
    if (i0 + 1ULL < n) out[i0 + 1ULL] = __float2bfloat16(z1);
  }
}

}
