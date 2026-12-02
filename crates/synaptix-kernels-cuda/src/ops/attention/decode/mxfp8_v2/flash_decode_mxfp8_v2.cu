#include <cuda_fp16.h>
#include <cuda_fp8.h>

#define FD2_NEG_INF (__int_as_float(0xFF800000))
#define FD2_TILE 128
#define FD2_BLOCK 128
#define FD2_SPLIT_K_MAX 128

__device__ __forceinline__ bool fd2_is_finite(float x) {
  return (__float_as_int(x) & 0x7F800000) != 0x7F800000;
}

__device__ __forceinline__ float fd2_ldq(const float* p) { return *p; }
__device__ __forceinline__ float fd2_ldq(const __half* p) { return __half2float(*p); }
__device__ __forceinline__ float fd2_ldq(const __nv_bfloat16* p) { return __bfloat162float(*p); }

__device__ __forceinline__ void fd2_st(float* p, float v) { *p = v; }
__device__ __forceinline__ void fd2_st(__half* p, float v) { *p = __float2half(v); }
__device__ __forceinline__ void fd2_st(__nv_bfloat16* p, float v) { *p = __float2bfloat16(v); }

__device__ __forceinline__ __half2 fd2_cvt2(unsigned short two) {
  return __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)two, __NV_E4M3));
}

__device__ __forceinline__ float fd2_e8m0(unsigned char b) {
  return fmaxf(__uint_as_float(((unsigned)b) << 23), 1e-12f);
}

template <typename T, int GROUP, int DHEAD>
__device__ __forceinline__ void fd2_split_impl(
    const T* __restrict__ q,
    const unsigned char* __restrict__ k, const unsigned char* __restrict__ v,
    const unsigned char* __restrict__ k_scale, const unsigned char* __restrict__ v_scale,
    float* __restrict__ partial_acc, float* __restrict__ partial_m, float* __restrict__ partial_l,
    int B, int NH, int NKV, int Tq, int Tkv,
    float scale, int causal, int split_k, int t_stride) {
  constexpr int NB = DHEAD / 32;
  constexpr int NOWN = DHEAD / FD2_BLOCK;
  int n_rep = NH / NKV;
  int nsub = n_rep / GROUP;

  long gx = blockIdx.x;
  int ti = (int)(gx % Tq);
  int sub = (int)((gx / Tq) % nsub);
  int h_kv = (int)((gx / ((long)Tq * nsub)) % NKV);
  int bi = (int)(gx / ((long)Tq * nsub * NKV));
  int split_id = (int)blockIdx.y;
  if (bi >= B || split_id >= split_k) return;
  int h0 = h_kv * n_rep + sub * GROUP;

  int tid = threadIdx.x;
  int q_pos = (Tkv >= Tq) ? (Tkv - Tq + ti) : ti;
  long kv_stride = (t_stride > 0) ? (long)t_stride : (long)Tkv;
  long kv_head_base = (long)(bi * NKV + h_kv) * kv_stride;

  int seg = (Tkv + split_k - 1) / split_k;
  int kv_start = split_id * seg;
  int kv_end_unb = kv_start + seg;
  int kv_end = (kv_end_unb < Tkv) ? kv_end_unb : Tkv;

  extern __shared__ unsigned char fd2_smem[];
  __half2* q_sh = reinterpret_cast<__half2*>(fd2_smem);
  float* p_sh = reinterpret_cast<float*>(q_sh + GROUP * (DHEAD / 2));
  float* ksc_sh = p_sh + GROUP * FD2_TILE;
  float* vsc_sh = ksc_sh + NB * FD2_TILE;
  __shared__ float warp_red[32];
  __shared__ float run_m[GROUP], run_l[GROUP], alpha_sh[GROUP], mnew_sh[GROUP];

  auto partial_idx = [&](int g) {
    return (((long)bi * NH + (h0 + g)) * Tq + ti) * (long)split_k + split_id;
  };

  if (kv_start >= kv_end) {
    #pragma unroll
    for (int g = 0; g < GROUP; g++) {
      long pi = partial_idx(g);
      if (tid == 0) { partial_m[pi] = FD2_NEG_INF; partial_l[pi] = 0.0f; }
      for (int d = tid; d < DHEAD; d += FD2_BLOCK) partial_acc[pi * DHEAD + d] = 0.0f;
    }
    return;
  }

  for (int i = tid; i < GROUP * DHEAD; i += FD2_BLOCK) {
    int g = i / DHEAD, d = i % DHEAD;
    const T* q_row = q + (((long)(bi * NH + h0 + g) * Tq + ti) * DHEAD);
    float qv = fd2_ldq(q_row + d) * scale;
    reinterpret_cast<__half*>(q_sh)[g * DHEAD + d] = __float2half(qv);
  }
  if (tid < GROUP) { run_m[tid] = FD2_NEG_INF; run_l[tid] = 0.0f; }

  float acc[GROUP][NOWN];
  #pragma unroll
  for (int g = 0; g < GROUP; g++)
    #pragma unroll
    for (int o = 0; o < NOWN; o++) acc[g][o] = 0.0f;
  __syncthreads();

  for (int tile_base = kv_start; tile_base < kv_end; tile_base += FD2_TILE) {
    int tile_count = kv_end - tile_base;
    if (tile_count > FD2_TILE) tile_count = FD2_TILE;

    for (int i = tid; i < tile_count * NB; i += FD2_BLOCK) {
      int t = i / NB, blk = i % NB;
      long srow = (kv_head_base + tile_base + t) * NB;
      ksc_sh[blk * FD2_TILE + t] = fd2_e8m0(k_scale[srow + blk]);
      vsc_sh[blk * FD2_TILE + t] = fd2_e8m0(v_scale[srow + blk]);
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    for (int j = warp; j < tile_count; j += 4) {
      int kv_t = tile_base + j;
      if (causal && kv_t > q_pos) {
        if (lane == 0) {
          #pragma unroll
          for (int g = 0; g < GROUP; g++) p_sh[g * FD2_TILE + j] = FD2_NEG_INF;
        }
        continue;
      }
      const unsigned char* k_row = k + (kv_head_base + kv_t) * DHEAD;
      if (DHEAD == 256) {
        uint2 kv = *reinterpret_cast<const uint2*>(k_row + lane * 8);
        __half2 kh0 = fd2_cvt2((unsigned short)(kv.x & 0xFFFFu));
        __half2 kh1 = fd2_cvt2((unsigned short)(kv.x >> 16));
        __half2 kh2 = fd2_cvt2((unsigned short)(kv.y & 0xFFFFu));
        __half2 kh3 = fd2_cvt2((unsigned short)(kv.y >> 16));
        float sv = ksc_sh[(lane >> 2) * FD2_TILE + j];
        #pragma unroll
        for (int g = 0; g < GROUP; g++) {
          const __half2* qg = q_sh + g * (DHEAD / 2) + lane * 4;
          __half2 a0 = __hmul2(kh0, qg[0]);
          __half2 a1 = __hmul2(kh1, qg[1]);
          a0 = __hfma2(kh2, qg[2], a0);
          a1 = __hfma2(kh3, qg[3], a1);
          float2 f0 = __half22float2(a0);
          float2 f1 = __half22float2(a1);
          float dp = ((f0.x + f0.y) + (f1.x + f1.y)) * sv;
          #pragma unroll
          for (int off = 16; off > 0; off >>= 1)
            dp += __shfl_down_sync(0xFFFFFFFFu, dp, off, 32);
          if (lane == 0) p_sh[g * FD2_TILE + j] = dp;
        }
      } else {
        unsigned int kv = *reinterpret_cast<const unsigned int*>(k_row + lane * 4);
        __half2 kh0 = fd2_cvt2((unsigned short)(kv & 0xFFFFu));
        __half2 kh1 = fd2_cvt2((unsigned short)(kv >> 16));
        float sv = ksc_sh[(lane >> 3) * FD2_TILE + j];
        #pragma unroll
        for (int g = 0; g < GROUP; g++) {
          const __half2* qg = q_sh + g * (DHEAD / 2) + lane * 2;
          __half2 a0 = __hmul2(kh0, qg[0]);
          a0 = __hfma2(kh1, qg[1], a0);
          float2 f0 = __half22float2(a0);
          float dp = (f0.x + f0.y) * sv;
          #pragma unroll
          for (int off = 16; off > 0; off >>= 1)
            dp += __shfl_down_sync(0xFFFFFFFFu, dp, off, 32);
          if (lane == 0) p_sh[g * FD2_TILE + j] = dp;
        }
      }
    }
    if (tid >= tile_count) {
      #pragma unroll
      for (int g = 0; g < GROUP; g++) p_sh[g * FD2_TILE + tid] = FD2_NEG_INF;
    }
    __syncthreads();

    #pragma unroll
    for (int g = 0; g < GROUP; g++) {
      float mv = p_sh[g * FD2_TILE + tid];
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) mv = fmaxf(mv, __shfl_down_sync(0xFFFFFFFFu, mv, off, 32));
      if (lane == 0) warp_red[g * 4 + warp] = mv;
    }
    __syncthreads();
    if (tid < GROUP) {
      float m_tile = fmaxf(fmaxf(warp_red[tid * 4 + 0], warp_red[tid * 4 + 1]),
                           fmaxf(warp_red[tid * 4 + 2], warp_red[tid * 4 + 3]));
      float m_curr = run_m[tid];
      float m_new = fmaxf(m_curr, m_tile);
      float a;
      if (!fd2_is_finite(m_curr)) a = 0.0f;
      else if (!fd2_is_finite(m_new)) a = 1.0f;
      else a = __expf(m_curr - m_new);
      mnew_sh[tid] = m_new;
      alpha_sh[tid] = a;
    }
    __syncthreads();
    #pragma unroll
    for (int g = 0; g < GROUP; g++) {
      float m_new = mnew_sh[g];
      float sj = p_sh[g * FD2_TILE + tid];
      float p = (!fd2_is_finite(m_new) || sj == FD2_NEG_INF) ? 0.0f : __expf(sj - m_new);
      p_sh[g * FD2_TILE + tid] = p;
      float ps = p;
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) ps += __shfl_down_sync(0xFFFFFFFFu, ps, off, 32);
      if (lane == 0) warp_red[g * 4 + warp] = ps;
    }
    __syncthreads();
    if (tid < GROUP) {
      float p_sum = (warp_red[tid * 4 + 0] + warp_red[tid * 4 + 1]) +
                    (warp_red[tid * 4 + 2] + warp_red[tid * 4 + 3]);
      run_l[tid] = run_l[tid] * alpha_sh[tid] + p_sum;
      run_m[tid] = mnew_sh[tid];
    }

    #pragma unroll
    for (int g = 0; g < GROUP; g++) {
      float a = alpha_sh[g];
      #pragma unroll
      for (int o = 0; o < NOWN; o++) acc[g][o] *= a;
    }
    for (int j = 0; j < tile_count; j++) {
      const unsigned char* v_row = v + (kv_head_base + tile_base + j) * DHEAD;
      float p[GROUP];
      #pragma unroll
      for (int g = 0; g < GROUP; g++) p[g] = p_sh[g * FD2_TILE + j];
      float vf[NOWN];
      if (NOWN == 2) {
        unsigned short two =
            (unsigned short)(v_row[tid] | ((unsigned short)v_row[tid + FD2_BLOCK] << 8));
        float2 f = __half22float2(fd2_cvt2(two));
        vf[0] = f.x * vsc_sh[(tid / 32) * FD2_TILE + j];
        vf[NOWN - 1] = f.y * vsc_sh[((tid + FD2_BLOCK) / 32) * FD2_TILE + j];
      } else {
        float f = __half2float(__low2half(fd2_cvt2((unsigned short)v_row[tid])));
        vf[0] = f * vsc_sh[(tid / 32) * FD2_TILE + j];
      }
      #pragma unroll
      for (int g = 0; g < GROUP; g++)
        #pragma unroll
        for (int o = 0; o < NOWN; o++) acc[g][o] = fmaf(p[g], vf[o], acc[g][o]);
    }
    __syncthreads();
  }

  #pragma unroll
  for (int g = 0; g < GROUP; g++) {
    long pi = partial_idx(g);
    if (tid == 0) { partial_m[pi] = run_m[g]; partial_l[pi] = run_l[g]; }
    #pragma unroll
    for (int o = 0; o < NOWN; o++)
      partial_acc[pi * DHEAD + tid + o * FD2_BLOCK] = acc[g][o];
  }
}

template <typename T>
__device__ __forceinline__ void fd2_merge_impl(
    const float* __restrict__ partial_acc,
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    T* __restrict__ out,
    int B, int NH, int Tq, int D, int split_k) {
  long row = blockIdx.x;
  int ti = (int)(row % Tq);
  int h = (int)((row / Tq) % NH);
  int bi = (int)(row / ((long)Tq * NH));
  if (bi >= B) return;

  int tid = threadIdx.x, bs = blockDim.x;
  long base_idx = (((long)bi * NH + h) * Tq + ti) * split_k;

  __shared__ float m_max_sh, l_global_sh, corr_sh[FD2_SPLIT_K_MAX];

  if (tid == 0) {
    float m_max = FD2_NEG_INF;
    for (int i = 0; i < split_k; i++) {
      float mi = partial_m[base_idx + i];
      if (mi > m_max) m_max = mi;
    }
    m_max_sh = m_max;
    float l_sum = 0.0f;
    bool m_finite = fd2_is_finite(m_max);
    for (int i = 0; i < split_k; i++) {
      float mi = partial_m[base_idx + i];
      float li = partial_l[base_idx + i];
      float c = (!m_finite || !fd2_is_finite(mi)) ? 0.0f : __expf(mi - m_max);
      corr_sh[i] = c;
      l_sum += li * c;
    }
    l_global_sh = l_sum;
  }
  __syncthreads();

  float inv = (l_global_sh > 0.0f) ? (1.0f / l_global_sh) : 0.0f;
  T* out_row = out + (((long)(bi * NH + h) * Tq + ti) * D);
  for (int d = tid; d < D; d += bs) {
    float acc = 0.0f;
    for (int i = 0; i < split_k; i++) {
      acc += partial_acc[(base_idx + i) * D + d] * corr_sh[i];
    }
    fd2_st(out_row + d, acc * inv);
  }
}

extern "C" {

#define FD2_SPLIT(NAME, T, GROUP, DHEAD)                                            \
  __global__ void NAME(                                                             \
      const T* q, const unsigned char* k, const unsigned char* v,                   \
      const unsigned char* k_scale, const unsigned char* v_scale,                   \
      float* partial_acc, float* partial_m, float* partial_l,                       \
      int B, int NH, int NKV, int Tq, int Tkv,                                      \
      float scale, int causal, int split_k, int t_stride) {                         \
    fd2_split_impl<T, GROUP, DHEAD>(q, k, v, k_scale, v_scale,                      \
        partial_acc, partial_m, partial_l,                                          \
        B, NH, NKV, Tq, Tkv, scale, causal, split_k, t_stride);                     \
  }                                                                                 \
  __global__ void NAME##_dev(                                                       \
      const T* q, const unsigned char* k, const unsigned char* v,                   \
      const unsigned char* k_scale, const unsigned char* v_scale,                   \
      float* partial_acc, float* partial_m, float* partial_l,                       \
      int B, int NH, int NKV, int Tq, const int* Tkv_ptr,                           \
      float scale, int causal, int split_k, int t_stride) {                         \
    fd2_split_impl<T, GROUP, DHEAD>(q, k, v, k_scale, v_scale,                      \
        partial_acc, partial_m, partial_l,                                          \
        B, NH, NKV, Tq, *Tkv_ptr, scale, causal, split_k, t_stride);                \
  }

FD2_SPLIT(fd2_f16_g1_d128, __half, 1, 128)
FD2_SPLIT(fd2_f16_g2_d128, __half, 2, 128)
FD2_SPLIT(fd2_f16_g4_d128, __half, 4, 128)
FD2_SPLIT(fd2_f16_g6_d128, __half, 6, 128)
FD2_SPLIT(fd2_f16_g1_d256, __half, 1, 256)
FD2_SPLIT(fd2_f16_g2_d256, __half, 2, 256)
FD2_SPLIT(fd2_f16_g4_d256, __half, 4, 256)
FD2_SPLIT(fd2_f16_g6_d256, __half, 6, 256)
FD2_SPLIT(fd2_bf16_g1_d128, __nv_bfloat16, 1, 128)
FD2_SPLIT(fd2_bf16_g2_d128, __nv_bfloat16, 2, 128)
FD2_SPLIT(fd2_bf16_g4_d128, __nv_bfloat16, 4, 128)
FD2_SPLIT(fd2_bf16_g6_d128, __nv_bfloat16, 6, 128)
FD2_SPLIT(fd2_bf16_g1_d256, __nv_bfloat16, 1, 256)
FD2_SPLIT(fd2_bf16_g2_d256, __nv_bfloat16, 2, 256)
FD2_SPLIT(fd2_bf16_g4_d256, __nv_bfloat16, 4, 256)
FD2_SPLIT(fd2_bf16_g6_d256, __nv_bfloat16, 6, 256)

__global__ void fd2_merge_f16(
    const float* partial_acc, const float* partial_m, const float* partial_l,
    __half* out, int B, int NH, int Tq, int D, int split_k) {
  fd2_merge_impl<__half>(partial_acc, partial_m, partial_l, out, B, NH, Tq, D, split_k);
}
__global__ void fd2_merge_bf16(
    const float* partial_acc, const float* partial_m, const float* partial_l,
    __nv_bfloat16* out, int B, int NH, int Tq, int D, int split_k) {
  fd2_merge_impl<__nv_bfloat16>(partial_acc, partial_m, partial_l, out, B, NH, Tq, D, split_k);
}

}
