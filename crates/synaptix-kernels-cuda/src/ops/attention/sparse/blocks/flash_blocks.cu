#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

#define FB_NEG_INF (__int_as_float(0xFF800000))
#define FB_MAX_REP 8
#define FB_MAX_VEC 8
#define FB_WARPS 4

__device__ __forceinline__ bool fb_is_finite(float x) {
  return (__float_as_int(x) & 0x7F800000) != 0x7F800000;
}

__device__ __forceinline__ float fb_ld(const float* p) { return *p; }
__device__ __forceinline__ float fb_ld(const __half* p) { return __half2float(*p); }
__device__ __forceinline__ float fb_ld(const __nv_bfloat16* p) { return __bfloat162float(*p); }

__device__ __forceinline__ void fb_st(float* p, float v) { *p = v; }
__device__ __forceinline__ void fb_st(__half* p, float v) { *p = __float2half(v); }
__device__ __forceinline__ void fb_st(__nv_bfloat16* p, float v) { *p = __float2bfloat16(v); }

__device__ __forceinline__ void fb_load_vec(float* dst, const __half* p, int vec) {
  if (vec == 8) {
    float4 raw = *reinterpret_cast<const float4*>(p);
    const __half2* h = reinterpret_cast<const __half2*>(&raw);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 f = __half22float2(h[i]);
      dst[2 * i] = f.x;
      dst[2 * i + 1] = f.y;
    }
    return;
  }
  if (vec == 4) {
    float2 raw = *reinterpret_cast<const float2*>(p);
    const __half2* h = reinterpret_cast<const __half2*>(&raw);
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
      float2 f = __half22float2(h[i]);
      dst[2 * i] = f.x;
      dst[2 * i + 1] = f.y;
    }
    return;
  }
  for (int i = 0; i < vec; ++i) dst[i] = __half2float(p[i]);
}

__device__ __forceinline__ void fb_load_vec(float* dst, const float* p, int vec) {
  if (vec == 8) {
    float4 a = *reinterpret_cast<const float4*>(p);
    float4 b = *reinterpret_cast<const float4*>(p + 4);
    dst[0] = a.x; dst[1] = a.y; dst[2] = a.z; dst[3] = a.w;
    dst[4] = b.x; dst[5] = b.y; dst[6] = b.z; dst[7] = b.w;
    return;
  }
  if (vec == 4) {
    float4 a = *reinterpret_cast<const float4*>(p);
    dst[0] = a.x; dst[1] = a.y; dst[2] = a.z; dst[3] = a.w;
    return;
  }
  for (int i = 0; i < vec; ++i) dst[i] = p[i];
}

__device__ __forceinline__ void fb_load_vec(float* dst, const __nv_bfloat16* p, int vec) {
  for (int i = 0; i < vec; ++i) dst[i] = __bfloat162float(p[i]);
}

__device__ __forceinline__ float fb_warp_sum(float v) {
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off, 32);
  return v;
}

__device__ __forceinline__ int fb_pos(
    const unsigned int* __restrict__ table, int nb, int ratio, int tail_from, int t) {
  int in_blocks = nb * ratio;
  if (t < in_blocks) {
    unsigned int b = table[t / ratio];
    if (b == 0xFFFFFFFFu) return -1;
    return (int)b * ratio + (t % ratio);
  }
  return tail_from + (t - in_blocks);
}

template <typename T, int VEC, int REP>
__device__ __forceinline__ void flash_blocks_impl(
    const T* __restrict__ q, const T* __restrict__ k, const T* __restrict__ v,
    const unsigned int* __restrict__ table,
    const unsigned int* __restrict__ tail_from, const unsigned int* __restrict__ tail_len,
    T* __restrict__ out,
    int B, int NH, int NKV, int CAP, int D, int NB, int ratio, float scale, int row_offset,
    int splits = 1, float* __restrict__ part_ml = nullptr, float* __restrict__ part_acc = nullptr) {
  int row = blockIdx.x;
  int bi = row / NKV;
  int h_kv = row % NKV;
  if (bi >= B) return;

  int rep_tile = (REP > 0) ? REP : 4;
  int group = blockIdx.y;
  int total_rep = NH / NKV;
  int r_base = group * rep_tile;
  if (r_base >= total_rep) return;
  int n_rep = total_rep - r_base;
  if (n_rep > rep_tile) n_rep = rep_tile;
  int vec = (VEC > 0) ? VEC : D / 32;
  int tid = threadIdx.x;
  int warp = tid >> 5, lane = tid & 31;

  int src_row = bi + row_offset;
  int from = (int)tail_from[src_row];
  int total = NB * ratio + (int)tail_len[src_row];

  const unsigned int* row_table = table + (long)src_row * NB;

  float q_reg[FB_MAX_REP][FB_MAX_VEC];
  float acc[FB_MAX_REP][FB_MAX_VEC];
  float run_m[FB_MAX_REP], run_l[FB_MAX_REP];
  #pragma unroll
  for (int r = 0; r < n_rep; r++) {
    int h = h_kv * total_rep + r_base + r;
    const T* q_row = q + ((long)bi * NH + h) * D;
    #pragma unroll
    for (int i = 0; i < vec; i++) {
      q_reg[r][i] = fb_ld(q_row + lane * vec + i) * scale;
      acc[r][i] = 0.0f;
    }
    run_m[r] = FB_NEG_INF;
    run_l[r] = 0.0f;
  }

  int t_begin = 0, t_end = total;
  if (splits > 1) {
    int per = (total + splits - 1) / splits;
    t_begin = blockIdx.z * per;
    t_end = min(total, t_begin + per);
  }
  int in_blocks = NB * ratio;
  bool r8 = (ratio == 8);
  for (int t = t_begin + warp; t < t_end; t += FB_WARPS) {
    int pos;
    if (t < in_blocks) {
      int blk = r8 ? (t >> 3) : (t / ratio);
      unsigned int b = row_table[blk];
      if (b == 0xFFFFFFFFu) continue;
      int rem = r8 ? (t & 7) : (t % ratio);
      pos = (int)b * ratio + rem;
    } else {
      pos = from + (t - in_blocks);
    }
    const T* k_row = k + ((long)h_kv * CAP + pos) * D;
    float kv_reg[FB_MAX_VEC];
    fb_load_vec(kv_reg, k_row + lane * vec, vec);

    const T* v_row = v + ((long)h_kv * CAP + pos) * D;
    float vv_reg[FB_MAX_VEC];
    fb_load_vec(vv_reg, v_row + lane * vec, vec);

    #pragma unroll
    for (int r = 0; r < n_rep; r++) {
      float part = 0.0f;
      #pragma unroll
      for (int i = 0; i < vec; i++) part += q_reg[r][i] * kv_reg[i];
      float s = fb_warp_sum(part);

      if (s > run_m[r]) {
        float alpha = fb_is_finite(run_m[r]) ? __expf(run_m[r] - s) : 0.0f;
        run_m[r] = s;
        run_l[r] = run_l[r] * alpha + 1.0f;
        #pragma unroll
        for (int i = 0; i < vec; i++) acc[r][i] = acc[r][i] * alpha + vv_reg[i];
      } else {
        float diff = s - run_m[r];
        if (diff > -20.0f) {
          float p = __expf(diff);
          run_l[r] += p;
          #pragma unroll
          for (int i = 0; i < vec; i++) acc[r][i] += p * vv_reg[i];
        }
      }
    }
  }

  extern __shared__ float smem[];
  float* sh_m = smem;
  float* sh_l = sh_m + FB_WARPS * n_rep;
  float* sh_acc = sh_l + FB_WARPS * n_rep;

  #pragma unroll
  for (int r = 0; r < n_rep; r++) {
    if (lane == 0) {
      sh_m[warp * n_rep + r] = run_m[r];
      sh_l[warp * n_rep + r] = run_l[r];
    }
    #pragma unroll
    for (int i = 0; i < vec; i++) {
      sh_acc[((long)warp * n_rep + r) * D + lane * vec + i] = acc[r][i];
    }
  }
  __syncthreads();

  for (int r = warp; r < n_rep; r += FB_WARPS) {
    float m = FB_NEG_INF;
    for (int w = 0; w < FB_WARPS; w++) m = fmaxf(m, sh_m[w * n_rep + r]);
    float l = 0.0f;
    float w_scale[FB_WARPS];
    for (int w = 0; w < FB_WARPS; w++) {
      float mw = sh_m[w * n_rep + r];
      float f = (fb_is_finite(mw) && fb_is_finite(m)) ? __expf(mw - m) : 0.0f;
      w_scale[w] = f;
      l += sh_l[w * n_rep + r] * f;
    }
    int h = h_kv * total_rep + r_base + r;
    if (splits > 1) {
      long pi = ((long)bi * NH + h) * splits + blockIdx.z;
      if (lane == 0) {
        part_ml[pi * 2] = m;
        part_ml[pi * 2 + 1] = l;
      }
      #pragma unroll
      for (int i = 0; i < vec; i++) {
        int d = lane * vec + i;
        float a = 0.0f;
        for (int w = 0; w < FB_WARPS; w++) a += sh_acc[((long)w * n_rep + r) * D + d] * w_scale[w];
        part_acc[pi * D + d] = a;
      }
      continue;
    }
    #pragma unroll
    for (int i = 0; i < vec; i++) {
      int d = lane * vec + i;
      float a = 0.0f;
      for (int w = 0; w < FB_WARPS; w++) {
        a += sh_acc[((long)w * n_rep + r) * D + d] * w_scale[w];
      }
      fb_st(out + ((long)bi * NH + h) * D + d, (l > 0.0f) ? a / l : 0.0f);
    }
  }
}

#define FB_ENTRY(name, T, VEC, REP)                                                        \
  extern "C" __global__ void name(                                                         \
      const T* q, const T* k, const T* v,                                                  \
      const unsigned int* table, const unsigned int* tail_from,                            \
      const unsigned int* tail_len, T* out,                                                \
      int B, int NH, int NKV, int CAP, int D, int NB, int ratio, float scale,               \
      int row_offset) {                                                                    \
    flash_blocks_impl<T, VEC, REP>(q, k, v, table, tail_from, tail_len, out,               \
                                   B, NH, NKV, CAP, D, NB, ratio, scale, row_offset);      \
  }

FB_ENTRY(flash_blocks_f32, float, 0, 0)
FB_ENTRY(flash_blocks_f16, __half, 0, 0)
FB_ENTRY(flash_blocks_bf16, __nv_bfloat16, 0, 0)
FB_ENTRY(flash_blocks_f32_h128_r8, float, 4, 8)
FB_ENTRY(flash_blocks_f16_h128_r8, __half, 4, 8)
FB_ENTRY(flash_blocks_bf16_h128_r8, __nv_bfloat16, 4, 8)
FB_ENTRY(flash_blocks_f32_h256_r6, float, 8, 6)
FB_ENTRY(flash_blocks_f16_h256_r6, __half, 8, 6)
FB_ENTRY(flash_blocks_bf16_h256_r6, __nv_bfloat16, 8, 6)

__device__ __forceinline__ float fb_e8m0(unsigned char b) {
  return fmaxf(__uint_as_float(((unsigned int)b) << 23), 1e-12f);
}

__device__ __forceinline__ void fb_load_fp8(float* dst, const unsigned char* p, int vec) {
  if (vec == 8) {
    uint2 raw = *reinterpret_cast<const uint2*>(p);
    const unsigned short* w = reinterpret_cast<const unsigned short*>(&raw);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 f = __half22float2(
          __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)w[i], __NV_E4M3)));
      dst[2 * i] = f.x;
      dst[2 * i + 1] = f.y;
    }
    return;
  }
  if (vec == 4) {
    unsigned int raw = *reinterpret_cast<const unsigned int*>(p);
    const unsigned short* w = reinterpret_cast<const unsigned short*>(&raw);
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
      float2 f = __half22float2(
          __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)w[i], __NV_E4M3)));
      dst[2 * i] = f.x;
      dst[2 * i + 1] = f.y;
    }
    return;
  }
  for (int i = 0; i < vec; ++i) {
    dst[i] = __half2float(__half(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)p[i], __NV_E4M3)));
  }
}

template <typename T, int VEC, int REP>
__device__ __forceinline__ void flash_blocks_mxfp8_impl(
    const T* __restrict__ q, const unsigned char* __restrict__ k,
    const unsigned char* __restrict__ v, const unsigned char* __restrict__ k_scale,
    const unsigned char* __restrict__ v_scale, const unsigned int* __restrict__ table,
    const unsigned int* __restrict__ tail_from, const unsigned int* __restrict__ tail_len,
    T* __restrict__ out,
    int B, int NH, int NKV, int CAP, int D, int NB, int ratio, float scale, int row_offset,
    int splits = 1, float* __restrict__ part_ml = nullptr, float* __restrict__ part_acc = nullptr) {
  int row = blockIdx.x;
  int bi = row / NKV;
  int h_kv = row % NKV;
  if (bi >= B) return;

  int rep_tile = (REP > 0) ? REP : 4;
  int group = blockIdx.y;
  int total_rep = NH / NKV;
  int r_base = group * rep_tile;
  if (r_base >= total_rep) return;
  int n_rep = total_rep - r_base;
  if (n_rep > rep_tile) n_rep = rep_tile;
  int vec = (VEC > 0) ? VEC : D / 32;
  int tid = threadIdx.x;
  int warp = tid >> 5, lane = tid & 31;
  int src_row = bi + row_offset;
  int from = (int)tail_from[src_row];
  int total = NB * ratio + (int)tail_len[src_row];

  const unsigned int* row_table = table + (long)src_row * NB;
  int nsc = D >> 5;
  int sblk = (lane * vec) >> 5;

  float q_reg[FB_MAX_REP][FB_MAX_VEC];
  float acc[FB_MAX_REP][FB_MAX_VEC];
  float run_m[FB_MAX_REP], run_l[FB_MAX_REP];
  #pragma unroll
  for (int r = 0; r < n_rep; r++) {
    int h = h_kv * total_rep + r_base + r;
    const T* q_row = q + ((long)bi * NH + h) * D;
    #pragma unroll
    for (int i = 0; i < vec; i++) {
      q_reg[r][i] = fb_ld(q_row + lane * vec + i) * scale;
      acc[r][i] = 0.0f;
    }
    run_m[r] = FB_NEG_INF;
    run_l[r] = 0.0f;
  }

  int t_begin = 0, t_end = total;
  if (splits > 1) {
    int per = (total + splits - 1) / splits;
    t_begin = blockIdx.z * per;
    t_end = min(total, t_begin + per);
  }
  int in_blocks = NB * ratio;
  bool r8 = (ratio == 8);
  for (int t = t_begin + warp; t < t_end; t += FB_WARPS) {
    int pos;
    if (t < in_blocks) {
      int blk = r8 ? (t >> 3) : (t / ratio);
      unsigned int b = row_table[blk];
      if (b == 0xFFFFFFFFu) continue;
      int rem = r8 ? (t & 7) : (t % ratio);
      pos = (int)b * ratio + rem;
    } else {
      pos = from + (t - in_blocks);
    }
    long slot = (long)h_kv * CAP + pos;

    float kv_reg[FB_MAX_VEC];
    fb_load_fp8(kv_reg, k + slot * D + lane * vec, vec);
    float ksc = fb_e8m0(k_scale[slot * nsc + sblk]);

    float vv_reg[FB_MAX_VEC];
    fb_load_fp8(vv_reg, v + slot * D + lane * vec, vec);
    float vsc = fb_e8m0(v_scale[slot * nsc + sblk]);

    #pragma unroll
    for (int r = 0; r < n_rep; r++) {
      float part = 0.0f;
      #pragma unroll
      for (int i = 0; i < vec; i++) part += q_reg[r][i] * kv_reg[i];
      float s = fb_warp_sum(part * ksc);

      if (s > run_m[r]) {
        float alpha = fb_is_finite(run_m[r]) ? __expf(run_m[r] - s) : 0.0f;
        run_m[r] = s;
        run_l[r] = run_l[r] * alpha + 1.0f;
        #pragma unroll
        for (int i = 0; i < vec; i++) acc[r][i] = acc[r][i] * alpha + vsc * vv_reg[i];
      } else {
        float diff = s - run_m[r];
        if (diff > -20.0f) {
          float p = __expf(diff);
          run_l[r] += p;
          float pv = p * vsc;
          #pragma unroll
          for (int i = 0; i < vec; i++) acc[r][i] += pv * vv_reg[i];
        }
      }
    }
  }

  extern __shared__ float smem[];
  float* sh_m = smem;
  float* sh_l = sh_m + FB_WARPS * n_rep;
  float* sh_acc = sh_l + FB_WARPS * n_rep;

  #pragma unroll
  for (int r = 0; r < n_rep; r++) {
    if (lane == 0) {
      sh_m[warp * n_rep + r] = run_m[r];
      sh_l[warp * n_rep + r] = run_l[r];
    }
    #pragma unroll
    for (int i = 0; i < vec; i++) {
      sh_acc[((long)warp * n_rep + r) * D + lane * vec + i] = acc[r][i];
    }
  }
  __syncthreads();

  for (int r = warp; r < n_rep; r += FB_WARPS) {
    float m = FB_NEG_INF;
    for (int w = 0; w < FB_WARPS; w++) m = fmaxf(m, sh_m[w * n_rep + r]);
    float l = 0.0f;
    float w_scale[FB_WARPS];
    for (int w = 0; w < FB_WARPS; w++) {
      float mw = sh_m[w * n_rep + r];
      float f = (fb_is_finite(mw) && fb_is_finite(m)) ? __expf(mw - m) : 0.0f;
      w_scale[w] = f;
      l += sh_l[w * n_rep + r] * f;
    }
    int h = h_kv * total_rep + r_base + r;
    if (splits > 1) {
      long pi = ((long)bi * NH + h) * splits + blockIdx.z;
      if (lane == 0) {
        part_ml[pi * 2] = m;
        part_ml[pi * 2 + 1] = l;
      }
      #pragma unroll
      for (int i = 0; i < vec; i++) {
        int d = lane * vec + i;
        float a = 0.0f;
        for (int w = 0; w < FB_WARPS; w++) a += sh_acc[((long)w * n_rep + r) * D + d] * w_scale[w];
        part_acc[pi * D + d] = a;
      }
      continue;
    }
    #pragma unroll
    for (int i = 0; i < vec; i++) {
      int d = lane * vec + i;
      float a = 0.0f;
      for (int w = 0; w < FB_WARPS; w++) {
        a += sh_acc[((long)w * n_rep + r) * D + d] * w_scale[w];
      }
      fb_st(out + ((long)bi * NH + h) * D + d, (l > 0.0f) ? a / l : 0.0f);
    }
  }
}

template <typename T>
__device__ __forceinline__ void fb_split_merge_impl(
    const float* __restrict__ part_ml, const float* __restrict__ part_acc, T* __restrict__ out,
    int rows, int D, int splits) {
  int rh = blockIdx.x;
  if (rh >= rows) return;
  const float* ml = part_ml + (long)rh * splits * 2;
  float m = FB_NEG_INF;
  for (int s = 0; s < splits; s++) m = fmaxf(m, ml[s * 2]);
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    float l = 0.0f, a = 0.0f;
    for (int s = 0; s < splits; s++) {
      float ms = ml[s * 2];
      float f = (fb_is_finite(ms) && fb_is_finite(m)) ? __expf(ms - m) : 0.0f;
      l += ml[s * 2 + 1] * f;
      a += part_acc[((long)rh * splits + s) * D + d] * f;
    }
    fb_st(out + (long)rh * D + d, (l > 0.0f) ? a / l : 0.0f);
  }
}

extern "C" __global__ void fb_split_merge_f32(const float* ml, const float* acc, float* out, int rows, int D, int splits) {
  fb_split_merge_impl<float>(ml, acc, out, rows, D, splits);
}
extern "C" __global__ void fb_split_merge_f16(const float* ml, const float* acc, __half* out, int rows, int D, int splits) {
  fb_split_merge_impl<__half>(ml, acc, out, rows, D, splits);
}
extern "C" __global__ void fb_split_merge_bf16(const float* ml, const float* acc, __nv_bfloat16* out, int rows, int D, int splits) {
  fb_split_merge_impl<__nv_bfloat16>(ml, acc, out, rows, D, splits);
}

#define FB_ENTRY_MXFP8_SPLIT(name, T, VEC, REP)                                            \
  extern "C" __global__ void name(                                                         \
      const T* q, const unsigned char* k, const unsigned char* v,                          \
      const unsigned char* k_scale, const unsigned char* v_scale,                          \
      const unsigned int* table, const unsigned int* tail_from,                            \
      const unsigned int* tail_len,                                                        \
      int B, int NH, int NKV, int CAP, int D, int NB, int ratio, float scale,              \
      int row_offset, int splits, float* part_ml, float* part_acc) {                       \
    flash_blocks_mxfp8_impl<T, VEC, REP>(q, k, v, k_scale, v_scale, table, tail_from,      \
                                         tail_len, nullptr, B, NH, NKV, CAP, D, NB, ratio, \
                                         scale, row_offset, splits, part_ml, part_acc);    \
  }

FB_ENTRY_MXFP8_SPLIT(flash_blocks_mxfp8_split_f32, float, 0, 0)
FB_ENTRY_MXFP8_SPLIT(flash_blocks_mxfp8_split_f16, __half, 0, 0)
FB_ENTRY_MXFP8_SPLIT(flash_blocks_mxfp8_split_bf16, __nv_bfloat16, 0, 0)
FB_ENTRY_MXFP8_SPLIT(flash_blocks_mxfp8_split_f32_h128_r8, float, 4, 8)
FB_ENTRY_MXFP8_SPLIT(flash_blocks_mxfp8_split_f16_h128_r8, __half, 4, 8)
FB_ENTRY_MXFP8_SPLIT(flash_blocks_mxfp8_split_bf16_h128_r8, __nv_bfloat16, 4, 8)
FB_ENTRY_MXFP8_SPLIT(flash_blocks_mxfp8_split_f32_h256_r6, float, 8, 6)
FB_ENTRY_MXFP8_SPLIT(flash_blocks_mxfp8_split_f16_h256_r6, __half, 8, 6)
FB_ENTRY_MXFP8_SPLIT(flash_blocks_mxfp8_split_bf16_h256_r6, __nv_bfloat16, 8, 6)

#define FB_ENTRY_MXFP8(name, T, VEC, REP)                                                  \
  extern "C" __global__ void name(                                                         \
      const T* q, const unsigned char* k, const unsigned char* v,                          \
      const unsigned char* k_scale, const unsigned char* v_scale,                          \
      const unsigned int* table, const unsigned int* tail_from,                            \
      const unsigned int* tail_len, T* out,                                                \
      int B, int NH, int NKV, int CAP, int D, int NB, int ratio, float scale,              \
      int row_offset) {                                                                    \
    flash_blocks_mxfp8_impl<T, VEC, REP>(q, k, v, k_scale, v_scale, table, tail_from,      \
                                         tail_len, out, B, NH, NKV, CAP, D, NB, ratio,     \
                                         scale, row_offset);                               \
  }

FB_ENTRY_MXFP8(flash_blocks_mxfp8_f32, float, 0, 0)
FB_ENTRY_MXFP8(flash_blocks_mxfp8_f16, __half, 0, 0)
FB_ENTRY_MXFP8(flash_blocks_mxfp8_bf16, __nv_bfloat16, 0, 0)
FB_ENTRY_MXFP8(flash_blocks_mxfp8_f32_h128_r8, float, 4, 8)
FB_ENTRY_MXFP8(flash_blocks_mxfp8_f16_h128_r8, __half, 4, 8)
FB_ENTRY_MXFP8(flash_blocks_mxfp8_bf16_h128_r8, __nv_bfloat16, 4, 8)
FB_ENTRY_MXFP8(flash_blocks_mxfp8_f32_h256_r6, float, 8, 6)
FB_ENTRY_MXFP8(flash_blocks_mxfp8_f16_h256_r6, __half, 8, 6)
FB_ENTRY_MXFP8(flash_blocks_mxfp8_bf16_h256_r6, __nv_bfloat16, 8, 6)

// Плотный KV, сплит по позициям: на декоде (горстка запросов) сетка
// `b · nkv · groups` карту не занимает — позиции делятся между блоками по оси z,
// части сливает `fb_split_merge_*`.
#define FB_ENTRY_SPLIT(name, T, VEC, REP)                                                  \
  extern "C" __global__ void name(                                                         \
      const T* q, const T* k, const T* v,                                                  \
      const unsigned int* table, const unsigned int* tail_from,                            \
      const unsigned int* tail_len,                                                        \
      int B, int NH, int NKV, int CAP, int D, int NB, int ratio, float scale,              \
      int row_offset, int splits, float* part_ml, float* part_acc) {                       \
    flash_blocks_impl<T, VEC, REP>(q, k, v, table, tail_from, tail_len, nullptr,           \
                                   B, NH, NKV, CAP, D, NB, ratio, scale, row_offset,       \
                                   splits, part_ml, part_acc);                             \
  }

FB_ENTRY_SPLIT(flash_blocks_split_f32, float, 0, 0)
FB_ENTRY_SPLIT(flash_blocks_split_f16, __half, 0, 0)
FB_ENTRY_SPLIT(flash_blocks_split_bf16, __nv_bfloat16, 0, 0)
FB_ENTRY_SPLIT(flash_blocks_split_f32_h128_r8, float, 4, 8)
FB_ENTRY_SPLIT(flash_blocks_split_f16_h128_r8, __half, 4, 8)
FB_ENTRY_SPLIT(flash_blocks_split_bf16_h128_r8, __nv_bfloat16, 4, 8)
FB_ENTRY_SPLIT(flash_blocks_split_f32_h256_r6, float, 8, 6)
FB_ENTRY_SPLIT(flash_blocks_split_f16_h256_r6, __half, 8, 6)
FB_ENTRY_SPLIT(flash_blocks_split_bf16_h256_r6, __nv_bfloat16, 8, 6)

// ---------------------------------------------------------------------------
// Префилл на тензорных ядрах. Блок сетки — запрос × kv-голова × пачка из 8
// q-голов. Позиции набора — строки (M=16) `mma m16n8k16`, головы — колонки
// (N=8): S^T = K·Q^T, затем O^T += V^T·P^T. Q — в регистрах на весь блок, K
// читается прямо в фрагменты, V раскладывается в общую память и берётся
// `ldmatrix.trans`. Онлайн-softmax по позициям; 4 варпа делят тайлы по 16
// позиций, в конце части сливаются.

#define FBM_WARPS 4
#define FBM_HEADS 8

__device__ __forceinline__ unsigned fbm_pack(float a, float b, __half) {
  __half2 h = __floats2half2_rn(a, b);
  return *reinterpret_cast<unsigned*>(&h);
}
__device__ __forceinline__ unsigned fbm_pack(float a, float b, __nv_bfloat16) {
  __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<unsigned*>(&h);
}

__device__ __forceinline__ void fbm_mma(float* c, const unsigned* a, unsigned b0, unsigned b1, __half) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void fbm_mma(float* c, const unsigned* a, unsigned b0, unsigned b1, __nv_bfloat16) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

template <typename T, int DT>
__device__ __forceinline__ void flash_blocks_mma_impl(
    const T* __restrict__ q, const T* __restrict__ k, const T* __restrict__ v,
    const unsigned int* __restrict__ table,
    const unsigned int* __restrict__ tail_from, const unsigned int* __restrict__ tail_len,
    T* __restrict__ out,
    int B, int NH, int NKV, int CAP, int NB, int ratio, float scale, int row_offset) {
  constexpr int D = DT * 16;
  constexpr int VS = D + 8;  // шаг строки V в общей памяти (сдвиг от конфликтов банков)
  int row = blockIdx.x;
  int bi = row / NKV;
  int h_kv = row % NKV;
  if (bi >= B) return;
  int total_rep = NH / NKV;
  int h_base = blockIdx.y * FBM_HEADS;
  int n_heads = min(FBM_HEADS, total_rep - h_base);
  if (n_heads <= 0) return;
  int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  int g = lane >> 2, t = lane & 3;

  extern __shared__ __align__(16) unsigned char fbm_smem[];
  T* v_sh = reinterpret_cast<T*>(fbm_smem) + warp * 16 * VS;
  T* p_sh = reinterpret_cast<T*>(fbm_smem) + FBM_WARPS * 16 * VS + warp * FBM_HEADS * 16;

  int src_row = bi + row_offset;
  int from = (int)tail_from[src_row];
  int total = NB * ratio + (int)tail_len[src_row];
  const unsigned int* row_table = table + (long)src_row * NB;
  int in_blocks = NB * ratio;

  // Q^T как B-операнд: b0b1 = Q[g][k0+2t..], b2b3 = Q[g][k0+8+2t..]; масштаб внутри.
  unsigned qf[DT][2];
  {
    int h = h_base + g;
    bool ok = g < n_heads;
    const T* q_row = q + ((long)bi * NH + h_kv * total_rep + h) * D;
    #pragma unroll
    for (int ks = 0; ks < DT; ks++) {
      int c0 = ks * 16 + 2 * t, c1 = c0 + 8;
      float x0 = ok ? fb_ld(q_row + c0) * scale : 0.f, x1 = ok ? fb_ld(q_row + c0 + 1) * scale : 0.f;
      float y0 = ok ? fb_ld(q_row + c1) * scale : 0.f, y1 = ok ? fb_ld(q_row + c1 + 1) * scale : 0.f;
      qf[ks][0] = fbm_pack(x0, x1, T());
      qf[ks][1] = fbm_pack(y0, y1, T());
    }
  }

  float o[DT][4];
  #pragma unroll
  for (int i = 0; i < DT; i++) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
  float m_run[2] = {FB_NEG_INF, FB_NEG_INF}, l_run[2] = {0.f, 0.f};

  const T* k_base = k + (long)h_kv * CAP * D;
  const T* v_base = v + (long)h_kv * CAP * D;

  for (int t0 = warp * 16; t0 < total; t0 += FBM_WARPS * 16) {
    // Позиции тайла: строка j → позиция в KV (−1 — пусто).
    int pos_g = -1, pos_g8 = -1;
    #pragma unroll
    for (int j = 0; j < 16; j++) {
      int tt = t0 + j, pos = -1;
      if (tt < total) {
        if (tt < in_blocks) {
          unsigned int b = row_table[tt / ratio];
          pos = (b == 0xFFFFFFFFu) ? -1 : (int)b * ratio + tt % ratio;
        } else {
          pos = from + (tt - in_blocks);
        }
      }
      if (j == g) pos_g = pos;
      if (j == g + 8) pos_g8 = pos;
      // V-строка j: лейн берёт свои 16 байт (8 элементов) на каждые 256 байт строки.
      #pragma unroll
      for (int c = lane * 8; c < D; c += 256) {
        uint4 val = make_uint4(0, 0, 0, 0);
        if (pos >= 0) val = *reinterpret_cast<const uint4*>(v_base + (long)pos * D + c);
        *reinterpret_cast<uint4*>(v_sh + j * VS + c) = val;
      }
    }

    // S^T[pos][head] = K[pos]·Q[head].
    float s[4] = {0.f, 0.f, 0.f, 0.f};
    const T* kr0 = k_base + (long)max(pos_g, 0) * D;
    const T* kr1 = k_base + (long)max(pos_g8, 0) * D;
    #pragma unroll
    for (int ks = 0; ks < DT; ks++) {
      int c0 = ks * 16 + 2 * t;
      unsigned a[4];
      a[0] = pos_g >= 0 ? __ldg(reinterpret_cast<const unsigned*>(kr0 + c0)) : 0u;
      a[1] = pos_g8 >= 0 ? __ldg(reinterpret_cast<const unsigned*>(kr1 + c0)) : 0u;
      a[2] = pos_g >= 0 ? __ldg(reinterpret_cast<const unsigned*>(kr0 + c0 + 8)) : 0u;
      a[3] = pos_g8 >= 0 ? __ldg(reinterpret_cast<const unsigned*>(kr1 + c0 + 8)) : 0u;
      fbm_mma(s, a, qf[ks][0], qf[ks][1], T());
    }
    if (pos_g < 0) { s[0] = FB_NEG_INF; s[1] = FB_NEG_INF; }
    if (pos_g8 < 0) { s[2] = FB_NEG_INF; s[3] = FB_NEG_INF; }

    // Онлайн-softmax по позициям для голов 2t и 2t+1 (лейны с тем же t).
    float alpha[2], p[4];
    #pragma unroll
    for (int hh = 0; hh < 2; hh++) {
      float mx = fmaxf(s[hh], s[hh + 2]);
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 16));
      float m_new = fmaxf(m_run[hh], mx);
      if (!fb_is_finite(m_new)) {
        alpha[hh] = 1.f;
        p[hh] = 0.f;
        p[hh + 2] = 0.f;
        continue;
      }
      alpha[hh] = fb_is_finite(m_run[hh]) ? __expf(m_run[hh] - m_new) : 0.f;
      p[hh] = fb_is_finite(s[hh]) ? __expf(s[hh] - m_new) : 0.f;
      p[hh + 2] = fb_is_finite(s[hh + 2]) ? __expf(s[hh + 2] - m_new) : 0.f;
      float sum = p[hh] + p[hh + 2];
      sum += __shfl_xor_sync(0xffffffffu, sum, 4);
      sum += __shfl_xor_sync(0xffffffffu, sum, 8);
      sum += __shfl_xor_sync(0xffffffffu, sum, 16);
      l_run[hh] = l_run[hh] * alpha[hh] + sum;
      m_run[hh] = m_new;
    }
    #pragma unroll
    for (int i = 0; i < DT; i++) {
      o[i][0] *= alpha[0]; o[i][1] *= alpha[1];
      o[i][2] *= alpha[0]; o[i][3] *= alpha[1];
    }

    // P^T в общую память раскладкой [head][pos].
    p_sh[(2 * t) * 16 + g] = T(p[0]);
    p_sh[(2 * t + 1) * 16 + g] = T(p[1]);
    p_sh[(2 * t) * 16 + g + 8] = T(p[2]);
    p_sh[(2 * t + 1) * 16 + g + 8] = T(p[3]);
    __syncwarp();

    unsigned pb0 = *reinterpret_cast<const unsigned*>(p_sh + g * 16 + 2 * t);
    unsigned pb1 = *reinterpret_cast<const unsigned*>(p_sh + g * 16 + 2 * t + 8);
    int mi = lane >> 3, r = lane & 7;
    int sr = (mi >= 2 ? 8 : 0) + r;          // строка V (позиция)
    int sc = (mi & 1) ? 8 : 0;               // сдвиг по d
    #pragma unroll
    for (int i = 0; i < DT; i++) {
      unsigned a[4];
      unsigned addr = (unsigned)__cvta_generic_to_shared(v_sh + sr * VS + i * 16 + sc);
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                   : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(addr));
      fbm_mma(o[i], a, pb0, pb1, T());
    }
    __syncwarp();
  }

  // Слияние варпов: m, l по головам и O^T частей.
  __syncthreads();
  float* sh_ml = reinterpret_cast<float*>(fbm_smem);
  float* sh_acc = sh_ml + FBM_WARPS * FBM_HEADS * 2;
  if (g == 0) {
    #pragma unroll
    for (int hh = 0; hh < 2; hh++) {
      sh_ml[(warp * FBM_HEADS + 2 * t + hh) * 2] = m_run[hh];
      sh_ml[(warp * FBM_HEADS + 2 * t + hh) * 2 + 1] = l_run[hh];
    }
  }
  #pragma unroll
  for (int i = 0; i < DT; i++) {
    int d0 = i * 16 + g;
    sh_acc[((long)warp * FBM_HEADS + 2 * t) * D + d0] = o[i][0];
    sh_acc[((long)warp * FBM_HEADS + 2 * t + 1) * D + d0] = o[i][1];
    sh_acc[((long)warp * FBM_HEADS + 2 * t) * D + d0 + 8] = o[i][2];
    sh_acc[((long)warp * FBM_HEADS + 2 * t + 1) * D + d0 + 8] = o[i][3];
  }
  __syncthreads();
  for (int idx = threadIdx.x; idx < n_heads * D; idx += blockDim.x) {
    int hh = idx / D, d = idx % D;
    float m = FB_NEG_INF;
    for (int w = 0; w < FBM_WARPS; w++) m = fmaxf(m, sh_ml[(w * FBM_HEADS + hh) * 2]);
    float l = 0.f, a = 0.f;
    for (int w = 0; w < FBM_WARPS; w++) {
      float mw = sh_ml[(w * FBM_HEADS + hh) * 2];
      float f = (fb_is_finite(mw) && fb_is_finite(m)) ? __expf(mw - m) : 0.f;
      l += sh_ml[(w * FBM_HEADS + hh) * 2 + 1] * f;
      a += sh_acc[((long)w * FBM_HEADS + hh) * D + d] * f;
    }
    int h = h_kv * total_rep + h_base + hh;
    fb_st(out + ((long)bi * NH + h) * D + d, (l > 0.f) ? a / l : 0.f);
  }
}

#define FB_ENTRY_MMA(name, T, DT)                                                          \
  extern "C" __global__ void __launch_bounds__(128) name(                                  \
      const T* q, const T* k, const T* v,                                                  \
      const unsigned int* table, const unsigned int* tail_from,                            \
      const unsigned int* tail_len, T* out,                                                \
      int B, int NH, int NKV, int CAP, int NB, int ratio, float scale, int row_offset) {   \
    flash_blocks_mma_impl<T, DT>(q, k, v, table, tail_from, tail_len, out,                 \
                                 B, NH, NKV, CAP, NB, ratio, scale, row_offset);           \
  }

FB_ENTRY_MMA(flash_blocks_mma_f16_h128, __half, 8)
FB_ENTRY_MMA(flash_blocks_mma_bf16_h128, __nv_bfloat16, 8)
FB_ENTRY_MMA(flash_blocks_mma_f16_h256, __half, 16)
FB_ENTRY_MMA(flash_blocks_mma_bf16_h256, __nv_bfloat16, 16)
