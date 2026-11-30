#include <cuda_fp16.h>
#include <cuda_bf16.h>

extern "C" {

__global__ void compute_chunk_attn_f32(
    const float* __restrict__ k_beta,
    const float* __restrict__ key,
    const float* __restrict__ g_cumsum,
    float* __restrict__ attn_out,
    float* __restrict__ decay_mask_out,
    unsigned int bh,
    unsigned int nc,
    unsigned int cs,
    unsigned int hk
) {
    unsigned int b = blockIdx.x;
    unsigned int c = blockIdx.y;
    unsigned int tid = threadIdx.x;
    if (b >= bh || c >= nc) return;

    extern __shared__ float shm[];
    float* g_sm = shm;
    float* attn_sm = shm + cs;

    unsigned long long base_kv = (unsigned long long)b * nc * cs * hk + (unsigned long long)c * cs * hk;
    unsigned long long base_g  = (unsigned long long)b * nc * cs + (unsigned long long)c * cs;
    unsigned long long base_attn = (unsigned long long)b * nc * cs * cs + (unsigned long long)c * cs * cs;

    if (tid < cs) {
        g_sm[tid] = g_cumsum[base_g + tid];
    }
    __syncthreads();

    unsigned int i = tid;
    float g_i = g_sm[i];
    for (unsigned int j = 0; j < cs; ++j) {
        float dm = (j <= i) ? __expf(g_i - g_sm[j]) : 0.0f;
        decay_mask_out[base_attn + i * cs + j] = dm;

        float a;
        if (j < i) {
            float acc = 0.0f;
            for (unsigned int d = 0; d < hk; ++d) {
                acc += k_beta[base_kv + i * hk + d] * key[base_kv + j * hk + d];
            }
            a = -acc * dm;
        } else {
            a = 0.0f;
        }
        attn_sm[i * cs + j] = a;
    }
    __syncthreads();

    for (unsigned int row = 1; row < cs; ++row) {
        float new_val = 0.0f;
        bool active = (tid < row);
        if (active) {
            unsigned int j = tid;
            float acc = 0.0f;
            for (unsigned int l = 0; l < row; ++l) {
                acc += attn_sm[row * cs + l] * attn_sm[l * cs + j];
            }
            new_val = attn_sm[row * cs + j] + acc;
        }
        __syncthreads();
        if (active) {
            attn_sm[row * cs + tid] = new_val;
        }
        __syncthreads();
    }

    if (tid < cs) {
        attn_sm[tid * cs + tid] += 1.0f;
    }
    __syncthreads();

    for (unsigned int j = 0; j < cs; ++j) {
        attn_out[base_attn + tid * cs + j] = attn_sm[tid * cs + j];
    }
}

__global__ void __launch_bounds__(256) compute_chunk_attn_t64_f32(
    const float* __restrict__ k_beta,
    const float* __restrict__ key,
    const float* __restrict__ g_cumsum,
    float* __restrict__ attn_out,
    float* __restrict__ decay_mask_out,
    unsigned int bh,
    unsigned int nc,
    unsigned int hk
) {
    const unsigned int CS = 64, TK = 32, LD = 33, ALD = 65;
    unsigned int b = blockIdx.x;
    unsigned int c = blockIdx.y;
    unsigned int tid = threadIdx.x;
    if (b >= bh || c >= nc) return;

    __shared__ float g_sm[64];
    __shared__ float kb_s[64 * 33];
    __shared__ float key_s[64 * 33];
    __shared__ float attn_sm[64 * 65];

    unsigned long long base_kv = ((unsigned long long)b * nc + c) * CS * hk;
    unsigned long long base_g  = ((unsigned long long)b * nc + c) * CS;
    unsigned long long base_attn = ((unsigned long long)b * nc + c) * CS * CS;

    if (tid < CS) g_sm[tid] = g_cumsum[base_g + tid];

    unsigned int ty = tid >> 4, tx = tid & 15;
    float acc[4][4];
    #pragma unroll
    for (int r = 0; r < 4; ++r)
        #pragma unroll
        for (int q = 0; q < 4; ++q) acc[r][q] = 0.0f;

    for (unsigned int k0 = 0; k0 < hk; k0 += TK) {
        __syncthreads();

        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            unsigned int e = p * 256 + tid;
            unsigned int row = e >> 5, col = e & 31;
            kb_s[row * LD + col]  = k_beta[base_kv + (unsigned long long)row * hk + k0 + col];
            key_s[row * LD + col] = key[base_kv + (unsigned long long)row * hk + k0 + col];
        }
        __syncthreads();
        #pragma unroll 8
        for (unsigned int d = 0; d < TK; ++d) {
            float a[4], bb[4];
            #pragma unroll
            for (int r = 0; r < 4; ++r) a[r] = kb_s[(ty + 16 * r) * LD + d];
            #pragma unroll
            for (int q = 0; q < 4; ++q) bb[q] = key_s[(tx + 16 * q) * LD + d];
            #pragma unroll
            for (int r = 0; r < 4; ++r)
                #pragma unroll
                for (int q = 0; q < 4; ++q) acc[r][q] += a[r] * bb[q];
        }
    }

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        unsigned int i = ty + 16 * r;
        float g_i = g_sm[i];
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            unsigned int j = tx + 16 * q;
            float dm = (j <= i) ? __expf(g_i - g_sm[j]) : 0.0f;
            decay_mask_out[base_attn + i * CS + j] = dm;
            attn_sm[i * ALD + j] = (j < i) ? -acc[r][q] * dm : 0.0f;
        }
    }
    __syncthreads();

    for (unsigned int row = 1; row < CS; ++row) {
        float new_val = 0.0f;
        bool active = (tid < row);
        if (active) {
            unsigned int j = tid;
            float s = 0.0f;
            for (unsigned int l = 0; l < row; ++l) {
                s += attn_sm[row * ALD + l] * attn_sm[l * ALD + j];
            }
            new_val = attn_sm[row * ALD + j] + s;
        }
        __syncthreads();
        if (active) attn_sm[row * ALD + tid] = new_val;
        __syncthreads();
    }
    if (tid < CS) attn_sm[tid * ALD + tid] += 1.0f;
    __syncthreads();

    #pragma unroll
    for (int p = 0; p < 16; ++p) {
        unsigned int e = p * 256 + tid;
        unsigned int i = e >> 6, j = e & 63;
        attn_out[base_attn + e] = attn_sm[i * ALD + j];
    }
}

__global__ void state_update_decay_f32(
    float* __restrict__ state,
    const float* __restrict__ g_last,
    unsigned int bh,
    unsigned int hk,
    unsigned int hv
) {
    unsigned int b = blockIdx.x;
    unsigned int k = blockIdx.y;
    unsigned int v = blockIdx.z * blockDim.x + threadIdx.x;
    if (b >= bh || k >= hk || v >= hv) return;
    float decay = __expf(g_last[b]);
    unsigned long long idx = (unsigned long long)b * hk * hv + (unsigned long long)k * hv + v;
    state[idx] = state[idx] * decay;
}

__global__ void mul_decay_mask_f32(
    float* __restrict__ attn_intra,
    const float* __restrict__ decay_mask_i,
    unsigned int bh,
    unsigned int cs
) {
    unsigned int b = blockIdx.x;
    unsigned int i = blockIdx.y;
    unsigned int j = blockIdx.z * blockDim.x + threadIdx.x;
    if (b >= bh || i >= cs || j >= cs) return;
    unsigned long long idx = (unsigned long long)b * cs * cs + (unsigned long long)i * cs + j;
    attn_intra[idx] = attn_intra[idx] * decay_mask_i[idx];
}

__global__ void sub_inplace_f32(float* __restrict__ a, const float* __restrict__ b, unsigned int n) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    a[idx] = a[idx] - b[idx];
}

__global__ void add_inplace_f32(float* __restrict__ a, const float* __restrict__ b, unsigned int n) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    a[idx] = a[idx] + b[idx];
}

__global__ void scale_by_exp_diff_f32(
    float* __restrict__ out,
    const float* __restrict__ in,
    const float* __restrict__ scalar_g,
    const float* __restrict__ vec_g,
    unsigned int total_rows,
    unsigned int d,
    unsigned int cs_in,
    unsigned int mode
) {
    unsigned int row = blockIdx.x;
    unsigned int col = blockIdx.y * blockDim.x + threadIdx.x;
    if (row >= total_rows || col >= d) return;
    float gr = vec_g[row];
    float factor;
    if (mode == 0) {
        factor = __expf(gr);
    } else {
        float gl = scalar_g[row / cs_in];
        factor = __expf(gl - gr);
    }
    unsigned long long idx = (unsigned long long)row * d + col;
    out[idx] = in[idx] * factor;
}

__global__ void sub_chunk_f32(
    float* __restrict__ value_proc,
    const float* __restrict__ v_prime,
    unsigned int bh,
    unsigned int nc,
    unsigned int cs,
    unsigned int hv,
    unsigned int chunk_idx
) {
    unsigned int b = blockIdx.x;
    unsigned int t = blockIdx.y;
    unsigned int d = blockIdx.z * blockDim.x + threadIdx.x;
    if (b >= bh || t >= cs || d >= hv) return;
    unsigned long long off_vp = (unsigned long long)b * nc * cs * hv
                              + (unsigned long long)chunk_idx * cs * hv
                              + (unsigned long long)t * hv + d;
    unsigned long long off_vpt = (unsigned long long)b * cs * hv
                               + (unsigned long long)t * hv + d;
    value_proc[off_vp] = value_proc[off_vp] - v_prime[off_vpt];
}

__global__ void mul_decay_mask_chunk_f32(
    float* __restrict__ attn_intra,
    const float* __restrict__ decay_mask,
    unsigned int bh,
    unsigned int nc,
    unsigned int cs,
    unsigned int chunk_idx
) {
    unsigned int b = blockIdx.x;
    unsigned int i = blockIdx.y;
    unsigned int j = blockIdx.z * blockDim.x + threadIdx.x;
    if (b >= bh || i >= cs || j >= cs) return;
    unsigned long long off_a = (unsigned long long)b * cs * cs
                             + (unsigned long long)i * cs + j;
    unsigned long long off_d = (unsigned long long)b * nc * cs * cs
                             + (unsigned long long)chunk_idx * cs * cs
                             + (unsigned long long)i * cs + j;
    attn_intra[off_a] = attn_intra[off_a] * decay_mask[off_d];
}

__global__ void scale_k_decayed_all_f32(
    float* __restrict__ k_decayed_out,
    const float* __restrict__ k,
    const float* __restrict__ g_cumsum,
    unsigned int bh,
    unsigned int nc,
    unsigned int cs,
    unsigned int hk
) {
    unsigned int row = blockIdx.x;
    unsigned int d = blockIdx.y * blockDim.x + threadIdx.x;
    if (row >= bh * nc * cs || d >= hk) return;
    unsigned int t = row % cs;
    unsigned int rest = row / cs;
    unsigned long long off_g = (unsigned long long)rest * cs;
    float factor = __expf(g_cumsum[off_g + cs - 1] - g_cumsum[off_g + t]);
    unsigned long long off = (unsigned long long)row * hk + d;
    k_decayed_out[off] = k[off] * factor;
}

__global__ void mul_inplace_f32(
    float* __restrict__ a,
    const float* __restrict__ b,
    unsigned long long n
) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    a[i] = a[i] * b[i];
}

__global__ void scale_k_decayed_chunk_f32(
    float* __restrict__ k_decayed_out,
    const float* __restrict__ k,
    const float* __restrict__ g_cumsum,
    unsigned int bh,
    unsigned int nc,
    unsigned int cs,
    unsigned int hk,
    unsigned int chunk_idx
) {
    unsigned int b = blockIdx.x;
    unsigned int t = blockIdx.y;
    unsigned int d = blockIdx.z * blockDim.x + threadIdx.x;
    if (b >= bh || t >= cs || d >= hk) return;
    unsigned long long off_g = (unsigned long long)b * nc * cs
                             + (unsigned long long)chunk_idx * cs;
    float g_last = g_cumsum[off_g + cs - 1];
    float g_t = g_cumsum[off_g + t];
    float factor = __expf(g_last - g_t);
    unsigned long long off_k = (unsigned long long)b * nc * cs * hk
                             + (unsigned long long)chunk_idx * cs * hk
                             + (unsigned long long)t * hk + d;
    unsigned long long off_kd = (unsigned long long)b * cs * hk
                              + (unsigned long long)t * hk + d;
    k_decayed_out[off_kd] = k[off_k] * factor;
}

__global__ void state_decay_from_gcumsum_chunk_f32(
    float* __restrict__ state,
    const float* __restrict__ g_cumsum,
    unsigned int bh,
    unsigned int nc,
    unsigned int cs,
    unsigned int hk,
    unsigned int hv,
    unsigned int chunk_idx
) {
    unsigned int b = blockIdx.x;
    unsigned int k = blockIdx.y;
    unsigned int v = blockIdx.z * blockDim.x + threadIdx.x;
    if (b >= bh || k >= hk || v >= hv) return;
    unsigned long long off_g = (unsigned long long)b * nc * cs
                             + (unsigned long long)chunk_idx * cs + cs - 1;
    float decay = __expf(g_cumsum[off_g]);
    unsigned long long idx = (unsigned long long)b * hk * hv
                           + (unsigned long long)k * hv + v;
    state[idx] = state[idx] * decay;
}

}

#define GCS_CS 64
#define GCS_HK 128

#ifndef GCS_TILE
#define GCS_TILE 32
#endif
#define GCS_BLOCK (GCS_TILE * 4)
#define GCS_TC (GCS_TILE / 4)

extern "C" __global__ __launch_bounds__(GCS_BLOCK) void gdn_chunk_scan_f32(
    const float* __restrict__ q_scaled,
    const float* __restrict__ k_cumdecay,
    const float* __restrict__ k_decayed,
    const float* __restrict__ value_proc,
    const float* __restrict__ attn,
    const float* __restrict__ g_cumsum,
    float* __restrict__ state,
    float* __restrict__ out,
    unsigned int nc,
    unsigned int hv
) {
    __shared__ float st[GCS_HK][GCS_TILE];
    __shared__ float vp[GCS_CS][GCS_TILE];

    const unsigned int b = blockIdx.x;
    const unsigned int j0 = blockIdx.y * GCS_TILE;

    const unsigned int rj = (threadIdx.x % GCS_TC) * 4u;
    const unsigned int ri = (threadIdx.x / GCS_TC) * 4u;

    const unsigned int lx = threadIdx.x & (GCS_TILE - 1);
    const unsigned int ly = threadIdx.x / GCS_TILE;

    const unsigned long long st_base = (unsigned long long)b * GCS_HK * hv + j0 + lx;
    for (unsigned int d = ly; d < GCS_HK; d += GCS_BLOCK / GCS_TILE) {
        st[d][lx] = state[st_base + (unsigned long long)d * hv];
    }
    __syncthreads();

    const unsigned long long qk_head = (unsigned long long)b * nc * GCS_CS * GCS_HK;
    const unsigned long long v_head = (unsigned long long)b * nc * GCS_CS * hv;
    const unsigned long long a_head = (unsigned long long)b * nc * GCS_CS * GCS_CS;
    const unsigned long long g_head = (unsigned long long)b * nc * GCS_CS;

    for (unsigned int ci = 0; ci < nc; ++ci) {
        const float* kcd = k_cumdecay + qk_head + (unsigned long long)ci * GCS_CS * GCS_HK;
        const float* qsc = q_scaled + qk_head + (unsigned long long)ci * GCS_CS * GCS_HK;
        const float* kdec = k_decayed + qk_head + (unsigned long long)ci * GCS_CS * GCS_HK;
        const float* vsrc = value_proc + v_head + (unsigned long long)ci * GCS_CS * hv;
        const float* am = attn + a_head + (unsigned long long)ci * GCS_CS * GCS_CS;
        const float* gc = g_cumsum + g_head + (unsigned long long)ci * GCS_CS;

        {
            float acc[4][4];
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;
            for (int d = 0; d < GCS_HK; ++d) {
                float kv[4], sv[4];
                #pragma unroll
                for (int i = 0; i < 4; ++i) kv[i] = kcd[(unsigned long long)(ri + i) * GCS_HK + d];
                #pragma unroll
                for (int j = 0; j < 4; ++j) sv[j] = st[d][rj + j];
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) acc[i][j] += kv[i] * sv[j];
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    vp[ri + i][rj + j] =
                        vsrc[(unsigned long long)(ri + i) * hv + j0 + rj + j] - acc[i][j];
                }
        }
        __syncthreads();

        {
            float acc[4][4];
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;
            for (int d = 0; d < GCS_HK; ++d) {
                float qv[4], sv[4];
                #pragma unroll
                for (int i = 0; i < 4; ++i) qv[i] = qsc[(unsigned long long)(ri + i) * GCS_HK + d];
                #pragma unroll
                for (int j = 0; j < 4; ++j) sv[j] = st[d][rj + j];
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) acc[i][j] += qv[i] * sv[j];
            }
            for (int u = 0; u < GCS_CS; ++u) {
                float av[4], vv[4];
                #pragma unroll
                for (int i = 0; i < 4; ++i) av[i] = am[(unsigned long long)(ri + i) * GCS_CS + u];
                #pragma unroll
                for (int j = 0; j < 4; ++j) vv[j] = vp[u][rj + j];
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) acc[i][j] += av[i] * vv[j];
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    out[v_head + (unsigned long long)(ci * GCS_CS + ri + i) * hv + j0 + rj + j] =
                        acc[i][j];
                }
        }
        __syncthreads();

        {
            const float decay = __expf(gc[GCS_CS - 1]);
            const unsigned int d0 = (threadIdx.x / GCS_TC) * 8u;
            float acc[8][4];
            #pragma unroll
            for (int i = 0; i < 8; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = st[d0 + i][rj + j] * decay;
            for (int t = 0; t < GCS_CS; ++t) {
                float kv[8], vv[4];
                #pragma unroll
                for (int i = 0; i < 8; ++i) kv[i] = kdec[(unsigned long long)t * GCS_HK + d0 + i];
                #pragma unroll
                for (int j = 0; j < 4; ++j) vv[j] = vp[t][rj + j];
                #pragma unroll
                for (int i = 0; i < 8; ++i)
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) acc[i][j] += kv[i] * vv[j];
            }
            __syncthreads();
            #pragma unroll
            for (int i = 0; i < 8; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j) st[d0 + i][rj + j] = acc[i][j];
        }
        __syncthreads();
    }

    for (unsigned int d = ly; d < GCS_HK; d += GCS_BLOCK / GCS_TILE) {
        state[st_base + (unsigned long long)d * hv] = st[d][lx];
    }
}

__device__ __forceinline__ float gp_ld(const float* p) { return *p; }
__device__ __forceinline__ float gp_ld(const __half* p) { return __half2float(*p); }
__device__ __forceinline__ float gp_ld(const __nv_bfloat16* p) { return __bfloat162float(*p); }

template <typename T>
__device__ __forceinline__ void gdn_prep_fused_impl(
    const T* __restrict__ post_conv,
    const __half* __restrict__ b_f16, const __half* __restrict__ a_f16,
    const float* __restrict__ dt_bias, const float* __restrict__ a_log,
    float* __restrict__ q_n, float* __restrict__ q_sc,
    float* __restrict__ k_n, float* __restrict__ k_beta,
    float* __restrict__ kcdi, float* __restrict__ k_dec,
    float* __restrict__ v_beta, float* __restrict__ g_cum,
    unsigned int T_in, unsigned int T_pad, unsigned int num_v, unsigned int n_rep,
    unsigned int key_dim, float q_scale, float eps) {
  const unsigned int CS = 64, HD = 128, LD = 129;
  __shared__ float rows[64 * 129];
  __shared__ float g_sm[64], gc_sm[64], beta_sm[64], inv_sm[64];

  const unsigned int hi = blockIdx.x;
  const unsigned int c = blockIdx.y;
  const unsigned int tid = threadIdx.x;
  const unsigned int h_in = hi / n_rep;
  const unsigned int conv_dim = 2u * key_dim + num_v * HD;
  const unsigned int t0 = c * CS;

  if (tid < CS) {
    unsigned int t = t0 + tid;
    float g = 0.0f, be = 0.0f;
    if (t < T_in) {
      float bv = __half2float(b_f16[t * num_v + hi]);
      be = 1.0f / (1.0f + __expf(-bv));
      float av = __half2float(a_f16[t * num_v + hi]);
      float dt = av + dt_bias[hi];
      float softplus_dt = __logf(1.0f + __expf(dt));
      float a_log_neg_exp = -__expf(a_log[hi]);
      g = softplus_dt * a_log_neg_exp;
    }
    g_sm[tid] = g;
    beta_sm[tid] = be;
  }
  __syncthreads();
  if (tid == 0) {
    float acc = 0.0f;
    for (unsigned int i = 0; i < CS; ++i) {
      acc += g_sm[i];
      gc_sm[i] = acc;
    }
  }
  __syncthreads();
  const unsigned long long row0 = (unsigned long long)hi * T_pad + t0;
  if (tid < CS) g_cum[row0 + tid] = gc_sm[tid];
  const float g_last = gc_sm[CS - 1];

  for (unsigned int r = 0; r < CS; ++r) {
    unsigned int t = t0 + r;
    rows[r * LD + tid] = (t < T_in) ? gp_ld(post_conv + (unsigned long long)t * conv_dim + h_in * HD + tid) : 0.0f;
  }
  __syncthreads();
  if (tid < CS) {
    float ss = 0.0f;
    for (unsigned int d = 0; d < HD; ++d) {
      float v = rows[tid * LD + d];
      ss += v * v;
    }
    inv_sm[tid] = rsqrtf(ss + eps) * q_scale;
  }
  __syncthreads();
  for (unsigned int r = 0; r < CS; ++r) {
    unsigned long long o = (row0 + r) * HD + tid;
    float qn = rows[r * LD + tid] * inv_sm[r];
    q_n[o] = qn;
    q_sc[o] = qn * __expf(gc_sm[r]);
  }
  __syncthreads();

  for (unsigned int r = 0; r < CS; ++r) {
    unsigned int t = t0 + r;
    rows[r * LD + tid] = (t < T_in) ? gp_ld(post_conv + (unsigned long long)t * conv_dim + key_dim + h_in * HD + tid) : 0.0f;
  }
  __syncthreads();
  if (tid < CS) {
    float ss = 0.0f;
    for (unsigned int d = 0; d < HD; ++d) {
      float v = rows[tid * LD + d];
      ss += v * v;
    }
    inv_sm[tid] = rsqrtf(ss + eps) * 1.0f;
  }
  __syncthreads();
  for (unsigned int r = 0; r < CS; ++r) {
    unsigned long long o = (row0 + r) * HD + tid;
    float kn = rows[r * LD + tid] * inv_sm[r];
    float kb = kn * beta_sm[r];
    k_n[o] = kn;
    k_beta[o] = kb;
    kcdi[o] = kb * __expf(gc_sm[r]);
    k_dec[o] = kn * __expf(g_last - gc_sm[r]);
  }

  for (unsigned int r = 0; r < CS; ++r) {
    unsigned int t = t0 + r;
    float v = (t < T_in) ? gp_ld(post_conv + (unsigned long long)t * conv_dim + 2u * key_dim + hi * HD + tid) : 0.0f;
    v_beta[(row0 + r) * HD + tid] = v * beta_sm[r];
  }
}

#define GDN_PREP_FUSED(NAME, T) \
extern "C" __global__ void __launch_bounds__(128) NAME( \
    const T* post_conv, const __half* b_f16, const __half* a_f16, \
    const float* dt_bias, const float* a_log, \
    float* q_n, float* q_sc, float* k_n, float* k_beta, float* kcdi, float* k_dec, \
    float* v_beta, float* g_cum, \
    unsigned int T_in, unsigned int T_pad, unsigned int num_v, unsigned int n_rep, \
    unsigned int key_dim, float q_scale, float eps) { \
  gdn_prep_fused_impl<T>(post_conv, b_f16, a_f16, dt_bias, a_log, q_n, q_sc, k_n, k_beta, \
      kcdi, k_dec, v_beta, g_cum, T_in, T_pad, num_v, n_rep, key_dim, q_scale, eps); \
}
GDN_PREP_FUSED(gdn_prep_fused_f16, __half)
GDN_PREP_FUSED(gdn_prep_fused_bf16, __nv_bfloat16)
GDN_PREP_FUSED(gdn_prep_fused_f32, float)

extern "C" __global__ void __launch_bounds__(256) compute_chunk_prep_t64_f32(
    const float* __restrict__ k_beta,
    const float* __restrict__ key,
    const float* __restrict__ g_cumsum,
    const float* __restrict__ q_n,
    const float* __restrict__ v_beta,
    const float* __restrict__ kcdi,
    float* __restrict__ value_proc,
    float* __restrict__ k_cumdecay,
    float* __restrict__ attn_qk,
    unsigned int bh,
    unsigned int nc
) {
    const unsigned int CS = 64, HK = 128, TK = 32, LD = 33, ALD = 65;
    unsigned int b = blockIdx.x;
    unsigned int c = blockIdx.y;
    unsigned int tid = threadIdx.x;
    if (b >= bh || c >= nc) return;

    __shared__ float g_sm[64];
    __shared__ float buf[2 * 64 * 33];
    __shared__ float attn_sm[64 * 65];
    float* kb_s = buf;
    float* key_s = buf + 64 * 33;
    float* bt = buf;

    unsigned long long base_kv = ((unsigned long long)b * nc + c) * CS * HK;
    unsigned long long base_g  = ((unsigned long long)b * nc + c) * CS;
    unsigned long long base_attn = ((unsigned long long)b * nc + c) * CS * CS;

    if (tid < CS) g_sm[tid] = g_cumsum[base_g + tid];
    unsigned int ty = tid >> 4, tx = tid & 15;

    auto abt = [&](const float* A, const float* B, float (&acc)[4][4]) {
        #pragma unroll
        for (int r = 0; r < 4; ++r)
            #pragma unroll
            for (int q = 0; q < 4; ++q) acc[r][q] = 0.0f;
        for (unsigned int k0 = 0; k0 < HK; k0 += TK) {
            __syncthreads();
            #pragma unroll
            for (int p = 0; p < 8; ++p) {
                unsigned int e = p * 256 + tid;
                unsigned int row = e >> 5, col = e & 31;
                kb_s[row * LD + col]  = A[base_kv + (unsigned long long)row * HK + k0 + col];
                key_s[row * LD + col] = B[base_kv + (unsigned long long)row * HK + k0 + col];
            }
            __syncthreads();
            #pragma unroll 8
            for (unsigned int d = 0; d < TK; ++d) {
                float a[4], bb[4];
                #pragma unroll
                for (int r = 0; r < 4; ++r) a[r] = kb_s[(ty + 16 * r) * LD + d];
                #pragma unroll
                for (int q = 0; q < 4; ++q) bb[q] = key_s[(tx + 16 * q) * LD + d];
                #pragma unroll
                for (int r = 0; r < 4; ++r)
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) acc[r][q] += a[r] * bb[q];
            }
        }
        __syncthreads();
    };

    {
        float acc[4][4];
        abt(k_beta, key, acc);
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            unsigned int i = ty + 16 * r;
            float g_i = g_sm[i];
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                unsigned int j = tx + 16 * q;
                float dm = (j <= i) ? __expf(g_i - g_sm[j]) : 0.0f;
                attn_sm[i * ALD + j] = (j < i) ? -acc[r][q] * dm : 0.0f;
            }
        }
    }
    __syncthreads();
    for (unsigned int row = 1; row < CS; ++row) {
        float new_val = 0.0f;
        bool active = (tid < row);
        if (active) {
            unsigned int j = tid;
            float s = 0.0f;
            for (unsigned int l = 0; l < row; ++l) {
                s += attn_sm[row * ALD + l] * attn_sm[l * ALD + j];
            }
            new_val = attn_sm[row * ALD + j] + s;
        }
        __syncthreads();
        if (active) attn_sm[row * ALD + tid] = new_val;
        __syncthreads();
    }
    if (tid < CS) attn_sm[tid * ALD + tid] += 1.0f;
    __syncthreads();

    auto attn_mul = [&](const float* X, float* Y) {
        for (unsigned int h0 = 0; h0 < HK; h0 += 64) {
            #pragma unroll
            for (int p = 0; p < 16; ++p) {
                unsigned int e = p * 256 + tid;
                unsigned int u = e >> 6, j = e & 63;
                bt[u * ALD + j] = X[base_kv + (unsigned long long)u * HK + h0 + j];
            }
            __syncthreads();
            float acc[4][4];
            #pragma unroll
            for (int r = 0; r < 4; ++r)
                #pragma unroll
                for (int q = 0; q < 4; ++q) acc[r][q] = 0.0f;
            #pragma unroll 8
            for (unsigned int u = 0; u < CS; ++u) {
                float a[4], bb[4];
                #pragma unroll
                for (int r = 0; r < 4; ++r) a[r] = attn_sm[(ty + 16 * r) * ALD + u];
                #pragma unroll
                for (int q = 0; q < 4; ++q) bb[q] = bt[u * ALD + tx + 16 * q];
                #pragma unroll
                for (int r = 0; r < 4; ++r)
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) acc[r][q] += a[r] * bb[q];
            }
            #pragma unroll
            for (int r = 0; r < 4; ++r)
                #pragma unroll
                for (int q = 0; q < 4; ++q)
                    Y[base_kv + (unsigned long long)(ty + 16 * r) * HK + h0 + tx + 16 * q] = acc[r][q] + 0.0f;
            __syncthreads();
        }
    };
    attn_mul(v_beta, value_proc);
    attn_mul(kcdi, k_cumdecay);

    {
        float acc[4][4];
        abt(q_n, key, acc);
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            unsigned int i = ty + 16 * r;
            float g_i = g_sm[i];
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                unsigned int j = tx + 16 * q;
                float dm = (j <= i) ? __expf(g_i - g_sm[j]) : 0.0f;
                attn_qk[base_attn + i * CS + j] = (acc[r][q] + 0.0f) * dm;
            }
        }
    }
}
