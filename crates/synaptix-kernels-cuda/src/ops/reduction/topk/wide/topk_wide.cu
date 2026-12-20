#define TW_MISSING 0xFFFFFFFFu
#define TW_BINS12 4096u
#define TW_CAND_CAP 16384u
#define TW_MAX_GRID 128u
#define TW_MAX_K_MB 4096u

__device__ __forceinline__ unsigned int tw_key(float v) {
    unsigned int b = __float_as_uint(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

__device__ __forceinline__ void tw_hist12_add(unsigned int* hist, unsigned int bin) {
    unsigned int peers = __match_any_sync(0xFFFFFFFFu, bin);
    unsigned int lane = threadIdx.x & 31u;
    if (bin < TW_BINS12 && lane == (unsigned int)(__ffs(peers) - 1)) {
        atomicAdd(&hist[bin], (unsigned int)__popc(peers));
    }
}

__device__ __forceinline__ unsigned int tw_warp_scan_excl(unsigned int v, unsigned int lane) {
    unsigned int x = v;
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        unsigned int n = __shfl_up_sync(0xFFFFFFFFu, x, o);
        if (lane >= (unsigned int)o) x += n;
    }
    return x - v;
}

__device__ __forceinline__ unsigned int tw_block_scan_excl(unsigned int v, unsigned int* warp_totals, unsigned int tid, unsigned int nw) {
    unsigned int lane = tid & 31u;
    unsigned int wid = tid >> 5;
    unsigned int ex = tw_warp_scan_excl(v, lane);
    if (lane == 31u) warp_totals[wid] = ex + v;
    __syncthreads();
    if (wid == 0u) {
        unsigned int wt = (lane < nw) ? warp_totals[lane] : 0u;
        unsigned int wex = tw_warp_scan_excl(wt, lane);
        if (lane < nw) warp_totals[lane] = wex;
    }
    __syncthreads();
    return ex + warp_totals[wid];
}

__device__ __forceinline__ void tw_find_bin_rev4096(
    const unsigned int* hist,
    unsigned int need,
    unsigned int* out_bin,
    unsigned int* out_above,
    unsigned int* warp_totals,
    unsigned int tid,
    unsigned int bs)
{
    const unsigned int per = TW_BINS12 / bs;
    const unsigned int start = TW_BINS12 - 1u - tid * per;
    unsigned int lsum = 0u;
    for (unsigned int j = 0u; j < per; ++j) lsum += hist[start - j];
    unsigned int base = tw_block_scan_excl(lsum, warp_totals, tid, bs >> 5);
    if (base < need && base + lsum >= need) {
        unsigned int acc = base;
        for (unsigned int j = 0u; j < per; ++j) {
            unsigned int b = start - j;
            unsigned int c = hist[b];
            if (acc + c >= need) {
                *out_bin = b;
                *out_above = acc;
                break;
            }
            acc += c;
        }
    }
}

__device__ __forceinline__ void tw_find_bin_fwd4096(
    const unsigned int* hist,
    unsigned int need,
    unsigned int* out_bin,
    unsigned int* out_below,
    unsigned int* warp_totals,
    unsigned int tid,
    unsigned int bs)
{
    const unsigned int per = TW_BINS12 / bs;
    const unsigned int start = tid * per;
    unsigned int lsum = 0u;
    for (unsigned int j = 0u; j < per; ++j) lsum += hist[start + j];
    unsigned int base = tw_block_scan_excl(lsum, warp_totals, tid, bs >> 5);
    if (base < need && base + lsum >= need) {
        unsigned int acc = base;
        for (unsigned int j = 0u; j < per; ++j) {
            unsigned int b = start + j;
            unsigned int c = hist[b];
            if (acc + c >= need) {
                *out_bin = b;
                *out_below = acc;
                break;
            }
            acc += c;
        }
    }
}

extern "C" __global__ void topk_wide_mb_zero(
    unsigned int* __restrict__ hist,
    unsigned int* __restrict__ meta,
    unsigned int rows)
{
    unsigned int row = blockIdx.x;
    if (row >= rows) return;
    unsigned int* h = hist + (size_t)row * TW_BINS12;
    for (unsigned int i = threadIdx.x; i < TW_BINS12; i += blockDim.x) h[i] = 0u;
    if (threadIdx.x < 8u) meta[(size_t)row * 8u + threadIdx.x] = 0u;
}

extern "C" __global__ void topk_wide_mb_hist12(
    const float* __restrict__ scores,
    const unsigned int* __restrict__ valid,
    unsigned int* __restrict__ out,
    unsigned int* __restrict__ hist,
    unsigned int rows,
    unsigned int cols,
    unsigned int k)
{
    __shared__ unsigned int sh[TW_BINS12];
    unsigned int row = blockIdx.y;
    if (row >= rows) return;
    unsigned int n = valid[row];
    if (n > cols) n = cols;
    unsigned int tid = threadIdx.x;
    unsigned int bs = blockDim.x;

    if (n <= k) {
        if (blockIdx.x == 0u) {
            unsigned int* dst = out + (size_t)row * k;
            for (unsigned int i = tid; i < k; i += bs) dst[i] = (i < n) ? i : TW_MISSING;
        }
        return;
    }

    for (unsigned int i = tid; i < TW_BINS12; i += bs) sh[i] = 0u;
    __syncthreads();

    const float* src = scores + (size_t)row * cols;
    unsigned int stride = gridDim.x * bs;
    if ((((unsigned long long)src) & 15ull) == 0ull) {
        unsigned int n4 = n >> 2;
        const float4* src4 = reinterpret_cast<const float4*>(src);
        for (unsigned int base = blockIdx.x * bs; base < n4; base += stride) {
            unsigned int idx4 = base + tid;
            unsigned int b0 = TW_BINS12, b1 = TW_BINS12, b2 = TW_BINS12, b3 = TW_BINS12;
            if (idx4 < n4) {
                float4 v = src4[idx4];
                b0 = tw_key(v.x) >> 20;
                b1 = tw_key(v.y) >> 20;
                b2 = tw_key(v.z) >> 20;
                b3 = tw_key(v.w) >> 20;
            }
            tw_hist12_add(sh, b0);
            tw_hist12_add(sh, b1);
            tw_hist12_add(sh, b2);
            tw_hist12_add(sh, b3);
        }
        if (blockIdx.x == 0u) {
            unsigned int tail = n4 << 2;
            unsigned int bin = (tail + tid < n) ? (tw_key(src[tail + tid]) >> 20) : TW_BINS12;
            tw_hist12_add(sh, bin);
        }
    } else {
        for (unsigned int base = blockIdx.x * bs; base < n; base += stride) {
            unsigned int i = base + tid;
            unsigned int bin = (i < n) ? (tw_key(src[i]) >> 20) : TW_BINS12;
            tw_hist12_add(sh, bin);
        }
    }
    __syncthreads();

    unsigned int* gh = hist + (size_t)row * TW_BINS12;
    for (unsigned int i = tid; i < TW_BINS12; i += bs) {
        unsigned int c = sh[i];
        if (c != 0u) atomicAdd(&gh[i], c);
    }
}

extern "C" __global__ void topk_wide_mb_thresh12(
    const unsigned int* __restrict__ valid,
    unsigned int* __restrict__ hist,
    unsigned int* __restrict__ meta,
    unsigned int rows,
    unsigned int cols,
    unsigned int k)
{
    __shared__ unsigned int warp_totals[32];
    __shared__ unsigned int s_bin;
    __shared__ unsigned int s_above;
    unsigned int row = blockIdx.x;
    if (row >= rows) return;
    unsigned int n = valid[row];
    if (n > cols) n = cols;
    unsigned int* m = meta + (size_t)row * 8u;
    if (n <= k) {
        if (threadIdx.x == 0u) m[3] = 0u;
        return;
    }

    unsigned int* h = hist + (size_t)row * TW_BINS12;
    if (threadIdx.x == 0u) {
        s_bin = 0u;
        s_above = 0u;
    }
    __syncthreads();
    tw_find_bin_rev4096(h, k, &s_bin, &s_above, warp_totals, threadIdx.x, blockDim.x);
    __syncthreads();

    if (threadIdx.x == 0u) {
        unsigned int hi12 = s_bin;
        unsigned int above12 = s_above;
        unsigned int eq12 = h[hi12];
        m[0] = hi12;
        m[1] = above12;
        m[2] = 0u;
        m[3] = (above12 + eq12 <= TW_CAND_CAP) ? 1u : 2u;
    }
    __syncthreads();
    if (m[3] == 2u) {
        for (unsigned int i = threadIdx.x; i < TW_BINS12; i += blockDim.x) h[i] = 0u;
    }
}

__device__ __forceinline__ void tw_emit_cand(
    bool hit,
    unsigned int key,
    unsigned int idx,
    unsigned int* cand_cnt,
    unsigned int* cand_key,
    unsigned int* cand_idx,
    unsigned int lane)
{
    unsigned int mask = __ballot_sync(0xFFFFFFFFu, hit);
    if (mask == 0u) return;
    unsigned int first = (unsigned int)(__ffs(mask) - 1);
    unsigned int base = 0u;
    if (lane == first) base = atomicAdd(cand_cnt, (unsigned int)__popc(mask));
    base = __shfl_sync(0xFFFFFFFFu, base, first);
    if (hit) {
        unsigned int pos = base + (unsigned int)__popc(mask & ((1u << lane) - 1u));
        if (pos < TW_CAND_CAP) {
            cand_key[pos] = key;
            cand_idx[pos] = idx;
        }
    }
}

extern "C" __global__ void topk_wide_mb_collect(
    const float* __restrict__ scores,
    const unsigned int* __restrict__ valid,
    unsigned int* __restrict__ meta,
    unsigned int* __restrict__ cand_key,
    unsigned int* __restrict__ cand_idx,
    unsigned int rows,
    unsigned int cols)
{
    unsigned int row = blockIdx.y;
    if (row >= rows) return;
    unsigned int* m = meta + (size_t)row * 8u;
    if (m[3] != 1u) return;

    unsigned int n = valid[row];
    if (n > cols) n = cols;
    unsigned int hi12 = m[0];
    unsigned int tid = threadIdx.x;
    unsigned int bs = blockDim.x;
    unsigned int lane = tid & 31u;
    const float* src = scores + (size_t)row * cols;
    unsigned int* ck = cand_key + (size_t)row * TW_CAND_CAP;
    unsigned int* ci = cand_idx + (size_t)row * TW_CAND_CAP;
    unsigned int* cnt = &m[2];

    unsigned int stride = gridDim.x * bs;
    if ((((unsigned long long)src) & 15ull) == 0ull) {
        unsigned int n4 = n >> 2;
        const float4* src4 = reinterpret_cast<const float4*>(src);
        for (unsigned int base = blockIdx.x * bs; base < n4; base += stride) {
            unsigned int idx4 = base + tid;
            bool ok = idx4 < n4;
            unsigned int base_i = idx4 << 2;
            unsigned int k0 = 0u, k1 = 0u, k2 = 0u, k3 = 0u;
            if (ok) {
                float4 v = src4[idx4];
                k0 = tw_key(v.x);
                k1 = tw_key(v.y);
                k2 = tw_key(v.z);
                k3 = tw_key(v.w);
            }
            tw_emit_cand(ok && (k0 >> 20) >= hi12, k0, base_i + 0u, cnt, ck, ci, lane);
            tw_emit_cand(ok && (k1 >> 20) >= hi12, k1, base_i + 1u, cnt, ck, ci, lane);
            tw_emit_cand(ok && (k2 >> 20) >= hi12, k2, base_i + 2u, cnt, ck, ci, lane);
            tw_emit_cand(ok && (k3 >> 20) >= hi12, k3, base_i + 3u, cnt, ck, ci, lane);
        }
        if (blockIdx.x == 0u) {
            unsigned int tail = n4 << 2;
            unsigned int i = tail + tid;
            bool ok = i < n;
            unsigned int key = ok ? tw_key(src[i]) : 0u;
            tw_emit_cand(ok && (key >> 20) >= hi12, key, i, cnt, ck, ci, lane);
        }
    } else {
        for (unsigned int base = blockIdx.x * bs; base < n; base += stride) {
            unsigned int i = base + tid;
            bool ok = i < n;
            unsigned int key = ok ? tw_key(src[i]) : 0u;
            tw_emit_cand(ok && (key >> 20) >= hi12, key, i, cnt, ck, ci, lane);
        }
    }
}

extern "C" __global__ void __launch_bounds__(1024) topk_wide_mb_select(
    const unsigned int* __restrict__ meta,
    const unsigned int* __restrict__ cand_key,
    const unsigned int* __restrict__ cand_idx,
    unsigned int* __restrict__ out,
    unsigned int rows,
    unsigned int k)
{
    __shared__ unsigned int sh[TW_BINS12];
    __shared__ unsigned int sh_out[TW_MAX_K_MB];
    __shared__ unsigned int warp_totals[32];
    __shared__ unsigned int s_bin;
    __shared__ unsigned int s_above;
    __shared__ unsigned int s_out_cnt;

    unsigned int row = blockIdx.x;
    if (row >= rows) return;
    const unsigned int* m = meta + (size_t)row * 8u;
    if (m[3] != 1u) return;

    unsigned int tid = threadIdx.x;
    unsigned int bs = blockDim.x;
    unsigned int hi12 = m[0];
    unsigned int above12 = m[1];
    unsigned int M = m[2];
    if (M > TW_CAND_CAP) M = TW_CAND_CAP;
    const unsigned int* ck = cand_key + (size_t)row * TW_CAND_CAP;
    const unsigned int* ci = cand_idx + (size_t)row * TW_CAND_CAP;
    unsigned int* dst = out + (size_t)row * k;

    if (tid == 0u) s_out_cnt = 0u;
    __syncthreads();

    if (M <= k) {
        for (unsigned int i = tid; i < M; i += bs) sh_out[i] = ci[i];
        if (tid == 0u) s_out_cnt = M;
        __syncthreads();
    } else {
        for (unsigned int i = tid; i < TW_BINS12; i += bs) sh[i] = 0u;
        __syncthreads();
        for (unsigned int base = 0u; base < M; base += bs) {
            unsigned int i = base + tid;
            unsigned int bin = TW_BINS12;
            if (i < M) {
                unsigned int key = ck[i];
                if ((key >> 20) == hi12) bin = (key >> 8) & 0xFFFu;
            }
            tw_hist12_add(sh, bin);
        }
        __syncthreads();
        if (tid == 0u) {
            s_bin = 0u;
            s_above = 0u;
        }
        __syncthreads();
        tw_find_bin_rev4096(sh, k - above12, &s_bin, &s_above, warp_totals, tid, bs);
        __syncthreads();
        unsigned int mid12 = s_bin;
        unsigned int hi24 = (hi12 << 12) | mid12;
        unsigned int above24 = above12 + s_above;

        for (unsigned int i = tid; i < 256u; i += bs) sh[i] = 0u;
        __syncthreads();
        for (unsigned int base = 0u; base < M; base += bs) {
            unsigned int i = base + tid;
            unsigned int bin = TW_BINS12;
            if (i < M) {
                unsigned int key = ck[i];
                if ((key >> 8) == hi24) bin = key & 0xFFu;
            }
            tw_hist12_add(sh, bin);
        }
        __syncthreads();
        if (tid == 0u) {
            unsigned int acc = above24;
            unsigned int b = 0u;
            for (int j = 255; j >= 0; --j) {
                unsigned int c = sh[j];
                if (acc + c >= k) {
                    b = (unsigned int)j;
                    break;
                }
                acc += c;
            }
            s_bin = b;
            s_above = acc;
        }
        __syncthreads();
        unsigned int thresh32 = (hi24 << 8) | s_bin;
        unsigned int above32 = s_above;
        unsigned int eq32 = sh[s_bin];
        unsigned int need_eq = k - above32;

        unsigned int idx_hi12 = 0xFFFu;
        unsigned int idx_mid12 = 0xFFFu;
        unsigned int idx_lo8 = 0xFFu;
        bool need_idx_filter = (eq32 > need_eq);

        if (need_idx_filter) {
            for (unsigned int i = tid; i < TW_BINS12; i += bs) sh[i] = 0u;
            __syncthreads();
            for (unsigned int base = 0u; base < M; base += bs) {
                unsigned int i = base + tid;
                unsigned int bin = (i < M && ck[i] == thresh32) ? ((ci[i] >> 20) & 0xFFFu) : TW_BINS12;
                tw_hist12_add(sh, bin);
            }
            __syncthreads();
            if (tid == 0u) { s_bin = 0u; s_above = 0u; }
            __syncthreads();
            tw_find_bin_fwd4096(sh, need_eq, &s_bin, &s_above, warp_totals, tid, bs);
            __syncthreads();
            idx_hi12 = s_bin;
            unsigned int below_hi = s_above;

            for (unsigned int i = tid; i < TW_BINS12; i += bs) sh[i] = 0u;
            __syncthreads();
            for (unsigned int base = 0u; base < M; base += bs) {
                unsigned int i = base + tid;
                unsigned int bin = TW_BINS12;
                if (i < M && ck[i] == thresh32) {
                    unsigned int idx = ci[i];
                    if ((idx >> 20) == idx_hi12) bin = (idx >> 8) & 0xFFFu;
                }
                tw_hist12_add(sh, bin);
            }
            __syncthreads();
            if (tid == 0u) { s_bin = 0u; s_above = 0u; }
            __syncthreads();
            tw_find_bin_fwd4096(sh, need_eq - below_hi, &s_bin, &s_above, warp_totals, tid, bs);
            __syncthreads();
            idx_mid12 = s_bin;
            unsigned int below_mid = below_hi + s_above;

            for (unsigned int i = tid; i < 256u; i += bs) sh[i] = 0u;
            __syncthreads();
            unsigned int idx_hi24 = (idx_hi12 << 12) | idx_mid12;
            for (unsigned int base = 0u; base < M; base += bs) {
                unsigned int i = base + tid;
                unsigned int bin = TW_BINS12;
                if (i < M && ck[i] == thresh32) {
                    unsigned int idx = ci[i];
                    if ((idx >> 8) == idx_hi24) bin = idx & 0xFFu;
                }
                tw_hist12_add(sh, bin);
            }
            __syncthreads();
            if (tid == 0u) {
                unsigned int acc = below_mid;
                unsigned int b = 0u;
                for (unsigned int j = 0u; j < 256u; ++j) {
                    unsigned int c = sh[j];
                    if (acc + c >= need_eq) {
                        b = j;
                        break;
                    }
                    acc += c;
                }
                s_bin = b;
            }
            __syncthreads();
            idx_lo8 = s_bin;
        }
        unsigned int idx_thresh = (idx_hi12 << 20) | (idx_mid12 << 8) | idx_lo8;

        unsigned int lane = tid & 31u;
        for (unsigned int base = 0u; base < M; base += bs) {
            unsigned int i = base + tid;
            bool take = false;
            unsigned int idx = 0u;
            if (i < M) {
                unsigned int key = ck[i];
                idx = ci[i];
                take = (key > thresh32) || (key == thresh32 && (!need_idx_filter || idx <= idx_thresh));
            }
            unsigned int mask = __ballot_sync(0xFFFFFFFFu, take);
            if (mask != 0u) {
                unsigned int first = (unsigned int)(__ffs(mask) - 1);
                unsigned int wbase = 0u;
                if (lane == first) wbase = atomicAdd(&s_out_cnt, (unsigned int)__popc(mask));
                wbase = __shfl_sync(0xFFFFFFFFu, wbase, first);
                if (take) {
                    unsigned int slot = wbase + (unsigned int)__popc(mask & ((1u << lane) - 1u));
                    if (slot < k) sh_out[slot] = idx;
                }
            }
        }
        __syncthreads();
    }

    unsigned int cnt = s_out_cnt < k ? s_out_cnt : k;
    unsigned int p2 = 1u;
    while (p2 < k) p2 <<= 1;
    if (p2 > TW_MAX_K_MB) p2 = TW_MAX_K_MB;
    for (unsigned int i = cnt + tid; i < p2; i += bs) sh_out[i] = TW_MISSING;
    __syncthreads();

    for (unsigned int size = 2u; size <= p2; size <<= 1) {
        for (unsigned int stride = size >> 1; stride > 0u; stride >>= 1) {
            for (unsigned int j = tid; j < (p2 >> 1); j += bs) {
                unsigned int pos = (j / stride) * (stride << 1) + (j % stride);
                unsigned int partner = pos + stride;
                bool asc = ((pos & size) == 0u);
                unsigned int a = sh_out[pos];
                unsigned int b = sh_out[partner];
                if ((a > b) == asc) {
                    sh_out[pos] = b;
                    sh_out[partner] = a;
                }
            }
            __syncthreads();
        }
    }

    for (unsigned int i = tid; i < k; i += bs) dst[i] = sh_out[i];
}

extern "C" __global__ void topk_wide_mb_hist_mid(
    const float* __restrict__ scores,
    const unsigned int* __restrict__ valid,
    const unsigned int* __restrict__ meta,
    unsigned int* __restrict__ hist,
    unsigned int rows,
    unsigned int cols)
{
    __shared__ unsigned int sh[TW_BINS12];
    unsigned int row = blockIdx.y;
    if (row >= rows) return;
    const unsigned int* m = meta + (size_t)row * 8u;
    if (m[3] != 2u) return;

    unsigned int n = valid[row];
    if (n > cols) n = cols;
    unsigned int hi12 = m[0];
    unsigned int tid = threadIdx.x;
    unsigned int bs = blockDim.x;
    for (unsigned int i = tid; i < TW_BINS12; i += bs) sh[i] = 0u;
    __syncthreads();

    const float* src = scores + (size_t)row * cols;
    unsigned int stride = gridDim.x * bs;
    if ((((unsigned long long)src) & 15ull) == 0ull) {
        unsigned int n4 = n >> 2;
        const float4* src4 = reinterpret_cast<const float4*>(src);
        for (unsigned int base = blockIdx.x * bs; base < n4; base += stride) {
            unsigned int idx4 = base + tid;
            unsigned int b0 = TW_BINS12, b1 = TW_BINS12, b2 = TW_BINS12, b3 = TW_BINS12;
            if (idx4 < n4) {
                float4 v = src4[idx4];
                unsigned int k0 = tw_key(v.x);
                if ((k0 >> 20) == hi12) b0 = (k0 >> 8) & 0xFFFu;
                unsigned int k1 = tw_key(v.y);
                if ((k1 >> 20) == hi12) b1 = (k1 >> 8) & 0xFFFu;
                unsigned int k2 = tw_key(v.z);
                if ((k2 >> 20) == hi12) b2 = (k2 >> 8) & 0xFFFu;
                unsigned int k3 = tw_key(v.w);
                if ((k3 >> 20) == hi12) b3 = (k3 >> 8) & 0xFFFu;
            }
            tw_hist12_add(sh, b0);
            tw_hist12_add(sh, b1);
            tw_hist12_add(sh, b2);
            tw_hist12_add(sh, b3);
        }
        if (blockIdx.x == 0u) {
            unsigned int tail = n4 << 2;
            unsigned int bin = TW_BINS12;
            if (tail + tid < n) {
                unsigned int k0 = tw_key(src[tail + tid]);
                if ((k0 >> 20) == hi12) bin = (k0 >> 8) & 0xFFFu;
            }
            tw_hist12_add(sh, bin);
        }
    } else {
        for (unsigned int base = blockIdx.x * bs; base < n; base += stride) {
            unsigned int i = base + tid;
            unsigned int bin = TW_BINS12;
            if (i < n) {
                unsigned int k0 = tw_key(src[i]);
                if ((k0 >> 20) == hi12) bin = (k0 >> 8) & 0xFFFu;
            }
            tw_hist12_add(sh, bin);
        }
    }
    __syncthreads();

    unsigned int* gh = hist + (size_t)row * TW_BINS12;
    for (unsigned int i = tid; i < TW_BINS12; i += bs) {
        unsigned int c = sh[i];
        if (c != 0u) atomicAdd(&gh[i], c);
    }
}

extern "C" __global__ void topk_wide_mb_thresh24(
    const unsigned int* __restrict__ hist,
    unsigned int* __restrict__ meta,
    unsigned int rows,
    unsigned int k)
{
    __shared__ unsigned int warp_totals[32];
    __shared__ unsigned int s_bin;
    __shared__ unsigned int s_above;
    unsigned int row = blockIdx.x;
    if (row >= rows) return;
    unsigned int* m = meta + (size_t)row * 8u;
    if (m[3] != 2u) return;

    const unsigned int* h = hist + (size_t)row * TW_BINS12;
    unsigned int hi12 = m[0];
    unsigned int above12 = m[1];
    if (threadIdx.x == 0u) { s_bin = 0u; s_above = 0u; }
    __syncthreads();
    tw_find_bin_rev4096(h, k - above12, &s_bin, &s_above, warp_totals, threadIdx.x, blockDim.x);
    __syncthreads();

    if (threadIdx.x == 0u) {
        unsigned int above24 = above12 + s_above;
        m[4] = (hi12 << 12) | s_bin;
        m[5] = above24;
        m[6] = above24 < k ? (k - above24) : 0u;
    }
}

extern "C" __global__ void topk_wide_mb_count_chunks(
    const float* __restrict__ scores,
    const unsigned int* __restrict__ valid,
    const unsigned int* __restrict__ meta,
    unsigned int* __restrict__ block_counts,
    unsigned int rows,
    unsigned int cols)
{
    __shared__ unsigned int wa[8];
    __shared__ unsigned int we[8];
    unsigned int row = blockIdx.y;
    if (row >= rows) return;
    const unsigned int* m = meta + (size_t)row * 8u;
    if (m[3] != 2u) return;

    unsigned int n = valid[row];
    if (n > cols) n = cols;
    unsigned int hi24 = m[4];
    unsigned int g = blockIdx.x;
    unsigned int G = gridDim.x;
    unsigned int chunk = (n + G - 1u) / G;
    unsigned int lo = g * chunk;
    unsigned int hi = lo + chunk;
    if (hi > n) hi = n;

    const float* src = scores + (size_t)row * cols;
    unsigned int tid = threadIdx.x;
    unsigned int bs = blockDim.x;
    unsigned int ca = 0u, ce = 0u;
    for (unsigned int base = lo; base < hi; base += bs) {
        unsigned int i = base + tid;
        if (i < hi) {
            unsigned int bits = tw_key(src[i]) >> 8;
            ca += (bits > hi24);
            ce += (bits == hi24);
        }
    }
    for (int o = 16; o > 0; o >>= 1) {
        ca += __shfl_xor_sync(0xFFFFFFFFu, ca, o);
        ce += __shfl_xor_sync(0xFFFFFFFFu, ce, o);
    }
    unsigned int lane = tid & 31u;
    unsigned int wid = tid >> 5;
    if (lane == 0u) {
        wa[wid] = ca;
        we[wid] = ce;
    }
    __syncthreads();
    if (tid == 0u) {
        unsigned int ta = 0u, te = 0u;
        for (unsigned int w = 0u; w < (bs >> 5); ++w) {
            ta += wa[w];
            te += we[w];
        }
        unsigned int* bc = block_counts + (size_t)row * (2u * TW_MAX_GRID);
        bc[g] = ta;
        bc[TW_MAX_GRID + g] = te;
    }
}

extern "C" __global__ void topk_wide_mb_write_chunks(
    const float* __restrict__ scores,
    const unsigned int* __restrict__ valid,
    const unsigned int* __restrict__ meta,
    const unsigned int* __restrict__ block_counts,
    unsigned int* __restrict__ out,
    unsigned int rows,
    unsigned int cols,
    unsigned int k)
{
    __shared__ unsigned int s_slot;
    __shared__ unsigned int s_eq_rem;
    __shared__ unsigned int wa[8];
    __shared__ unsigned int we[8];

    unsigned int row = blockIdx.y;
    if (row >= rows) return;
    const unsigned int* m = meta + (size_t)row * 8u;
    if (m[3] != 2u) return;

    unsigned int n = valid[row];
    if (n > cols) n = cols;
    unsigned int hi24 = m[4];
    unsigned int need_eq = m[6];
    unsigned int g = blockIdx.x;
    unsigned int G = gridDim.x;
    unsigned int tid = threadIdx.x;
    unsigned int bs = blockDim.x;
    unsigned int lane = tid & 31u;
    unsigned int wid = tid >> 5;

    if (tid == 0u) {
        const unsigned int* bc = block_counts + (size_t)row * (2u * TW_MAX_GRID);
        unsigned int prev_a = 0u, prev_e = 0u;
        for (unsigned int j = 0u; j < g; ++j) {
            prev_a += bc[j];
            prev_e += bc[TW_MAX_GRID + j];
        }
        unsigned int eq_before = prev_e < need_eq ? prev_e : need_eq;
        unsigned int eq_left = need_eq - eq_before;
        unsigned int my_e = bc[TW_MAX_GRID + g];
        s_slot = prev_a + eq_before;
        s_eq_rem = my_e < eq_left ? my_e : eq_left;
    }
    __syncthreads();

    unsigned int chunk = (n + G - 1u) / G;
    unsigned int lo = g * chunk;
    unsigned int hi = lo + chunk;
    if (hi > n) hi = n;
    const float* src = scores + (size_t)row * cols;
    unsigned int* dst = out + (size_t)row * k;

    unsigned int slot = s_slot;
    unsigned int eq_rem = s_eq_rem;

    for (unsigned int base = lo; base < hi; base += bs) {
        unsigned int i = base + tid;
        bool is_a = false, is_e = false;
        if (i < hi) {
            unsigned int bits = tw_key(src[i]) >> 8;
            is_a = bits > hi24;
            is_e = bits == hi24;
        }
        unsigned int ma = __ballot_sync(0xFFFFFFFFu, is_a);
        unsigned int me = __ballot_sync(0xFFFFFFFFu, is_e);
        if (lane == 0u) {
            wa[wid] = (unsigned int)__popc(ma);
            we[wid] = (unsigned int)__popc(me);
        }
        __syncthreads();
        unsigned int w_prev_a = 0u, w_prev_e = 0u, tile_a = 0u, tile_e = 0u;
        for (unsigned int w = 0u; w < (bs >> 5); ++w) {
            if (w < wid) {
                w_prev_a += wa[w];
                w_prev_e += we[w];
            }
            tile_a += wa[w];
            tile_e += we[w];
        }
        unsigned int lmask = (1u << lane) - 1u;
        unsigned int eq_rank = w_prev_e + (unsigned int)__popc(me & lmask);
        bool take_e = is_e && (eq_rank < eq_rem);
        bool take = is_a || take_e;
        if (take) {
            unsigned int a_rank = w_prev_a + (unsigned int)__popc(ma & lmask);
            unsigned int e_before = eq_rank < eq_rem ? eq_rank : eq_rem;
            unsigned int pos = slot + a_rank + e_before;
            if (pos < k) dst[pos] = i;
        }
        unsigned int used_e = tile_e < eq_rem ? tile_e : eq_rem;
        slot += tile_a + used_e;
        eq_rem -= used_e;
        __syncthreads();
    }
}

extern "C" __global__ void __launch_bounds__(1024) topk_wide_f32(
    const float* __restrict__ scores,
    const unsigned int* __restrict__ valid,
    unsigned int* __restrict__ out,
    unsigned int rows,
    unsigned int cols,
    unsigned int k,
    unsigned int recent)
{
    __shared__ unsigned int hist[TW_BINS12];
    __shared__ unsigned int warp_totals[32];
    __shared__ unsigned int wa[32];
    __shared__ unsigned int we[32];
    __shared__ unsigned int s_bin;
    __shared__ unsigned int s_above;
    (void)recent;

    unsigned int row = blockIdx.x;
    if (row >= rows) return;
    unsigned int tid = threadIdx.x;
    unsigned int bs = blockDim.x;
    unsigned int lane = tid & 31u;
    unsigned int wid = tid >> 5;
    const float* src = scores + (size_t)row * cols;
    unsigned int* dst = out + (size_t)row * k;
    unsigned int n = valid[row];
    if (n > cols) n = cols;

    if (n <= k) {
        for (unsigned int i = tid; i < k; i += bs) dst[i] = (i < n) ? i : TW_MISSING;
        return;
    }

    for (unsigned int b = tid; b < TW_BINS12; b += bs) hist[b] = 0u;
    __syncthreads();

    bool vec4 = ((((unsigned long long)src) & 15ull) == 0ull);
    unsigned int n4 = n >> 2;
    const float4* src4 = reinterpret_cast<const float4*>(src);
    if (vec4) {
        for (unsigned int base = 0u; base < n4; base += bs) {
            unsigned int i4 = base + tid;
            unsigned int b0 = TW_BINS12, b1 = TW_BINS12, b2 = TW_BINS12, b3 = TW_BINS12;
            if (i4 < n4) {
                float4 v = src4[i4];
                b0 = tw_key(v.x) >> 20;
                b1 = tw_key(v.y) >> 20;
                b2 = tw_key(v.z) >> 20;
                b3 = tw_key(v.w) >> 20;
            }
            tw_hist12_add(hist, b0);
            tw_hist12_add(hist, b1);
            tw_hist12_add(hist, b2);
            tw_hist12_add(hist, b3);
        }
        {
            unsigned int tail = n4 << 2;
            unsigned int bin = (tail + tid < n) ? (tw_key(src[tail + tid]) >> 20) : TW_BINS12;
            tw_hist12_add(hist, bin);
        }
    } else {
        for (unsigned int base = 0u; base < n; base += bs) {
            unsigned int i = base + tid;
            unsigned int bin = (i < n) ? (tw_key(src[i]) >> 20) : TW_BINS12;
            tw_hist12_add(hist, bin);
        }
    }
    __syncthreads();

    if (tid == 0u) { s_bin = 0u; s_above = 0u; }
    __syncthreads();
    tw_find_bin_rev4096(hist, k, &s_bin, &s_above, warp_totals, tid, bs);
    __syncthreads();
    unsigned int hi12 = s_bin;
    unsigned int above12 = s_above;

    for (unsigned int b = tid; b < TW_BINS12; b += bs) hist[b] = 0u;
    __syncthreads();

    if (vec4) {
        for (unsigned int base = 0u; base < n4; base += bs) {
            unsigned int i4 = base + tid;
            unsigned int b0 = TW_BINS12, b1 = TW_BINS12, b2 = TW_BINS12, b3 = TW_BINS12;
            if (i4 < n4) {
                float4 v = src4[i4];
                unsigned int k0 = tw_key(v.x);
                if ((k0 >> 20) == hi12) b0 = (k0 >> 8) & 0xFFFu;
                unsigned int k1 = tw_key(v.y);
                if ((k1 >> 20) == hi12) b1 = (k1 >> 8) & 0xFFFu;
                unsigned int k2 = tw_key(v.z);
                if ((k2 >> 20) == hi12) b2 = (k2 >> 8) & 0xFFFu;
                unsigned int k3 = tw_key(v.w);
                if ((k3 >> 20) == hi12) b3 = (k3 >> 8) & 0xFFFu;
            }
            tw_hist12_add(hist, b0);
            tw_hist12_add(hist, b1);
            tw_hist12_add(hist, b2);
            tw_hist12_add(hist, b3);
        }
        {
            unsigned int tail = n4 << 2;
            unsigned int bin = TW_BINS12;
            if (tail + tid < n) {
                unsigned int k0 = tw_key(src[tail + tid]);
                if ((k0 >> 20) == hi12) bin = (k0 >> 8) & 0xFFFu;
            }
            tw_hist12_add(hist, bin);
        }
    } else {
        for (unsigned int base = 0u; base < n; base += bs) {
            unsigned int i = base + tid;
            unsigned int bin = TW_BINS12;
            if (i < n) {
                unsigned int k0 = tw_key(src[i]);
                if ((k0 >> 20) == hi12) bin = (k0 >> 8) & 0xFFFu;
            }
            tw_hist12_add(hist, bin);
        }
    }
    __syncthreads();

    if (tid == 0u) { s_bin = 0u; s_above = 0u; }
    __syncthreads();
    tw_find_bin_rev4096(hist, k - above12, &s_bin, &s_above, warp_totals, tid, bs);
    __syncthreads();
    unsigned int thresh = (hi12 << 12) | s_bin;
    unsigned int above24 = above12 + s_above;
    unsigned int eq_rem = above24 < k ? (k - above24) : 0u;
    unsigned int slot = 0u;

    for (unsigned int base = 0u; base < n; base += bs) {
        unsigned int i = base + tid;
        bool is_a = false, is_e = false;
        if (i < n) {
            unsigned int bits = tw_key(src[i]) >> 8;
            is_a = bits > thresh;
            is_e = bits == thresh;
        }
        unsigned int ma = __ballot_sync(0xFFFFFFFFu, is_a);
        unsigned int me = __ballot_sync(0xFFFFFFFFu, is_e);
        if (lane == 0u) {
            wa[wid] = (unsigned int)__popc(ma);
            we[wid] = (unsigned int)__popc(me);
        }
        __syncthreads();
        unsigned int w_prev_a = 0u, w_prev_e = 0u, tile_a = 0u, tile_e = 0u;
        for (unsigned int w = 0u; w < 32u; ++w) {
            if (w < wid) {
                w_prev_a += wa[w];
                w_prev_e += we[w];
            }
            tile_a += wa[w];
            tile_e += we[w];
        }
        unsigned int lmask = (1u << lane) - 1u;
        unsigned int eq_rank = w_prev_e + (unsigned int)__popc(me & lmask);
        bool take_e = is_e && (eq_rank < eq_rem);
        bool take = is_a || take_e;
        if (take) {
            unsigned int a_rank = w_prev_a + (unsigned int)__popc(ma & lmask);
            unsigned int e_before = eq_rank < eq_rem ? eq_rank : eq_rem;
            unsigned int pos = slot + a_rank + e_before;
            if (pos < k) dst[pos] = i;
        }
        unsigned int used_e = tile_e < eq_rem ? tile_e : eq_rem;
        slot += tile_a + used_e;
        eq_rem -= used_e;
        __syncthreads();
    }

    if (slot < k) {
        for (unsigned int i = slot + tid; i < k; i += bs) dst[i] = TW_MISSING;
    }
}
