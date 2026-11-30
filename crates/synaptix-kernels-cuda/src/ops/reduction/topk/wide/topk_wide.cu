#define TW_MISSING 0xFFFFFFFFu
#define TW_BINS 256

__device__ __forceinline__ void tw_hist_add(unsigned int* hist, unsigned int bin) {
    unsigned int peers = __match_any_sync(0xFFFFFFFFu, bin);
    unsigned int lane = threadIdx.x & 31u;
    if (bin < TW_BINS && lane == (unsigned int)(__ffs(peers) - 1)) atomicAdd(&hist[bin], (unsigned int)__popc(peers));
}

__device__ __forceinline__ unsigned int tw_key(float v) {
    unsigned int b = __float_as_uint(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

extern "C" __global__ void topk_wide_f32(
    const float* __restrict__ scores,
    const unsigned int* __restrict__ valid,
    unsigned int* __restrict__ out,
    unsigned int rows,
    unsigned int cols,
    unsigned int k,
    unsigned int recent
) {
    __shared__ unsigned int hist[TW_BINS];
    __shared__ unsigned int shared_prefix;
    __shared__ unsigned int shared_bin;
    __shared__ unsigned int taken;
    __shared__ unsigned int cnt_above[1024];
    __shared__ unsigned int cnt_equal[1024];
    __shared__ unsigned int cnt_skip[1024];

    unsigned int row = blockIdx.x;
    if (row >= rows) return;
    unsigned int tid = threadIdx.x, bs = blockDim.x;
    const float* src = scores + (unsigned long long)row * cols;
    unsigned int* dst = out + (unsigned long long)row * k;
    unsigned int n = valid[row];
    if (n > cols) n = cols;

    if (n <= k) {
        for (unsigned int i = tid; i < k; i += bs) dst[i] = (i < n) ? i : TW_MISSING;
        return;
    }

    for (unsigned int b = tid; b < TW_BINS; b += bs) hist[b] = 0;
    __syncthreads();
    for (unsigned int base = 0; base < n; base += bs) {
        unsigned int i = base + tid;
        unsigned int bin = TW_BINS;
        if (i < n) bin = tw_key(src[i]) >> 24;
        tw_hist_add(hist, bin);
    }
    __syncthreads();
    if (tid == 0) {
        unsigned int acc = 0, bin = 0;
        for (int b = TW_BINS - 1; b >= 0; --b) {
            unsigned int c = hist[b];
            if (acc + c >= k) {
                bin = (unsigned int)b;
                break;
            }
            acc += c;
        }
        shared_bin = bin;
        shared_prefix = acc;
    }
    __syncthreads();
    unsigned int hi_bin = shared_bin;
    unsigned int above = shared_prefix;

    for (unsigned int b = tid; b < TW_BINS; b += bs) hist[b] = 0;
    __syncthreads();
    for (unsigned int base = 0; base < n; base += bs) {
        unsigned int i = base + tid;
        unsigned int bin = TW_BINS;
        if (i < n) {
            unsigned int bits = tw_key(src[i]);
            if ((bits >> 24) == hi_bin) bin = (bits >> 16) & 0xFFu;
        }
        tw_hist_add(hist, bin);
    }
    __syncthreads();
    if (tid == 0) {
        unsigned int acc = above, bin = 0;
        for (int b = TW_BINS - 1; b >= 0; --b) {
            unsigned int c = hist[b];
            if (acc + c >= k) {
                bin = (unsigned int)b;
                break;
            }
            acc += c;
        }
        shared_bin = (hi_bin << 8) | bin;
        shared_prefix = acc;
    }
    __syncthreads();
    unsigned int hi16 = shared_bin;
    unsigned int above16 = shared_prefix;

    for (unsigned int b = tid; b < TW_BINS; b += bs) hist[b] = 0;
    __syncthreads();
    for (unsigned int base = 0; base < n; base += bs) {
        unsigned int i = base + tid;
        unsigned int bin = TW_BINS;
        if (i < n) {
            unsigned int bits = tw_key(src[i]);
            if ((bits >> 16) == hi16) bin = (bits >> 8) & 0xFFu;
        }
        tw_hist_add(hist, bin);
    }
    __syncthreads();
    if (tid == 0) {
        unsigned int acc = above16, bin = 0;
        for (int b = TW_BINS - 1; b >= 0; --b) {
            unsigned int c = hist[b];
            if (acc + c >= k) {
                bin = (unsigned int)b;
                break;
            }
            acc += c;
        }
        shared_bin = (hi16 << 8) | bin;
        taken = 0;
    }
    __syncthreads();
    unsigned int thresh = shared_bin;

    unsigned int seg = (n + bs - 1u) / bs;
    unsigned int lo = tid * seg;
    unsigned int hi = lo + seg < n ? lo + seg : n;
    unsigned int ca = 0, ce = 0;
    for (unsigned int i = lo; i < hi; ++i) {
        unsigned int bits = tw_key(src[i]) >> 8;
        ca += bits > thresh;
        ce += bits == thresh;
    }
    cnt_above[tid] = ca;
    cnt_equal[tid] = ce;
    __syncthreads();
    if (tid == 0) {
        unsigned int total_above = 0;
        for (unsigned int t = 0; t < bs; ++t) total_above += cnt_above[t];
        unsigned int need = total_above < k ? k - total_above : 0u;

        if (recent) {
            for (int t = (int)bs - 1; t >= 0; --t) {
                unsigned int e = cnt_equal[t];
                unsigned int take = need < e ? need : e;
                cnt_skip[t] = e - take;
                cnt_equal[t] = take;
                need -= take;
            }
        } else {
            for (unsigned int t = 0; t < bs; ++t) {
                unsigned int e = cnt_equal[t];
                unsigned int take = need < e ? need : e;
                cnt_skip[t] = 0u;
                cnt_equal[t] = take;
                need -= take;
            }
        }
        unsigned int slot = 0;
        for (unsigned int t = 0; t < bs; ++t) {
            unsigned int a = cnt_above[t];
            cnt_above[t] = slot;
            slot += a + cnt_equal[t];
        }
        taken = slot < k ? slot : k;
    }
    __syncthreads();
    {
        unsigned int slot = cnt_above[tid];
        unsigned int skip = cnt_skip[tid];
        unsigned int quota = cnt_equal[tid];
        for (unsigned int i = lo; i < hi; ++i) {
            unsigned int bits = tw_key(src[i]) >> 8;
            bool in = bits > thresh;
            if (bits == thresh) {
                if (skip > 0u) --skip;
                else if (quota > 0u) { in = true; --quota; }
            }
            if (in) {
                if (slot < k) dst[slot] = i;
                ++slot;
            }
        }
    }
    __syncthreads();

    if (taken < k) {
        for (unsigned int i = tid + taken; i < k; i += bs) dst[i] = TW_MISSING;
    }
}
