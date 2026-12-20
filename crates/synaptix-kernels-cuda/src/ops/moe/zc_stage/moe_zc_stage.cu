struct ZcArgs {
    unsigned long long idx, tab_gu, tab_dn, host_gu, host_dn, owner, used, clock, stats;
    unsigned long long eff_gu, eff_dn, cp_src_gu, cp_src_dn, cp_dst;
    unsigned long long slot_base, slot_bytes, gu_bytes, dn_bytes;
    unsigned int pairs, experts, slots, _pad;

    unsigned long long router_w, x, logits, wts;
    unsigned int rows, k, H, _pad2;

    unsigned long long host_gu_s, host_dn_s, eff_gu_s, eff_dn_s, cp_src_gu_s, cp_src_dn_s;
    unsigned long long gu_s_bytes, dn_s_bytes;

    unsigned long long select_bias;
    float routed_scale;
    unsigned int _pad3;
};

__device__ __forceinline__ unsigned long long zc_dn_off(const ZcArgs& a) { return a.gu_bytes + a.gu_s_bytes; }

__device__ __forceinline__ void zc_eff_s(const ZcArgs& a, unsigned int p, unsigned int e, unsigned long long slot_gu) {
    if (a.eff_gu_s == 0ull) return;
    unsigned long long* egs = (unsigned long long*)a.eff_gu_s;
    unsigned long long* eds = (unsigned long long*)a.eff_dn_s;
    if (slot_gu != 0ull) {
        egs[p] = slot_gu + a.gu_bytes;
        eds[p] = slot_gu + zc_dn_off(a) + a.dn_bytes;
    } else {
        egs[p] = ((const unsigned long long*)a.host_gu_s)[e];
        eds[p] = ((const unsigned long long*)a.host_dn_s)[e];
    }
}

__device__ __forceinline__ void zc_cp_s(const ZcArgs& a, unsigned int p, unsigned int e) {
    if (a.cp_src_gu_s == 0ull) return;
    ((unsigned long long*)a.cp_src_gu_s)[p] = ((const unsigned long long*)a.host_gu_s)[e];
    ((unsigned long long*)a.cp_src_dn_s)[p] = ((const unsigned long long*)a.host_dn_s)[e];
}

#include <cuda_fp16.h>
#include <cuda_bf16.h>

extern "C" __global__ void zc_router(ZcArgs a) {
    const unsigned e = blockIdx.x * 4u + (threadIdx.x >> 5);
    const unsigned t = blockIdx.y;
    if (e >= a.experts) return;
    const unsigned lane = threadIdx.x & 31u;
    const float4* w4 = reinterpret_cast<const float4*>((const float*)a.router_w + (size_t)e * a.H);
    const __half2* x2 = reinterpret_cast<const __half2*>((const __half*)a.x + (size_t)t * a.H);
    float acc = 0.f;
    const unsigned k4 = a.H >> 2;
    for (unsigned i = lane; i < k4; i += 32u) {
        const float4 wv = __ldg(w4 + i);
        const float2 xa = __half22float2(x2[2 * i]);
        const float2 xb = __half22float2(x2[2 * i + 1]);
        acc = fmaf(wv.x, xa.x, acc);
        acc = fmaf(wv.y, xa.y, acc);
        acc = fmaf(wv.z, xb.x, acc);
        acc = fmaf(wv.w, xb.y, acc);
    }
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) ((float*)a.logits)[(size_t)t * a.experts + e] = acc;
}

extern "C" __global__ void zc_router_bf16(ZcArgs a) {
    const unsigned e = blockIdx.x * 4u + (threadIdx.x >> 5);
    const unsigned t = blockIdx.y;
    if (e >= a.experts) return;
    const unsigned lane = threadIdx.x & 31u;
    const float4* w4 = reinterpret_cast<const float4*>((const float*)a.router_w + (size_t)e * a.H);
    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>((const __nv_bfloat16*)a.x + (size_t)t * a.H);
    float acc = 0.f;
    const unsigned k4 = a.H >> 2;
    for (unsigned i = lane; i < k4; i += 32u) {
        const float4 wv = __ldg(w4 + i);
        const float2 xa = __bfloat1622float2(x2[2 * i]);
        const float2 xb = __bfloat1622float2(x2[2 * i + 1]);
        acc = fmaf(wv.x, xa.x, acc);
        acc = fmaf(wv.y, xa.y, acc);
        acc = fmaf(wv.z, xb.x, acc);
        acc = fmaf(wv.w, xb.y, acc);
    }
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) ((float*)a.logits)[(size_t)t * a.experts + e] = acc;
}

extern "C" __global__ void zc_topk(ZcArgs a) {
    __shared__ float vals[1024];
    __shared__ float red_v[8];
    __shared__ unsigned red_i[8];
    __shared__ float top_v[64];
    const unsigned t = blockIdx.x, tid = threadIdx.x, bs = blockDim.x;
    const unsigned lane = tid & 31u, wid = tid >> 5, nw = bs >> 5;
    const float NEG = __int_as_float(0xFF800000);
    const float* src = (const float*)a.logits + (size_t)t * a.experts;
    const bool sig = (a._pad & 4u) != 0u;
    const float* bias = (const float*)a.select_bias;
    for (unsigned i = tid; i < a.experts; i += bs) {
        float v = src[i];
        if (sig) {
            v = 1.0f / (1.0f + __expf(-v));
            if (bias != nullptr) v += bias[i];
        }
        vals[i] = v;
    }
    __syncthreads();
    for (unsigned slot = 0; slot < a.k; ++slot) {
        float best = NEG;
        unsigned bi = 0xffffffffu;
        for (unsigned i = tid; i < a.experts; i += bs) {
            const float v = vals[i];
            if (v > best || bi == 0xffffffffu) { best = v; bi = i; }
        }
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, best, o);
            const unsigned oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > best || (ov == best && oi < bi)) { best = ov; bi = oi; }
        }
        if (lane == 0) { red_v[wid] = best; red_i[wid] = bi; }
        __syncthreads();
        if (wid == 0) {
            best = lane < nw ? red_v[lane] : NEG;
            bi = lane < nw ? red_i[lane] : 0xffffffffu;
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, best, o);
                const unsigned oi = __shfl_xor_sync(0xffffffffu, bi, o);
                if (ov > best || (ov == best && oi < bi)) { best = ov; bi = oi; }
            }
            if (lane == 0) {
                ((unsigned*)a.idx)[t * a.k + slot] = bi;
                top_v[slot] = (sig && bias != nullptr) ? (best - bias[bi]) : best;
                vals[bi] = NEG;
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        if (sig) {
            float sum = 1e-20f;
            for (unsigned j = 0; j < a.k; ++j) sum += top_v[j];
            const float inv = a.routed_scale / sum;
            for (unsigned j = 0; j < a.k; ++j) ((float*)a.wts)[t * a.k + j] = top_v[j] * inv;
        } else {

            const float m = top_v[0];
            float sum = 0.f;
            for (unsigned j = 0; j < a.k; ++j) sum += __expf(top_v[j] - m);
            for (unsigned j = 0; j < a.k; ++j) ((float*)a.wts)[t * a.k + j] = __expf(top_v[j] - m) / sum;
        }
    }
}

extern "C" __global__ void zc_lru(ZcArgs a) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    const unsigned int* idx = (const unsigned int*)a.idx;
    unsigned long long* tg = (unsigned long long*)a.tab_gu;
    unsigned long long* td = (unsigned long long*)a.tab_dn;
    const unsigned long long* hg = (const unsigned long long*)a.host_gu;
    const unsigned long long* hd = (const unsigned long long*)a.host_dn;
    int* owner = (int*)a.owner;
    unsigned char* used = (unsigned char*)a.used;
    unsigned int* clock = (unsigned int*)a.clock;
    unsigned int* stats = (unsigned int*)a.stats;
    unsigned long long* eg = (unsigned long long*)a.eff_gu;
    unsigned long long* ed = (unsigned long long*)a.eff_dn;
    unsigned long long* csg = (unsigned long long*)a.cp_src_gu;
    unsigned long long* csd = (unsigned long long*)a.cp_src_dn;
    unsigned long long* cdst = (unsigned long long*)a.cp_dst;
    unsigned int clk = clock[0];
    if (clk >= a.slots) clk %= a.slots;
    if ((a._pad & 1u) != 0u) {
        for (unsigned int p = 0; p < a.pairs; ++p) {
            cdst[p] = 0ull;
            unsigned int e = idx[p];
            if (e >= a.experts) continue;
            unsigned long long g = tg[e];
            if ((g & 1ull) == 0ull) {
                unsigned int s = (unsigned int)((g - a.slot_base) / a.slot_bytes);
                unsigned char c = used[s] & 0x7Fu;
                if (c < 4u) used[s] = (used[s] & 0x80u) | (unsigned char)(c + 1u);
            }
        }
        unsigned int budget = a._pad2;
        for (unsigned int p = 0; p < a.pairs && budget > 0u; ++p) {
            unsigned int e = idx[p];
            if (e >= a.experts) continue;
            if ((tg[e] & 1ull) == 0ull) continue;
            unsigned int s = 0;
            bool found = false;
            for (unsigned int it = 0; it < 6u * a.slots; ++it) {
                s = clk;
                if (++clk >= a.slots) clk = 0u;
                if ((used[s] & 0x80u) != 0u) continue;
                if (owner[s] >= 0 && (used[s] & 0x7Fu) > 0u) { used[s] = (unsigned char)((used[s] & 0x7Fu) - 1u); continue; }
                found = true;
                break;
            }
            if (!found) break;
            int old = owner[s];
            if (old >= 0) {
                tg[old] = hg[old] | 1ull;
                td[old] = hd[old] | 1ull;
            }
            owner[s] = (int)e;
            used[s] = 1u;
            unsigned long long dst = a.slot_base + (unsigned long long)s * a.slot_bytes;
            tg[e] = dst;
            td[e] = dst + zc_dn_off(a);
            csg[p] = hg[e];
            csd[p] = hd[e];
            zc_cp_s(a, p, e);
            cdst[p] = dst;
            --budget;
        }
        clock[0] = clk;
        stats[2] += a.pairs;
        return;
    }

    for (unsigned int p = 0; p < a.pairs; ++p) {
        unsigned int e = idx[p];
        if (e >= a.experts) continue;
        unsigned long long g = tg[e];
        if ((g & 1ull) == 0ull) {
            unsigned int s = (unsigned int)((g - a.slot_base) / a.slot_bytes);
            unsigned char c = used[s] & 0x7Fu;
            used[s] = (unsigned char)(0x80u | (c < 4u ? (c + 1u) : 4u));
        }
    }
    unsigned int hits = 0;
    for (unsigned int p = 0; p < a.pairs; ++p) {
        cdst[p] = 0ull;
        unsigned int e = idx[p];
        if (e >= a.experts) {
            eg[p] = eg[0]; ed[p] = ed[0];
            if (a.eff_gu_s != 0ull) {
                ((unsigned long long*)a.eff_gu_s)[p] = ((unsigned long long*)a.eff_gu_s)[0];
                ((unsigned long long*)a.eff_dn_s)[p] = ((unsigned long long*)a.eff_dn_s)[0];
            }
            continue;
        }
        unsigned long long g = tg[e];
        if ((g & 1ull) == 0ull) {
            eg[p] = g;
            ed[p] = td[e];
            zc_eff_s(a, p, e, g);

            bool dup = false;
            for (unsigned int q = 0; q < p; ++q) dup |= (idx[q] == e);
            if (!dup) ++hits;
            continue;
        }

        unsigned int s = 0;
        bool found = false;
        for (unsigned int it = 0; it < 6u * a.slots; ++it) {
            s = clk;
            if (++clk >= a.slots) clk = 0u;
            if ((used[s] & 0x80u) != 0u) continue;
            if (owner[s] >= 0 && (used[s] & 0x7Fu) > 0u) { used[s] = (unsigned char)((used[s] & 0x7Fu) - 1u); continue; }
            found = true;
            break;
        }
        if (!found) {
            eg[p] = g & ~1ull;
            ed[p] = td[e] & ~1ull;
            zc_eff_s(a, p, e, 0ull);
            continue;
        }
        int old = owner[s];
        if (old >= 0) {
            tg[old] = hg[old] | 1ull;
            td[old] = hd[old] | 1ull;
        }
        owner[s] = (int)e;
        used[s] = 0x81u;
        unsigned long long dst = a.slot_base + (unsigned long long)s * a.slot_bytes;
        tg[e] = dst;
        td[e] = dst + zc_dn_off(a);
        eg[p] = dst;
        ed[p] = dst + zc_dn_off(a);
        zc_eff_s(a, p, e, dst);
        csg[p] = hg[e];
        csd[p] = hd[e];
        zc_cp_s(a, p, e);
        cdst[p] = dst;
    }

    for (unsigned int p = 0; p < a.pairs; ++p) {
        unsigned int e = idx[p];
        if (e >= a.experts) continue;
        unsigned long long g = tg[e];
        if ((g & 1ull) == 0ull) used[(g - a.slot_base) / a.slot_bytes] &= 0x7Fu;
    }
    clock[0] = clk;
    stats[0] += hits;
    stats[1] += a.pairs;
}

extern "C" __global__ void zc_lru_w(ZcArgs a) {
    __shared__ unsigned int e_sm[32];
    const unsigned int lane = threadIdx.x;
    if (blockIdx.x != 0 || lane >= 32u) return;
    const unsigned int* idx = (const unsigned int*)a.idx;
    unsigned long long* tg = (unsigned long long*)a.tab_gu;
    unsigned long long* td = (unsigned long long*)a.tab_dn;
    const unsigned long long* hg = (const unsigned long long*)a.host_gu;
    const unsigned long long* hd = (const unsigned long long*)a.host_dn;
    int* owner = (int*)a.owner;
    unsigned char* used = (unsigned char*)a.used;
    unsigned int* clock = (unsigned int*)a.clock;
    unsigned int* stats = (unsigned int*)a.stats;
    unsigned long long* eg = (unsigned long long*)a.eff_gu;
    unsigned long long* ed = (unsigned long long*)a.eff_dn;
    unsigned long long* csg = (unsigned long long*)a.cp_src_gu;
    unsigned long long* csd = (unsigned long long*)a.cp_src_dn;
    unsigned long long* cdst = (unsigned long long*)a.cp_dst;

    const bool active = lane < a.pairs;
    const unsigned int e = active ? idx[lane] : 0xffffffffu;
    const bool valid = active && e < a.experts;
    const unsigned long long g = valid ? tg[e] : 1ull;
    const bool res = valid && (g & 1ull) == 0ull;
    if (res) {
        const unsigned int s = (unsigned int)((g - a.slot_base) / a.slot_bytes);
        const unsigned char c = used[s] & 0x7Fu;
        used[s] = (unsigned char)(0x80u | (c < 4u ? (c + 1u) : 4u));
        eg[lane] = g;
        ed[lane] = td[e];
        zc_eff_s(a, lane, e, g);
    } else if (active && !valid) {
        eg[lane] = hg[0];
        ed[lane] = hd[0];
        zc_eff_s(a, lane, 0u, 0ull);
    }
    if (active) cdst[lane] = 0ull;
    const unsigned int same = __match_any_sync(0xffffffffu, e);
    const bool first = (unsigned int)(__ffs(same) - 1) == lane;
    const unsigned int hitmask = __ballot_sync(0xffffffffu, res && first);
    unsigned int mm = __ballot_sync(0xffffffffu, valid && !res);
    e_sm[lane] = e;
    __syncwarp();
    if (lane == 0u) {
        unsigned int clk = clock[0];
        if (clk >= a.slots) clk %= a.slots;
        while (mm) {
            const unsigned int p = (unsigned int)(__ffs(mm) - 1);
            mm &= mm - 1u;
            const unsigned int em = e_sm[p];
            const unsigned long long gm = tg[em];
            if ((gm & 1ull) == 0ull) {
                eg[p] = gm;
                ed[p] = td[em];
                zc_eff_s(a, p, em, gm);
                continue;
            }
            unsigned int s = 0;
            bool found = false;
            for (unsigned int it = 0; it < 6u * a.slots; ++it) {
                s = clk;
                if (++clk >= a.slots) clk = 0u;
                if ((used[s] & 0x80u) != 0u) continue;
                if (owner[s] >= 0 && (used[s] & 0x7Fu) > 0u) { used[s] = (unsigned char)((used[s] & 0x7Fu) - 1u); continue; }
                found = true;
                break;
            }
            if (!found) {
                eg[p] = gm & ~1ull;
                ed[p] = td[em] & ~1ull;
                zc_eff_s(a, p, em, 0ull);
                continue;
            }
            const int old = owner[s];
            if (old >= 0) {
                tg[old] = hg[old] | 1ull;
                td[old] = hd[old] | 1ull;
            }
            owner[s] = (int)em;
            used[s] = 0x81u;
            const unsigned long long dst = a.slot_base + (unsigned long long)s * a.slot_bytes;
            tg[em] = dst;
            td[em] = dst + zc_dn_off(a);
            eg[p] = dst;
            ed[p] = dst + zc_dn_off(a);
            zc_eff_s(a, p, em, dst);
            csg[p] = hg[em];
            csd[p] = hd[em];
            zc_cp_s(a, p, em);
            cdst[p] = dst;
        }
        clock[0] = clk;
        stats[0] += (unsigned int)__popc(hitmask);
        stats[1] += a.pairs;
    }
    __syncwarp();
    if (valid) {
        const unsigned long long g2 = tg[e];
        if ((g2 & 1ull) == 0ull) used[(g2 - a.slot_base) / a.slot_bytes] &= 0x7Fu;
    }
}

__device__ __forceinline__ void zc_copy_u4(
    uint4* __restrict__ dst,
    const uint4* __restrict__ src,
    unsigned long long n,
    unsigned long long i0,
    unsigned long long stride
) {
    const unsigned long long stride2 = stride * 2ull;
    const unsigned long long stride3 = stride * 3ull;
    const unsigned long long stride4 = stride * 4ull;
    unsigned long long i = i0;
    for (; i + stride3 < n; i += stride4) {
        const uint4 v0 = __ldcs(src + i);
        const uint4 v1 = __ldcs(src + i + stride);
        const uint4 v2 = __ldcs(src + i + stride2);
        const uint4 v3 = __ldcs(src + i + stride3);
        dst[i] = v0;
        dst[i + stride] = v1;
        dst[i + stride2] = v2;
        dst[i + stride3] = v3;
    }
    for (; i < n; i += stride) dst[i] = __ldcs(src + i);
}

extern "C" __global__ void zc_copy(ZcArgs a) {
    const unsigned int p = blockIdx.x;
    if (p >= a.pairs) return;
    const unsigned long long dst = ((const unsigned long long*)a.cp_dst)[p];
    if (dst == 0ull) return;
    const uint4* sg = (const uint4*)((const unsigned long long*)a.cp_src_gu)[p];
    const uint4* sd = (const uint4*)((const unsigned long long*)a.cp_src_dn)[p];
    uint4* dg = (uint4*)dst;
    uint4* dd = (uint4*)(dst + zc_dn_off(a));
    const unsigned long long ng = a.gu_bytes / 16ull, nd = a.dn_bytes / 16ull;
    const unsigned long long stride = (unsigned long long)gridDim.y * blockDim.x;
    const unsigned long long i0 = (unsigned long long)blockIdx.y * blockDim.x + threadIdx.x;
    zc_copy_u4(dg, sg, ng, i0, stride);
    zc_copy_u4(dd, sd, nd, i0, stride);
    if (a.cp_src_gu_s != 0ull) {
        const uint4* sgs = (const uint4*)((const unsigned long long*)a.cp_src_gu_s)[p];
        const uint4* sds = (const uint4*)((const unsigned long long*)a.cp_src_dn_s)[p];
        uint4* dgs = (uint4*)(dst + a.gu_bytes);
        uint4* dds = (uint4*)(dst + zc_dn_off(a) + a.dn_bytes);
        const unsigned long long ngs = a.gu_s_bytes / 16ull, nds = a.dn_s_bytes / 16ull;
        zc_copy_u4(dgs, sgs, ngs, i0, stride);
        zc_copy_u4(dds, sds, nds, i0, stride);
    }
}
