#include <cuda_fp16.h>
#include <cuda_bf16.h>

template <typename T>
__device__ __forceinline__ void upsample_nearest2x_impl(
    const T* __restrict__ input, T* __restrict__ output,
    int B, int C, int H, int W
) {
    int Ho = H * 2;
    int Wo = W * 2;
    long long total = (long long)B * C * Ho * Wo;
    long long step = (long long)gridDim.x * blockDim.x;
    for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total; idx += step) {
        int wo = (int)(idx % Wo);
        long long t = idx / Wo;
        int ho = (int)(t % Ho);
        t /= Ho;
        int c = (int)(t % C);
        int b = (int)(t / C);
        int hi = ho >> 1;
        int wi = wo >> 1;
        output[idx] = input[(((long long)b * C + c) * H + hi) * W + wi];
    }
}

template <typename T>
__device__ __forceinline__ void upsample_nearest2d_impl(
    const T* __restrict__ input, T* __restrict__ output,
    int B, int C, int H, int W, int sh, int sw
) {
    int Ho = H * sh;
    int Wo = W * sw;
    long long total = (long long)B * C * Ho * Wo;
    long long step = (long long)gridDim.x * blockDim.x;
    for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total; idx += step) {
        int wo = (int)(idx % Wo);
        long long t = idx / Wo;
        int ho = (int)(t % Ho);
        t /= Ho;
        int c = (int)(t % C);
        int b = (int)(t / C);
        int hi = ho / sh;
        int wi = wo / sw;
        output[idx] = input[(((long long)b * C + c) * H + hi) * W + wi];
    }
}

template <typename T>
__device__ __forceinline__ float to_f32_elem(T v);
template <> __device__ __forceinline__ float to_f32_elem<float>(float v) { return v; }
template <> __device__ __forceinline__ float to_f32_elem<__half>(__half v) { return __half2float(v); }
template <> __device__ __forceinline__ float to_f32_elem<__nv_bfloat16>(__nv_bfloat16 v) { return __bfloat162float(v); }

template <typename T>
__device__ __forceinline__ T from_f32_elem(float v);
template <> __device__ __forceinline__ float from_f32_elem<float>(float v) { return v; }
template <> __device__ __forceinline__ __half from_f32_elem<__half>(float v) { return __float2half(v); }
template <> __device__ __forceinline__ __nv_bfloat16 from_f32_elem<__nv_bfloat16>(float v) { return __float2bfloat16(v); }

template <typename T>
__device__ __forceinline__ void pixel_shuffle_crop_bias_impl(
    const T* __restrict__ input,
    const T* __restrict__ bias,
    int has_bias,
    T* __restrict__ output,
    int B, int C_out, int sh, int sw,
    int H_q, int W_q, int pad_h, int pad_w, int out_h, int out_w
) {
    long long total = (long long)B * C_out * out_h * out_w;
    long long step = (long long)gridDim.x * blockDim.x;
    int C_packed = C_out * sh * sw;
    for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total; idx += step) {
        int ow = (int)(idx % out_w);
        long long t = idx / out_w;
        int oh = (int)(t % out_h);
        t /= out_h;
        int c = (int)(t % C_out);
        int b = (int)(t / C_out);
        int fh = oh + pad_h;
        int fw = ow + pad_w;
        int hq = fh / sh;
        int rh = fh % sh;
        int wq = fw / sw;
        int rw = fw % sw;
        int oc = (c * sh + rh) * sw + rw;
        T v = input[(((long long)b * C_packed + oc) * H_q + hq) * W_q + wq];
        if (has_bias) {
            v = from_f32_elem<T>(to_f32_elem<T>(v) + to_f32_elem<T>(bias[c]));
        }
        output[idx] = v;
    }
}

template <typename T>
__device__ __forceinline__ void upsample_nearest2x_nhwc_impl(
    const T* __restrict__ input, T* __restrict__ output,
    int B, int H, int W, int C
) {
    constexpr int VEC = 16 / (int)sizeof(T);
    int Ho = H * 2;
    int Wo = W * 2;
    if ((C % VEC) == 0 && (((unsigned long long)input & 15ULL) == 0) && (((unsigned long long)output & 15ULL) == 0)) {
        int Cv = C / VEC;
        long long total = (long long)B * Ho * Wo * Cv;
        long long step = (long long)gridDim.x * blockDim.x;
        const uint4* in4 = reinterpret_cast<const uint4*>(input);
        uint4* out4 = reinterpret_cast<uint4*>(output);
        for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
             idx < total; idx += step) {
            int cv = (int)(idx % Cv);
            long long t = idx / Cv;
            int wo = (int)(t % Wo);
            t /= Wo;
            int ho = (int)(t % Ho);
            int b = (int)(t / Ho);
            int hi = ho >> 1;
            int wi = wo >> 1;
            out4[idx] = in4[(((long long)b * H + hi) * W + wi) * Cv + cv];
        }
    } else {
        long long total = (long long)B * Ho * Wo * C;
        long long step = (long long)gridDim.x * blockDim.x;
        for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
             idx < total; idx += step) {
            int c = (int)(idx % C);
            long long t = idx / C;
            int wo = (int)(t % Wo);
            t /= Wo;
            int ho = (int)(t % Ho);
            int b = (int)(t / Ho);
            int hi = ho >> 1;
            int wi = wo >> 1;
            output[idx] = input[(((long long)b * H + hi) * W + wi) * C + c];
        }
    }
}

extern "C" __global__ void upsample_nearest2x_f32(
    const float* input, float* output, int B, int C, int H, int W
) { upsample_nearest2x_impl<float>(input, output, B, C, H, W); }

extern "C" __global__ void upsample_nearest2x_f16(
    const __half* input, __half* output, int B, int C, int H, int W
) { upsample_nearest2x_impl<__half>(input, output, B, C, H, W); }

extern "C" __global__ void upsample_nearest2x_bf16(
    const __nv_bfloat16* input, __nv_bfloat16* output, int B, int C, int H, int W
) { upsample_nearest2x_impl<__nv_bfloat16>(input, output, B, C, H, W); }

extern "C" __global__ void upsample_nearest2x_nhwc_f32(
    const float* input, float* output, int B, int H, int W, int C
) { upsample_nearest2x_nhwc_impl<float>(input, output, B, H, W, C); }

extern "C" __global__ void upsample_nearest2x_nhwc_f16(
    const __half* input, __half* output, int B, int H, int W, int C
) { upsample_nearest2x_nhwc_impl<__half>(input, output, B, H, W, C); }

extern "C" __global__ void upsample_nearest2x_nhwc_bf16(
    const __nv_bfloat16* input, __nv_bfloat16* output, int B, int H, int W, int C
) { upsample_nearest2x_nhwc_impl<__nv_bfloat16>(input, output, B, H, W, C); }

extern "C" __global__ void upsample_nearest2d_f32(
    const float* input, float* output, int B, int C, int H, int W, int sh, int sw
) { upsample_nearest2d_impl<float>(input, output, B, C, H, W, sh, sw); }

extern "C" __global__ void upsample_nearest2d_f16(
    const __half* input, __half* output, int B, int C, int H, int W, int sh, int sw
) { upsample_nearest2d_impl<__half>(input, output, B, C, H, W, sh, sw); }

extern "C" __global__ void upsample_nearest2d_bf16(
    const __nv_bfloat16* input, __nv_bfloat16* output, int B, int C, int H, int W, int sh, int sw
) { upsample_nearest2d_impl<__nv_bfloat16>(input, output, B, C, H, W, sh, sw); }

extern "C" __global__ void pixel_shuffle_crop_bias_f32(
    const float* input, const float* bias, int has_bias, float* output,
    int B, int C_out, int sh, int sw, int H_q, int W_q, int pad_h, int pad_w, int out_h, int out_w
) { pixel_shuffle_crop_bias_impl<float>(input, bias, has_bias, output, B, C_out, sh, sw, H_q, W_q, pad_h, pad_w, out_h, out_w); }

extern "C" __global__ void pixel_shuffle_crop_bias_f16(
    const __half* input, const __half* bias, int has_bias, __half* output,
    int B, int C_out, int sh, int sw, int H_q, int W_q, int pad_h, int pad_w, int out_h, int out_w
) { pixel_shuffle_crop_bias_impl<__half>(input, bias, has_bias, output, B, C_out, sh, sw, H_q, W_q, pad_h, pad_w, out_h, out_w); }

extern "C" __global__ void pixel_shuffle_crop_bias_bf16(
    const __nv_bfloat16* input, const __nv_bfloat16* bias, int has_bias, __nv_bfloat16* output,
    int B, int C_out, int sh, int sw, int H_q, int W_q, int pad_h, int pad_w, int out_h, int out_w
) { pixel_shuffle_crop_bias_impl<__nv_bfloat16>(input, bias, has_bias, output, B, C_out, sh, sw, H_q, W_q, pad_h, pad_w, out_h, out_w); }
