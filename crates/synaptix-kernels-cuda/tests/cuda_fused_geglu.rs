
use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaSlice, CudaStream};
use half::f16;

use synaptix_kernels_cuda::ops::gemm::nvfp4::gemv::{
    nvfp4_mma_gemv_shuf_f16, nvfp4_w_repack, Nvfp4MmaGemvShufKernels,
};
use synaptix_kernels_cuda::ops::quant::mxfp8::{
    nvfp4_scale_buffer_size, quantize_f16_to_nvfp4, Nvfp4QuantKernels,
};
use synaptix_kernels_cuda::ops::elementwise::activations::geglu::{nvfp4_geglu_shuf_f16, Nvfp4GegluShufKernels};

fn setup() -> Option<(Arc<CudaContext>, Arc<CudaStream>)> {
    let ctx = synaptix_core::device::cuda::get(0).ok()?;
    let stream = synaptix_core::device::cuda::default_stream(0).ok()?;
    Some((ctx, stream))
}

fn det_f16(seed: u64, n: usize, scale: f32) -> Vec<f16> {
    let mut x = seed.wrapping_add(0x9E3779B97F4A7C15);
    (0..n)
        .map(|_| {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = (x >> 33) as u32;
            let f = (u as f32 / u32::MAX as f32) * 2.0 - 1.0;
            f16::from_f32(f * scale)
        })
        .collect()
}

fn cos_sim(a: &[f32], b: &[f32]) -> f32 {
    let mut dot = 0.0_f64;
    let mut na = 0.0_f64;
    let mut nb = 0.0_f64;
    for i in 0..a.len() {
        dot += a[i] as f64 * b[i] as f64;
        na += a[i] as f64 * a[i] as f64;
        nb += b[i] as f64 * b[i] as f64;
    }
    (dot / (na.sqrt() * nb.sqrt() + 1e-12)) as f32
}

fn gelu_tanh(v: f32) -> f32 {
    const C0: f32 = 0.7978845608028654;
    const C1: f32 = 0.044715;
    let v3 = v * v * v;
    0.5 * v * (1.0 + (C0 * (v + C1 * v3)).tanh())
}

fn run(
    ctx: &Arc<CudaContext>,
    stream: &Arc<CudaStream>,
    n: u32,
    k: u32,
    name: &str,
    cos_floor: f32,
) {
    let q = Nvfp4QuantKernels::for_context(ctx).expect("quant");
    let mma = Nvfp4MmaGemvShufKernels::for_context(ctx).expect("mma");
    let glu = Nvfp4GegluShufKernels::for_context(ctx).expect("geglu");

    let w_g_h = det_f16(0x81, (n * k) as usize, 0.3);
    let w_u_h = det_f16(0x82, (n * k) as usize, 0.3);
    let x_h = det_f16(0x83, k as usize, 0.3);

    let dev_w_g: CudaSlice<f16> = stream.clone_htod(&w_g_h).unwrap();
    let dev_w_u: CudaSlice<f16> = stream.clone_htod(&w_u_h).unwrap();
    let dev_x: CudaSlice<f16> = stream.clone_htod(&x_h).unwrap();

    let sf_w = nvfp4_scale_buffer_size(n as usize, k as usize);
    let sf_x = nvfp4_scale_buffer_size(1, k as usize);

    let mut w_g_p: CudaSlice<u8> = stream.alloc_zeros((n * k / 2) as usize).unwrap();
    let mut w_g_s: CudaSlice<u8> = stream.alloc_zeros(sf_w).unwrap();
    let mut w_u_p: CudaSlice<u8> = stream.alloc_zeros((n * k / 2) as usize).unwrap();
    let mut w_u_s: CudaSlice<u8> = stream.alloc_zeros(sf_w).unwrap();
    let mut x_p: CudaSlice<u8> = stream.alloc_zeros((k / 2) as usize).unwrap();
    let mut x_s: CudaSlice<u8> = stream.alloc_zeros(sf_x).unwrap();

    quantize_f16_to_nvfp4(&q, stream, &dev_w_g, &mut w_g_p, &mut w_g_s, n, k).unwrap();
    quantize_f16_to_nvfp4(&q, stream, &dev_w_u, &mut w_u_p, &mut w_u_s, n, k).unwrap();
    quantize_f16_to_nvfp4(&q, stream, &dev_x, &mut x_p, &mut x_s, 1, k).unwrap();

    let mut w_g_sh: CudaSlice<u8> = stream.alloc_zeros((n * k / 2) as usize).unwrap();
    let mut w_u_sh: CudaSlice<u8> = stream.alloc_zeros((n * k / 2) as usize).unwrap();
    nvfp4_w_repack(&mma, stream, &w_g_p, &mut w_g_sh, n, k).unwrap();
    nvfp4_w_repack(&mma, stream, &w_u_p, &mut w_u_sh, n, k).unwrap();

    let mut out: CudaSlice<f16> = stream.alloc_zeros(n as usize).unwrap();
    nvfp4_geglu_shuf_f16(
        &glu, stream, &w_g_sh, &w_g_s, &w_u_sh, &w_u_s, &x_p, &x_s, &mut out, n, k,
    )
    .expect("fused geglu");

    let mut g_only: CudaSlice<f16> = stream.alloc_zeros(n as usize).unwrap();
    let mut u_only: CudaSlice<f16> = stream.alloc_zeros(n as usize).unwrap();
    nvfp4_mma_gemv_shuf_f16(&mma, stream, &w_g_sh, &w_g_s, &x_p, &x_s, &mut g_only, n, k).unwrap();
    nvfp4_mma_gemv_shuf_f16(&mma, stream, &w_u_sh, &w_u_s, &x_p, &x_s, &mut u_only, n, k).unwrap();

    stream.synchronize().unwrap();

    let out_h: Vec<f16> = stream.clone_dtoh(&out).unwrap();
    let g_h: Vec<f16> = stream.clone_dtoh(&g_only).unwrap();
    let u_h: Vec<f16> = stream.clone_dtoh(&u_only).unwrap();

    let out_f32: Vec<f32> = out_h.iter().map(|v| v.to_f32()).collect();
    let ref_f32: Vec<f32> = (0..n as usize)
        .map(|i| gelu_tanh(g_h[i].to_f32()) * u_h[i].to_f32())
        .collect();

    let cos = cos_sim(&out_f32, &ref_f32);
    let mut max_abs = 0.0_f32;
    let mut max_ref_abs = 0.0_f32;
    for i in 0..n as usize {
        let d = (out_f32[i] - ref_f32[i]).abs();
        if d > max_abs {
            max_abs = d;
        }
        let r = ref_f32[i].abs();
        if r > max_ref_abs {
            max_ref_abs = r;
        }
    }
    let rel = max_abs / max_ref_abs.max(1e-6);
    eprintln!("[geglu {name} N={n} K={k}] cos={cos:.6} max_abs={max_abs:.4} (rel={rel:.4})");
    assert!(cos >= cos_floor, "{name}: cos={cos} < {cos_floor}");
    assert!(rel <= 0.01, "{name}: rel_max_abs={rel} > 0.01");
}

#[test]
fn geglu_w4_small() {
    if !synaptix_kernels_cuda::caps::DeviceCaps::for_ordinal(0).map(|c| c.fp4_mma()).unwrap_or(false) {
        eprintln!("пропуск: нужен FP4/MXFP8 block-scale MMA (sm_120a)");
        return;
    }
    let Some((ctx, stream)) = setup() else { return };
    run(&ctx, &stream, 256, 128, "small", 0.99);
}

#[test]
fn geglu_w8_gemma_ish() {
    if !synaptix_kernels_cuda::caps::DeviceCaps::for_ordinal(0).map(|c| c.fp4_mma()).unwrap_or(false) {
        eprintln!("пропуск: нужен FP4/MXFP8 block-scale MMA (sm_120a)");
        return;
    }
    let Some((ctx, stream)) = setup() else { return };
    run(&ctx, &stream, 6144, 2048, "gemma", 0.99);
}

#[test]
fn geglu_w8_large() {
    if !synaptix_kernels_cuda::caps::DeviceCaps::for_ordinal(0).map(|c| c.fp4_mma()).unwrap_or(false) {
        eprintln!("пропуск: нужен FP4/MXFP8 block-scale MMA (sm_120a)");
        return;
    }
    let Some((ctx, stream)) = setup() else { return };
    run(&ctx, &stream, 27648, 5120, "large", 0.99);
}
