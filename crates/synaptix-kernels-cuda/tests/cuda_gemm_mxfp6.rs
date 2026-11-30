use std::time::Instant;

use synaptix_core::device::Device;
use synaptix_core::dtype::DType;
use synaptix_core::tensor::Tensor;

fn lcg_vec(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((s >> 33) as f32) / ((1u64 << 31) as f32);
        out.push((u * 2.0 - 1.0) * scale);
    }
    out
}

fn cos_and_rel(a: &[f32], b: &[f32]) -> (f64, f64) {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    let mut diff = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xd = x as f64;
        let yd = y as f64;
        dot += xd * yd;
        na += xd * xd;
        nb += yd * yd;
        let d = xd - yd;
        diff += d * d;
    }
    let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-12);
    let rel = diff.sqrt() / nb.sqrt().max(1e-12);
    (cos, rel)
}

fn cpu_gemm_nt(a: &[f32], b: &[f32], m: usize, n: usize, k: usize) -> Vec<f32> {
    let mut c = vec![0.0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut sum = 0.0f32;
            let ar = &a[i * k..(i + 1) * k];
            let br = &b[j * k..(j + 1) * k];
            for l in 0..k {
                sum += ar[l] * br[l];
            }
            c[i * n + j] = sum;
        }
    }
    c
}

#[test]
fn mxfp6_quant_dequant_roundtrip() {
    synaptix_kernels_cpu::ensure_registered();
    synaptix_kernels_cuda::ensure_registered();
    let dev = Device::Cuda(0);

    for dt in [DType::F16, DType::BF16] {
        let (n, k) = (256usize, 512usize);
        let data = lcg_vec(n * k, 42, 3.0);
        let t = Tensor::from_vec(data.clone(), vec![n, k], dev)
            .unwrap()
            .to_dtype(dt)
            .unwrap();
        let qw = t.quantize_to_mxfp6().unwrap();
        assert_eq!(qw.dtype(), DType::MXFP6);
        let dq = qw.dequantize(dt).unwrap();
        let got = dq
            .to_device(Device::Cpu)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let (cos, rel) = cos_and_rel(&got, &data);
        println!("mxfp6 roundtrip {dt:?}: cos={cos:.6} rel_l2={rel:.5}");
        assert!(cos > 0.996, "cos too low for {dt:?}: {cos}");
        assert!(rel < 0.09, "rel_l2 too high for {dt:?}: {rel}");
    }
}

#[test]
fn mxfp6_gemm_accuracy() {
    synaptix_kernels_cpu::ensure_registered();
    synaptix_kernels_cuda::ensure_registered();
    let dev = Device::Cuda(0);

    let shapes = [
        (128usize, 128usize, 128usize),
        (256, 256, 256),
        (1, 64, 32),
        (17, 133, 96),
        (70, 195, 160),
        (64, 384, 384),
        (192, 512, 384),
    ];

    for dt in [DType::BF16, DType::F16] {
        for &(m, n, k) in &shapes {
            let a_h = lcg_vec(m * k, 100 + m as u64, 1.0);
            let b_h = lcg_vec(n * k, 200 + n as u64, 1.0);
            let ref_c = cpu_gemm_nt(&a_h, &b_h, m, n, k);

            let a = Tensor::from_vec(a_h, vec![m, k], dev)
                .unwrap()
                .to_dtype(dt)
                .unwrap();
            let b = Tensor::from_vec(b_h, vec![n, k], dev)
                .unwrap()
                .to_dtype(dt)
                .unwrap();
            let qw = b.quantize_to_mxfp6().unwrap();

            let y = a.linear_quant(&qw).unwrap();
            let got = y
                .to_device(Device::Cpu)
                .unwrap()
                .to_dtype(DType::F32)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            let (cos, rel) = cos_and_rel(&got, &ref_c);
            println!("mxfp6 linear_quant {dt:?} {m}x{n}x{k}: cos={cos:.6} rel_l2={rel:.5}");
            assert!(cos > 0.992, "cos too low {dt:?} {m}x{n}x{k}: {cos}");
            assert!(rel < 0.13, "rel_l2 too high {dt:?} {m}x{n}x{k}: {rel}");

            let (xp, xs) = a.mxfp8_quantize_act().unwrap();
            let yp = xp.linear_quant_prequant(&xs, &qw, m, dt).unwrap();
            let got_p = yp
                .to_device(Device::Cpu)
                .unwrap()
                .to_dtype(DType::F32)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            let (cos_p, rel_p) = cos_and_rel(&got_p, &ref_c);
            if m > 4 {
                assert!(
                    (cos - cos_p).abs() < 1e-6 && (rel - rel_p).abs() < 1e-6,
                    "prequant mismatch {dt:?} {m}x{n}x{k}: ({cos},{rel}) vs ({cos_p},{rel_p})"
                );
            } else {
                assert!(cos_p > 0.992, "prequant cos too low {dt:?} {m}x{n}x{k}: {cos_p}");
            }
        }
    }
}

#[test]
fn mxfp6_gemv_a16_accuracy_and_bench() {
    synaptix_kernels_cpu::ensure_registered();
    synaptix_kernels_cuda::ensure_registered();
    let dev = Device::Cuda(0);
    let stream = synaptix_core::device::cuda::default_stream(0).unwrap();

    for dt in [DType::BF16, DType::F16] {
        for m in [1usize, 2, 3, 4] {
            let (n, k) = (256usize, 512usize);
            let a_h = lcg_vec(m * k, 11 + m as u64, 1.0);
            let b_h = lcg_vec(n * k, 22 + m as u64, 1.0);
            let ref_c = cpu_gemm_nt(&a_h, &b_h, m, n, k);
            let a = Tensor::from_vec(a_h, vec![m, k], dev).unwrap().to_dtype(dt).unwrap();
            let b = Tensor::from_vec(b_h, vec![n, k], dev).unwrap().to_dtype(dt).unwrap();
            let qw = b.quantize_to_mxfp6().unwrap();
            let y = a.linear_quant(&qw).unwrap();
            let got = y
                .to_device(Device::Cpu)
                .unwrap()
                .to_dtype(DType::F32)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            let (cos, rel) = cos_and_rel(&got, &ref_c);
            println!("gemv_mxfp6_a16 {dt:?} M={m} {n}x{k}: cos={cos:.6} rel_l2={rel:.5}");
            assert!(cos > 0.996, "gemv cos too low {dt:?} M={m}: {cos}");
            assert!(rel < 0.08, "gemv rel_l2 too high {dt:?} M={m}: {rel}");
        }
    }

    let (n, k) = (12288usize, 4096usize);
    let w = Tensor::from_vec(lcg_vec(n * k, 7, 1.0), vec![n, k], dev)
        .unwrap()
        .to_dtype(DType::F16)
        .unwrap();
    let w6 = w.quantize_to_mxfp6().unwrap();
    let w8 = w.quantize_to_mxfp8().unwrap();
    for m in [1usize, 4] {
        let x = Tensor::from_vec(lcg_vec(m * k, 9, 1.0), vec![m, k], dev)
            .unwrap()
            .to_dtype(DType::F16)
            .unwrap();
        for _ in 0..10 {
            let _ = x.linear_quant(&w6).unwrap();
            let _ = x.linear_quant(&w8).unwrap();
        }
        stream.synchronize().unwrap();
        let iters = 100;
        let t0 = Instant::now();
        for _ in 0..iters {
            let _ = x.linear_quant(&w6).unwrap();
        }
        stream.synchronize().unwrap();
        let dt6 = t0.elapsed().as_secs_f64() / iters as f64;
        let t1 = Instant::now();
        for _ in 0..iters {
            let _ = x.linear_quant(&w8).unwrap();
        }
        stream.synchronize().unwrap();
        let dt8 = t1.elapsed().as_secs_f64() / iters as f64;
        println!(
            "GEMV M={m} {n}x{k}: MXFP6 {:.3} ms | MXFP8 {:.3} ms | speedup={:.2}x",
            dt6 * 1e3,
            dt8 * 1e3,
            dt8 / dt6
        );
    }
}

#[test]
fn mxfp6_vs_mxfp8_bench() {
    synaptix_kernels_cpu::ensure_registered();
    synaptix_kernels_cuda::ensure_registered();
    let dev = Device::Cuda(0);
    let stream = synaptix_core::device::cuda::default_stream(0).unwrap();

    let shapes = [
        (4096usize, 3072usize, 3072usize),
        (4096, 12288, 3072),
        (4096, 3072, 12288),
        (16384, 3072, 3072),
    ];

    for &(m, n, k) in &shapes {
        let x = Tensor::from_vec(lcg_vec(m * k, 1, 1.0), vec![m, k], dev)
            .unwrap()
            .to_dtype(DType::BF16)
            .unwrap();
        let w = Tensor::from_vec(lcg_vec(n * k, 2, 1.0), vec![n, k], dev)
            .unwrap()
            .to_dtype(DType::BF16)
            .unwrap();
        let w6 = w.quantize_to_mxfp6().unwrap();
        let w8 = w.to_dtype(DType::F16).unwrap().quantize_to_mxfp8().unwrap();
        let (xp, xs) = x.mxfp8_quantize_act().unwrap();

        let warmup = 10;
        let iters = 50;
        for _ in 0..warmup {
            let _ = xp.linear_quant_prequant(&xs, &w6, m, DType::BF16).unwrap();
            let _ = xp.linear_quant_prequant(&xs, &w8, m, DType::BF16).unwrap();
        }
        stream.synchronize().unwrap();

        let t0 = Instant::now();
        for _ in 0..iters {
            let _ = xp.linear_quant_prequant(&xs, &w6, m, DType::BF16).unwrap();
        }
        stream.synchronize().unwrap();
        let dt6 = t0.elapsed().as_secs_f64() / iters as f64;

        let t1 = Instant::now();
        for _ in 0..iters {
            let _ = xp.linear_quant_prequant(&xs, &w8, m, DType::BF16).unwrap();
        }
        stream.synchronize().unwrap();
        let dt8 = t1.elapsed().as_secs_f64() / iters as f64;

        let flops = 2.0 * (m as f64) * (n as f64) * (k as f64);
        let tf6 = flops / dt6 / 1e12;
        let tf8 = flops / dt8 / 1e12;
        println!(
            "{m}x{n}x{k}: MXFP6 {:.3} ms ({tf6:.1} TF) | MXFP8 {:.3} ms ({tf8:.1} TF) | ratio={:.2}x",
            dt6 * 1e3,
            dt8 * 1e3,
            dt8 / dt6
        );
    }
}
