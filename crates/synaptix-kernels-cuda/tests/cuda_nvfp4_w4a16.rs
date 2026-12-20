use std::time::Instant;

use synaptix_core::device::Device;
use synaptix_core::dtype::DType;
use synaptix_core::tensor::quant::QuantWeight;
use synaptix_core::tensor::Tensor;

fn det(seed: u64, n: usize, amp: f32) -> Vec<f32> {
    let mut x = seed.wrapping_add(0x9E3779B97F4A7C15);
    (0..n)
        .map(|_| {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let v = (x >> 33) as u32 as f32 / u32::MAX as f32 * 2.0 - 1.0;
            v * amp
        })
        .collect()
}

fn make_w4a16_weight(dev: Device, seed: u64, n: usize, k: usize, global: f32) -> QuantWeight {
    let f16s: Vec<half::f16> = det(seed, n * k, 0.25)
        .into_iter()
        .map(half::f16::from_f32)
        .collect();
    let w = Tensor::from_vec(f16s, vec![n, k], dev).unwrap();
    w.quantize_to_nvfp4()
        .unwrap()
        .with_global(global)
        .with_a16(true)
}

#[test]
fn w4a16_matches_f32_dequant_all_shapes() {
    synaptix_kernels_cuda::ensure_registered();
    let dev = Device::Cuda(0);
    let shapes = [
        (256usize, 6656usize),
        (6656usize, 6656usize),
        (8192usize, 6656usize),
    ];
    let ms = [1usize, 2, 7, 8, 9, 15, 16, 17, 64, 129, 300];
    for &(n, k) in &shapes {
        for &global in &[1.0f32, 0.00123f32] {
            let qw = make_w4a16_weight(dev, 11 + n as u64, n, k, global);
            let w_f32 = qw.dequantize(DType::BF16).unwrap().to_dtype(DType::F32).unwrap();
            let w_t = w_f32.t().unwrap().contiguous().unwrap();
            for &m in &ms {
                let x = Tensor::from_vec(det(31 + m as u64, m * k, 1.5), vec![m, k], dev)
                    .unwrap()
                    .to_dtype(DType::BF16)
                    .unwrap();
                let y = x.linear_quant(&qw).unwrap();
                assert_eq!(y.dims(), &[m, n]);
                assert_eq!(y.dtype(), DType::BF16);
                let got: Vec<f32> = y.to_dtype(DType::F32).unwrap().flatten_all().unwrap().to_vec1().unwrap();
                let exp: Vec<f32> = x
                    .to_dtype(DType::F32)
                    .unwrap()
                    .matmul(&w_t)
                    .unwrap()
                    .flatten_all()
                    .unwrap()
                    .to_vec1()
                    .unwrap();
                assert!(got.iter().all(|v| v.is_finite()), "n={n} k={k} m={m} g={global}: non-finite");
                let mut num = 0.0f64;
                let mut den = 0.0f64;
                for (&a, &b) in got.iter().zip(&exp) {
                    let d = (a - b) as f64;
                    num += d * d;
                    den += (b as f64) * (b as f64);
                }
                let rel = (num / den.max(1e-30)).sqrt();
                assert!(
                    rel < 5e-3,
                    "n={n} k={k} m={m} g={global}: rel err {rel:.6} too high (got[0]={} exp[0]={})",
                    got[0],
                    exp[0]
                );
            }
        }
    }
}

#[test]
fn w4a16_vocab_shape_and_batch_consistency() {
    synaptix_kernels_cuda::ensure_registered();
    let dev = Device::Cuda(0);
    let (n, k) = (202048usize, 6656usize);
    let qw = make_w4a16_weight(dev, 77, n, k, 0.00123);
    let x16 = Tensor::from_vec(det(88, 16 * k, 1.0), vec![16, k], dev)
        .unwrap()
        .to_dtype(DType::BF16)
        .unwrap();
    let y16: Vec<f32> = x16
        .linear_quant(&qw)
        .unwrap()
        .to_dtype(DType::F32)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1()
        .unwrap();
    for r in [0usize, 7, 15] {
        let xr = x16.narrow(0, r, 1).unwrap().contiguous().unwrap();
        let y1: Vec<f32> = xr
            .linear_quant(&qw)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1()
            .unwrap();
        let row = &y16[r * n..(r + 1) * n];
        let mut num = 0.0f64;
        let mut den = 0.0f64;
        for (&a, &b) in row.iter().zip(&y1) {
            let d = (a - b) as f64;
            num += d * d;
            den += (b as f64) * (b as f64);
        }
        let rel = (num / den.max(1e-30)).sqrt();
        assert!(rel < 2e-3, "vocab row={r}: rel diff m16 vs m1 = {rel:.6}");
    }
}

#[test]
fn w4a16_grouped_matches_single() {
    synaptix_kernels_cuda::ensure_registered();
    let dev = Device::Cuda(0);
    let k = 6656usize;
    let wq = make_w4a16_weight(dev, 101, 8192, k, 0.00123);
    let wk = make_w4a16_weight(dev, 102, 256, k, 0.00234);
    let wv = make_w4a16_weight(dev, 103, 256, k, 0.00345);
    let x = Tensor::from_vec(det(104, k, 1.2), vec![1, k], dev)
        .unwrap()
        .to_dtype(DType::BF16)
        .unwrap();
    let yq = x.linear_quant(&wq).unwrap();
    let yk = x.linear_quant(&wk).unwrap();
    let yv = x.linear_quant(&wv).unwrap();

    let dummy_s = Tensor::zeros(vec![16], DType::U8, dev).unwrap();
    let (out, _) = Tensor::dec_gemv_grouped(&[&wq, &wk, &wv], &x, &dummy_s, DType::BF16, None).unwrap();
    let got: Vec<f32> = out.to_dtype(DType::F32).unwrap().flatten_all().unwrap().to_vec1().unwrap();
    let eq: Vec<f32> = yq.to_dtype(DType::F32).unwrap().flatten_all().unwrap().to_vec1().unwrap();
    let ek: Vec<f32> = yk.to_dtype(DType::F32).unwrap().flatten_all().unwrap().to_vec1().unwrap();
    let ev: Vec<f32> = yv.to_dtype(DType::F32).unwrap().flatten_all().unwrap().to_vec1().unwrap();
    assert!(got[..8192].iter().zip(&eq).all(|(a, b)| a.to_bits() == b.to_bits()), "Q grouped != single");
    assert!(got[8192..8448].iter().zip(&ek).all(|(a, b)| a.to_bits() == b.to_bits()), "K grouped != single");
    assert!(got[8448..].iter().zip(&ev).all(|(a, b)| a.to_bits() == b.to_bits()), "V grouped != single");
}

#[test]
fn w4a16_gemv_bandwidth_bench() {
    synaptix_kernels_cuda::ensure_registered();
    let dev = Device::Cuda(0);
    let sync = || synaptix_core::device::cuda::default_stream(0).unwrap().synchronize().unwrap();

    for &(name, n, k) in &[("lm_head", 202048usize, 6656usize), ("o_proj", 6656usize, 4096usize)] {
        let qw = make_w4a16_weight(dev, 200, n, k, 0.00123);
        let x = Tensor::from_vec(det(201, k, 1.0), vec![1, k], dev)
            .unwrap()
            .to_dtype(DType::BF16)
            .unwrap();
        for _ in 0..5 {
            let _ = x.linear_quant(&qw).unwrap();
        }
        sync();
        let iters = if n > 50000 { 40 } else { 200 };
        let t0 = Instant::now();
        for _ in 0..iters {
            let _ = x.linear_quant(&qw).unwrap();
        }
        sync();
        let secs = t0.elapsed().as_secs_f64() / iters as f64;
        let bytes = (n * k / 2 + n * (k / 16) + k * 2 + n * 2) as f64;
        let gbps = bytes / secs / 1e9;
        println!("w4a16_gemv {name} ({n}x{k}): {:.3} ms, {:.1} GB/s", secs * 1e3, gbps);
    }

    let k = 6656usize;
    let wq = make_w4a16_weight(dev, 210, 8192, k, 0.00123);
    let wk = make_w4a16_weight(dev, 211, 256, k, 0.00123);
    let wv = make_w4a16_weight(dev, 212, 256, k, 0.00123);
    let x = Tensor::from_vec(det(213, k, 1.0), vec![1, k], dev)
        .unwrap()
        .to_dtype(DType::BF16)
        .unwrap();
    let total_n = 8192 + 256 + 256;
    let dummy_s = Tensor::zeros(vec![16], DType::U8, dev).unwrap();
    for _ in 0..5 {
        let _ = Tensor::dec_gemv_grouped(&[&wq, &wk, &wv], &x, &dummy_s, DType::BF16, None).unwrap();
    }
    sync();
    let iters = 200;
    let t0 = Instant::now();
    for _ in 0..iters {
        let _ = Tensor::dec_gemv_grouped(&[&wq, &wk, &wv], &x, &dummy_s, DType::BF16, None).unwrap();
    }
    sync();
    let secs = t0.elapsed().as_secs_f64() / iters as f64;
    let bytes = (total_n * k / 2 + total_n * (k / 16) + k * 2 + total_n * 2) as f64;
    let gbps = bytes / secs / 1e9;
    println!("w4a16_gemv_grouped qkv ({total_n}x{k}): {:.3} ms, {:.1} GB/s", secs * 1e3, gbps);

    for &m in &[8usize, 9, 16] {
        let xm = Tensor::from_vec(det(220 + m as u64, m * k, 1.0), vec![m, k], dev)
            .unwrap()
            .to_dtype(DType::BF16)
            .unwrap();
        let single_q = xm.linear_quant(&wq).unwrap().to_dtype(DType::F32).unwrap().flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let single_k = xm.linear_quant(&wk).unwrap().to_dtype(DType::F32).unwrap().flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let single_v = xm.linear_quant(&wv).unwrap().to_dtype(DType::F32).unwrap().flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let grp = xm.linear_quant_w4a16_grouped(&[&wq, &wk, &wv]).unwrap();
        let gq = grp[0].to_dtype(DType::F32).unwrap().flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let gk = grp[1].to_dtype(DType::F32).unwrap().flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let gv = grp[2].to_dtype(DType::F32).unwrap().flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert!(gq.iter().zip(&single_q).all(|(a, b)| a.to_bits() == b.to_bits()), "m={m} Q grouped != single");
        assert!(gk.iter().zip(&single_k).all(|(a, b)| a.to_bits() == b.to_bits()), "m={m} K grouped != single");
        assert!(gv.iter().zip(&single_v).all(|(a, b)| a.to_bits() == b.to_bits()), "m={m} V grouped != single");

        for _ in 0..5 {
            let _ = xm.linear_quant_w4a16_grouped(&[&wq, &wk, &wv]).unwrap();
        }
        sync();
        let t0 = Instant::now();
        for _ in 0..200 {
            let _ = xm.linear_quant_w4a16_grouped(&[&wq, &wk, &wv]).unwrap();
        }
        sync();
        let secs = t0.elapsed().as_secs_f64() / 200.0;
        let bytes = (total_n * k / 2 + total_n * (k / 16) + m * k * 2 + m * total_n * 2) as f64;
        println!("w4a16_gemm_grouped qkv m={m} ({total_n}x{k}): {:.3} ms, {:.1} GB/s", secs * 1e3, bytes / secs / 1e9);

        let wo = make_w4a16_weight(dev, 230, 6656, 4096, 0.00123);
        let xo = Tensor::from_vec(det(231 + m as u64, m * 4096, 1.0), vec![m, 4096], dev)
            .unwrap()
            .to_dtype(DType::BF16)
            .unwrap();
        for _ in 0..5 {
            let _ = xo.linear_quant(&wo).unwrap();
        }
        sync();
        let t0 = Instant::now();
        for _ in 0..200 {
            let _ = xo.linear_quant(&wo).unwrap();
        }
        sync();
        let secs = t0.elapsed().as_secs_f64() / 200.0;
        let bytes = (6656 * 4096 / 2 + 6656 * (4096 / 16) + m * 4096 * 2 + m * 6656 * 2) as f64;
        println!("w4a16_gemm o_proj m={m} (6656x4096): {:.3} ms, {:.1} GB/s", secs * 1e3, bytes / secs / 1e9);
    }
}
