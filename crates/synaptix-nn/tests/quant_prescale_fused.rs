use synaptix_core::device::Device;
use synaptix_core::dtype::DType;
use synaptix_core::tensor::Tensor;
use synaptix_nn::module::Module;
use synaptix_nn::quant_linear::QuantLinear;

fn det(seed: u64, n: usize, amp: f32) -> Vec<f32> {
    let mut x = seed.wrapping_add(0x9E3779B97F4A7C15);
    (0..n)
        .map(|i| {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let v = (x >> 33) as u32 as f32 / u32::MAX as f32 * 2.0 - 1.0;
            if i % 997 == 0 { v * amp * 1000.0 } else { v * amp }
        })
        .collect()
}

fn make_nvfp4_ql(dev: Device, seed: u64, n: usize, k: usize, global: f32) -> QuantLinear {
    let w = Tensor::from_vec(det(seed, n * k, 0.05), vec![n, k], dev)
        .unwrap()
        .to_dtype(DType::BF16)
        .unwrap();
    let ql = QuantLinear::build(w, None, DType::NVFP4, DType::BF16).unwrap();
    let QuantLinear::Quant { w: qw, .. } = ql else { panic!("expected quant") };
    QuantLinear::Quant { w: qw.with_global(global), bias: None }
}

#[test]
fn prescale_fused_per_row_and_global() {
    synaptix_kernels_cuda::ensure_registered();
    let dev = Device::Cuda(0);
    let (k, n) = (1024usize, 512usize);
    for global in [1.0f32, 0.00123f32] {
        let ql = make_nvfp4_ql(dev, 1, n, k, global);
        let QuantLinear::Quant { w: qw, .. } = &ql else { panic!("expected quant") };
        let w_f32 = qw.dequantize(DType::BF16).unwrap().to_dtype(DType::F32).unwrap();
        let w_t = w_f32.t().unwrap().contiguous().unwrap();
        for m in [1usize, 8, 9, 15, 16, 17, 300] {
            let mut x_host = det(2 + m as u64, m * k, 3.0);
            for r in 0..m {
                let row_gain = match r % 4 {
                    0 => 0.05f32,
                    1 => 1.0,
                    2 => 25.0,
                    _ => 500.0,
                };
                for c in 0..k {
                    x_host[r * k + c] *= row_gain;
                }
            }
            let x = Tensor::from_vec(x_host, vec![m, k], dev)
                .unwrap()
                .to_dtype(DType::BF16)
                .unwrap();
            let (p, sc, row_scale) = x.nvfp4_prescale_quant(2688.0).unwrap();
            assert_eq!(row_scale.dims(), &[m]);
            assert_eq!(row_scale.dtype(), DType::F32);
            let y_direct = p
                .linear_quant_prequant_scaled(&sc, Some(&row_scale), qw, m, DType::BF16)
                .unwrap();
            let y = ql.forward(&x).unwrap();
            let a: Vec<f32> = y.to_dtype(DType::F32).unwrap().flatten_all().unwrap().to_vec1().unwrap();
            let b: Vec<f32> = y_direct.to_dtype(DType::F32).unwrap().flatten_all().unwrap().to_vec1().unwrap();
            assert_eq!(a.len(), m * n);
            assert!(
                a.iter().zip(&b).all(|(u, v)| u.to_bits() == v.to_bits()),
                "m={m} global={global}: forward != prequant_scaled"
            );

            let y_ref: Vec<f32> = x
                .to_dtype(DType::F32)
                .unwrap()
                .matmul(&w_t)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1()
                .unwrap();
            let mut num = 0.0f64;
            let mut den = 0.0f64;
            for (&got, &exp) in a.iter().zip(&y_ref) {
                let d = (got - exp) as f64;
                num += d * d;
                den += (exp as f64) * (exp as f64);
            }
            let rel = (num / den.max(1e-30)).sqrt();
            assert!(rel < 0.12, "m={m} global={global}: rel err {rel:.4} too high");
        }
    }
}

#[test]
fn prescale_batch_invariance() {
    synaptix_kernels_cuda::ensure_registered();
    let dev = Device::Cuda(0);
    let (k, n) = (1024usize, 4096usize);
    for global in [1.0f32, 0.00123f32] {
        let ql = make_nvfp4_ql(dev, 7, n, k, global);
        let mut x_host = det(99, 16 * k, 2.0);
        for r in 0..16 {
            let gain = if r == 7 { 1000.0f32 } else { 0.1 * (r + 1) as f32 };
            for c in 0..k {
                x_host[r * k + c] *= gain;
            }
        }
        let x16 = Tensor::from_vec(x_host, vec![16, k], dev)
            .unwrap()
            .to_dtype(DType::BF16)
            .unwrap();
        let y16 = ql.forward(&x16).unwrap();
        let y16_f32: Vec<f32> = y16.to_dtype(DType::F32).unwrap().flatten_all().unwrap().to_vec1().unwrap();
        for r in [0usize, 1, 7, 8, 9, 14, 15] {
            let xr = x16.narrow(0, r, 1).unwrap().contiguous().unwrap();
            let y1 = ql.forward(&xr).unwrap();
            let y1_f32: Vec<f32> = y1.to_dtype(DType::F32).unwrap().flatten_all().unwrap().to_vec1().unwrap();
            let row = &y16_f32[r * n..(r + 1) * n];
            let diff = row.iter().zip(&y1_f32).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            assert_eq!(diff, 0, "global={global} row={r}: {diff} elems differ between m=16 and m=1");
        }
    }
}

#[test]
fn forward_many_bitexact() {
    synaptix_kernels_cuda::ensure_registered();
    let dev = Device::Cuda(0);
    for q in [DType::NVFP4, DType::MXFP8] {
        let (m, k) = (300usize, 1024usize);
        let ls: Vec<QuantLinear> = (0..3)
            .map(|i| {
                let w = Tensor::from_vec(det(10 + i, 512 * k, 0.05), vec![512, k], dev)
                    .unwrap()
                    .to_dtype(DType::BF16)
                    .unwrap();
                let b = Tensor::from_vec(det(20 + i, 512, 0.1), vec![512], dev)
                    .unwrap()
                    .to_dtype(DType::BF16)
                    .unwrap();
                let ql = QuantLinear::build(w, Some(b), q, DType::BF16).unwrap();
                if q == DType::NVFP4 {
                    let QuantLinear::Quant { w: qw, bias } = ql else { unreachable!() };
                    QuantLinear::Quant { w: qw.with_global(0.00123 * (i as f32 + 1.0)), bias }
                } else {
                    ql
                }
            })
            .collect();
        let x = Tensor::from_vec(det(3, m * k, 5.0), vec![1, m, k], dev)
            .unwrap()
            .to_dtype(DType::BF16)
            .unwrap();
        let refs: Vec<&QuantLinear> = ls.iter().collect();
        let many = QuantLinear::forward_many(&x, &refs).unwrap();
        for (l, y) in ls.iter().zip(&many) {
            let r = l.forward(&x).unwrap();
            assert_eq!(r.dims(), y.dims());
            let a: Vec<f32> = y.to_dtype(DType::F32).unwrap().flatten_all().unwrap().to_vec1().unwrap();
            let b: Vec<f32> = r.to_dtype(DType::F32).unwrap().flatten_all().unwrap().to_vec1().unwrap();
            assert!(a.iter().zip(&b).all(|(p, q)| p.to_bits() == q.to_bits()), "{q:?}: forward_many != forward");
        }
    }
}
