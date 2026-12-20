use std::time::Instant;

use synaptix_core::device::Device;
use synaptix_core::dtype::DType;
use synaptix_core::tensor::Tensor;
use synaptix_ops::conv::conv2d;
use synaptix_ops::norm::{group_norm, group_norm_nhwc, group_norm_silu};

fn make_vals(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((s >> 40) as f32) / ((1u32 << 24) as f32);
        out.push((u - 0.5) * 2.0 * scale);
    }
    out
}

fn to_f32(t: &Tensor) -> Vec<f32> {
    t.to_device(Device::Cpu).unwrap().flatten_all().unwrap().to_vec1::<f32>().unwrap()
}

fn psnr_db(got: &[f32], want: &[f32]) -> f64 {
    assert_eq!(got.len(), want.len());
    let mut mse = 0.0f64;
    let mut peak = 0.0f64;
    for (&a, &b) in got.iter().zip(want) {
        assert!(a.is_finite());
        let d = (a - b) as f64;
        mse += d * d;
        peak = peak.max((b as f64).abs());
    }
    mse /= got.len() as f64;
    if mse == 0.0 {
        return 120.0;
    }
    10.0 * ((peak * peak) / mse).log10()
}

#[test]
fn implicit_conv_f32_matches_nchw_high_psnr() {
    synaptix_kernels_cpu::ensure_registered();
    synaptix_kernels_cuda::ensure_registered();
    let dev = Device::Cuda(0);

    let cases: &[(usize, usize, usize, usize, usize, usize, usize, usize, usize, bool)] = &[
        (1, 32, 32, 64, 64, 1, 1, 1, 0, false),
        (1, 32, 512, 64, 64, 3, 3, 1, 1, false),
        (1, 512, 512, 64, 64, 3, 3, 1, 1, true),
        (1, 512, 256, 64, 64, 1, 1, 1, 0, false),
        (1, 256, 256, 128, 128, 3, 3, 1, 1, true),
        (1, 128, 128, 129, 129, 3, 3, 2, 1, false),
    ];

    for &(b, cin, cout, h, w, kh, kw, stride, pad, with_res) in cases {
        let oh = (h + 2 * pad - kh) / stride + 1;
        let ow = (w + 2 * pad - kw) / stride + 1;
        let x_nchw = Tensor::from_vec(make_vals(b * cin * h * w, 1, 1.0), (b, cin, h, w), dev).unwrap();
        let w_oihw = Tensor::from_vec(make_vals(cout * cin * kh * kw, 2, 0.05), (cout, cin, kh, kw), dev).unwrap();
        let bias = Tensor::from_vec(make_vals(cout, 3, 0.2), (cout,), dev).unwrap();
        let res_nchw = if with_res {
            Some(Tensor::from_vec(make_vals(b * cout * oh * ow, 4, 0.5), (b, cout, oh, ow), dev).unwrap())
        } else {
            None
        };

        let mut want = conv2d(&x_nchw, &w_oihw, Some(&bias), (stride, stride), (pad, pad), (1, 1)).unwrap();
        if let Some(r) = &res_nchw {
            want = want.add(r).unwrap();
        }
        let x_nhwc = x_nchw.nchw_to_nhwc().unwrap();
        let res_nhwc = res_nchw.as_ref().map(|r| r.nchw_to_nhwc().unwrap());
        let got_nhwc = x_nhwc
            .conv2d_nhwc_io(&w_oihw, Some(&bias), res_nhwc.as_ref(), None, (stride, stride), (pad, pad), oh, ow)
            .unwrap();
        let got_nchw = got_nhwc.nhwc_to_nchw().unwrap();
        let psnr = psnr_db(&to_f32(&got_nchw), &to_f32(&want));
        assert!(psnr > 55.0, "conv_f32 b={b} {cin}->{cout} {h}x{w} k={kh} s={stride}: psnr={psnr:.2} dB");
    }

    let x_nhwc = Tensor::zeros((1, 512, 512, 256), DType::F32, dev).unwrap();
    let w_oihw = Tensor::zeros((256, 256, 3, 3), DType::F32, dev).unwrap();
    for _ in 0..2 {
        let _ = x_nhwc.conv2d_nhwc_io(&w_oihw, None, None, None, (1, 1), (1, 1), 512, 512).unwrap();
    }
    synaptix_core::device::cuda::default_stream(0).unwrap().synchronize().unwrap();
    let t0 = Instant::now();
    for _ in 0..10 {
        let _ = x_nhwc.conv2d_nhwc_io(&w_oihw, None, None, None, (1, 1), (1, 1), 512, 512).unwrap();
    }
    synaptix_core::device::cuda::default_stream(0).unwrap().synchronize().unwrap();
    let ms = t0.elapsed().as_secs_f64() * 100.0;
    let flops = 2.0 * 512.0 * 512.0 * 256.0 * 256.0 * 9.0;
    let tflops = flops / (ms * 1e-3) / 1e12;
    println!("implicit_conv_f32 512x512 C=256 k=3: {ms:.2} ms ({tflops:.1} TFLOPS)");
}

#[test]
fn group_norm_nhwc_f32_and_upsample_nhwc_match_ref() {
    synaptix_kernels_cpu::ensure_registered();
    synaptix_kernels_cuda::ensure_registered();
    let dev = Device::Cuda(0);

    for &(c, h, w, silu) in &[(128usize, 256usize, 256usize, false), (256, 128, 128, true), (512, 64, 64, true)] {
        let x_nchw = Tensor::from_vec(make_vals(c * h * w, 7, 2.0), (1, c, h, w), dev).unwrap();
        let gw = Tensor::from_vec(make_vals(c, 8, 1.0), (c,), dev).unwrap();
        let gb = Tensor::from_vec(make_vals(c, 9, 0.5), (c,), dev).unwrap();
        let want = if silu {
            group_norm_silu(&x_nchw, Some(&gw), Some(&gb), 32, 1e-6).unwrap()
        } else {
            group_norm(&x_nchw, Some(&gw), Some(&gb), 32, 1e-6).unwrap()
        };
        let got = group_norm_nhwc(&x_nchw.nchw_to_nhwc().unwrap(), Some(&gw), Some(&gb), 32, 1e-6, silu)
            .unwrap()
            .nhwc_to_nchw()
            .unwrap();
        let gv = to_f32(&got);
        let wv = to_f32(&want);
        let max_abs = gv.iter().zip(&wv).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_abs < 1e-4, "gn_nhwc_f32 c={c} silu={silu}: max_abs={max_abs}");
    }

    for dt in [DType::F32, DType::BF16, DType::F16] {
        let x_nchw = Tensor::from_vec(make_vals(128 * 33 * 29, 11, 1.5), (1, 128, 33, 29), Device::Cpu)
            .unwrap()
            .to_dtype(dt)
            .unwrap()
            .to_device(dev)
            .unwrap();
        let want = x_nchw.upsample_nearest2x().unwrap().nchw_to_nhwc().unwrap();
        let got = x_nchw.nchw_to_nhwc().unwrap().upsample_nearest2x_nhwc().unwrap();
        assert_eq!(to_f32(&got.to_dtype(DType::F32).unwrap()), to_f32(&want.to_dtype(DType::F32).unwrap()), "upsample_nhwc {dt:?}");
    }
}
