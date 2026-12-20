use std::time::Instant;

use synaptix_core::device::Device;
use synaptix_core::dtype::DType;
use synaptix_core::tensor::Tensor;

fn make_vals(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((s >> 40) as f32) / ((1u32 << 24) as f32);
        out.push((u - 0.5) * 1.4);
    }
    out
}

fn cpu_attn_bhsd(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    b: usize,
    nh: usize,
    nkv: usize,
    tq: usize,
    tkv: usize,
    d: usize,
    scale: f32,
    causal: bool,
) -> Vec<f32> {
    let mut out = vec![0.0f32; b * nh * tq * d];
    let rep = nh / nkv;
    let q_pos_base = tkv.saturating_sub(tq);
    for bi in 0..b {
        for h in 0..nh {
            let kvh = h / rep;
            for i in 0..tq {
                let q_off = ((bi * nh + h) * tq + i) * d;
                let max_j = if causal { (q_pos_base + i + 1).min(tkv) } else { tkv };
                let mut scores = vec![f32::NEG_INFINITY; tkv];
                let mut mx = f32::NEG_INFINITY;
                for j in 0..max_j {
                    let k_off = ((bi * nkv + kvh) * tkv + j) * d;
                    let mut dot = 0.0f32;
                    for c in 0..d {
                        dot += q[q_off + c] * k[k_off + c];
                    }
                    let sc = dot * scale;
                    scores[j] = sc;
                    if sc > mx {
                        mx = sc;
                    }
                }
                let mut sum = 0.0f32;
                for j in 0..max_j {
                    let p = (scores[j] - mx).exp();
                    scores[j] = p;
                    sum += p;
                }
                let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
                let o_off = q_off;
                for c in 0..d {
                    let mut acc = 0.0f32;
                    for j in 0..max_j {
                        let v_off = ((bi * nkv + kvh) * tkv + j) * d;
                        acc += scores[j] * inv * v[v_off + c];
                    }
                    out[o_off + c] = acc;
                }
            }
        }
    }
    out
}

fn check_close(got: &[f32], want: &[f32], label: &str) {
    assert_eq!(got.len(), want.len());
    let mut max_abs = 0.0f32;
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (&a, &b) in got.iter().zip(want) {
        assert!(a.is_finite(), "{label}: non-finite output");
        max_abs = max_abs.max((a - b).abs());
        dot += a as f64 * b as f64;
        na += a as f64 * a as f64;
        nb += b as f64 * b as f64;
    }
    let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-30);
    assert!(
        max_abs < 2.5e-2 && cos > 0.9998,
        "{label}: max_abs={max_abs:.5}, cos={cos:.6}"
    );
}

#[test]
fn flash_hd256_matches_cpu_ref() {
    synaptix_kernels_cpu::ensure_registered();
    synaptix_kernels_cuda::ensure_registered();
    let dev = Device::Cuda(0);
    let d = 256usize;
    let scale = 1.0 / (d as f32).sqrt();

    let cases: &[(usize, usize, usize, usize, usize, bool, DType)] = &[
        (1, 4, 4, 17, 17, false, DType::BF16),
        (1, 4, 4, 64, 64, false, DType::BF16),
        (1, 4, 4, 65, 65, true, DType::BF16),
        (1, 6, 2, 131, 195, true, DType::BF16),
        (2, 4, 4, 257, 257, false, DType::BF16),
        (1, 4, 4, 129, 129, false, DType::F16),
        (1, 6, 2, 70, 140, true, DType::F16),
    ];

    for &(b, nh, nkv, tq, tkv, causal, dt) in cases {
        let qv = make_vals(b * nh * tq * d, 11);
        let kv = make_vals(b * nkv * tkv * d, 29);
        let vv = make_vals(b * nkv * tkv * d, 47);

        let q_cpu = Tensor::from_vec(qv.clone(), (b, nh, tq, d), Device::Cpu).unwrap().to_dtype(dt).unwrap();
        let k_cpu = Tensor::from_vec(kv.clone(), (b, nkv, tkv, d), Device::Cpu).unwrap().to_dtype(dt).unwrap();
        let v_cpu = Tensor::from_vec(vv.clone(), (b, nkv, tkv, d), Device::Cpu).unwrap().to_dtype(dt).unwrap();
        let q_ref = q_cpu.to_dtype(DType::F32).unwrap().flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let k_ref = k_cpu.to_dtype(DType::F32).unwrap().flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let v_ref = v_cpu.to_dtype(DType::F32).unwrap().flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let want = cpu_attn_bhsd(&q_ref, &k_ref, &v_ref, b, nh, nkv, tq, tkv, d, scale, causal);

        let q_dev = q_cpu.to_device(dev).unwrap();
        let k_dev = k_cpu.to_device(dev).unwrap();
        let v_dev = v_cpu.to_device(dev).unwrap();
        let out_bhsd = q_dev.flash_attention(&k_dev, &v_dev, scale, causal).unwrap();
        let got_bhsd = out_bhsd.to_dtype(DType::F32).unwrap().to_device(Device::Cpu).unwrap().flatten_all().unwrap().to_vec1::<f32>().unwrap();
        check_close(&got_bhsd, &want, &format!("bhsd b={b} nh={nh} nkv={nkv} tq={tq} tkv={tkv} c={causal} {dt:?}"));

        let q_bshd = q_dev.transpose(1, 2).unwrap().contiguous().unwrap();
        let k_bshd = k_dev.transpose(1, 2).unwrap().contiguous().unwrap();
        let v_bshd = v_dev.transpose(1, 2).unwrap().contiguous().unwrap();
        let out_bshd = q_bshd.flash_attention_bshd(&k_bshd, &v_bshd, scale, causal).unwrap();
        let got_bshd = out_bshd.transpose(1, 2).unwrap().contiguous().unwrap().to_dtype(DType::F32).unwrap().to_device(Device::Cpu).unwrap().flatten_all().unwrap().to_vec1::<f32>().unwrap();
        check_close(&got_bshd, &want, &format!("bshd b={b} nh={nh} nkv={nkv} tq={tq} tkv={tkv} c={causal} {dt:?}"));

        if nh == nkv && tq == tkv && b == 1 {
            let qkv = Tensor::cat(
                &[
                    &q_bshd.reshape((1, tq, 1, nh, d)).unwrap(),
                    &k_bshd.reshape((1, tq, 1, nh, d)).unwrap(),
                    &v_bshd.reshape((1, tq, 1, nh, d)).unwrap(),
                ],
                2,
            )
            .unwrap();
            let q_s = qkv.narrow(2, 0, 1).unwrap().squeeze(2).unwrap();
            let k_s = qkv.narrow(2, 1, 1).unwrap().squeeze(2).unwrap();
            let v_s = qkv.narrow(2, 2, 1).unwrap().squeeze(2).unwrap();
            let out_s = q_s.flash_attention_bshd(&k_s, &v_s, scale, causal).unwrap();
            let got_s = out_s.transpose(1, 2).unwrap().contiguous().unwrap().to_dtype(DType::F32).unwrap().to_device(Device::Cpu).unwrap().flatten_all().unwrap().to_vec1::<f32>().unwrap();
            check_close(&got_s, &want, &format!("qkv_strided nh={nh} tq={tq} c={causal} {dt:?}"));
        }
    }
}

#[test]
fn flash_hd256_bench_1024() {
    synaptix_kernels_cuda::ensure_registered();
    let dev = Device::Cuda(0);
    let (b, s, h, d) = (1usize, 4157usize, 18usize, 256usize);
    let scale = 1.0 / (d as f32).sqrt();
    let qkv = Tensor::zeros((1, s, 3, h, d), DType::BF16, dev).unwrap();
    let q = qkv.narrow(2, 0, 1).unwrap().squeeze(2).unwrap();
    let k = qkv.narrow(2, 1, 1).unwrap().squeeze(2).unwrap();
    let v = qkv.narrow(2, 2, 1).unwrap().squeeze(2).unwrap();
    for _ in 0..3 {
        let _ = q.flash_attention_bshd(&k, &v, scale, false).unwrap();
    }
    synaptix_core::device::cuda::default_stream(0).unwrap().synchronize().unwrap();
    let iters = 20;
    let t0 = Instant::now();
    for _ in 0..iters {
        let _ = q.flash_attention_bshd(&k, &v, scale, false).unwrap();
    }
    synaptix_core::device::cuda::default_stream(0).unwrap().synchronize().unwrap();
    let ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
    let flops = 4.0 * (b * h) as f64 * (s as f64) * (s as f64) * (d as f64);
    let tflops = flops / (ms * 1e-3) / 1e12;
    println!("flash_hd256_bshd_strided S={s} H={h} D={d}: {ms:.3} ms ({tflops:.1} TFLOPS)");
}
