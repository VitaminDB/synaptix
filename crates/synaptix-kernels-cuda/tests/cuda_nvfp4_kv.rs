use synaptix_core::device::Device;
use synaptix_core::dtype::DType;
use synaptix_core::tensor::Tensor;

fn init() -> Device {
    synaptix_kernels_cpu::ensure_registered();
    synaptix_kernels_cuda::ensure_registered();
    Device::Cuda(0)
}

fn pseudo(n: usize, seed: u64) -> Vec<f32> {
    let mut x = seed;
    (0..n)
        .map(|_| {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let f = ((x >> 40) as f32) / ((1u32 << 24) as f32);
            (f * 2.0 - 1.0) * 1.5
        })
        .collect()
}

fn to_f32_vec(t: &Tensor) -> Vec<f32> {
    t.to_device(Device::Cpu)
        .unwrap()
        .to_dtype(DType::F32)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap()
}

fn compare(a: &[f32], b: &[f32]) -> (f32, f64) {
    assert_eq!(a.len(), b.len());
    let mut max_abs = 0.0f32;
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        assert!(x.is_finite() && y.is_finite());
        max_abs = max_abs.max((x - y).abs());
        dot += (x as f64) * (y as f64);
        na += (x as f64) * (x as f64);
        nb += (y as f64) * (y as f64);
    }
    let cos = if na > 0.0 && nb > 0.0 {
        dot / (na.sqrt() * nb.sqrt())
    } else {
        1.0
    };
    (max_abs, cos)
}

#[test]
fn nvfp4_kv_prefill_matches_cpu_ref() {
    let dev = init();
    let (b, nh, nkv, hd) = (1usize, 32usize, 2usize, 128usize);
    let scale = 3.87f32 / (hd as f32).sqrt();
    let cap = 320usize;

    let mut k_gpu = Tensor::zeros(vec![b, nkv, cap, hd / 2], DType::U8, dev).unwrap();
    let mut v_gpu = Tensor::zeros(vec![b, nkv, cap, hd / 2], DType::U8, dev).unwrap();
    let mut ks_gpu = Tensor::zeros(vec![b, nkv, cap, hd / 16], DType::U8, dev).unwrap();
    let mut vs_gpu = Tensor::zeros(vec![b, nkv, cap, hd / 16], DType::U8, dev).unwrap();

    let mut k_cpu = Tensor::zeros(vec![b, nkv, cap, hd / 2], DType::U8, Device::Cpu).unwrap();
    let mut v_cpu = Tensor::zeros(vec![b, nkv, cap, hd / 2], DType::U8, Device::Cpu).unwrap();
    let mut ks_cpu = Tensor::zeros(vec![b, nkv, cap, hd / 16], DType::U8, Device::Cpu).unwrap();
    let mut vs_cpu = Tensor::zeros(vec![b, nkv, cap, hd / 16], DType::U8, Device::Cpu).unwrap();

    let mut pos = 0usize;
    for (idx, &s) in [1usize, 8, 16, 65, 192].iter().enumerate() {
        let q_cpu = Tensor::from_vec(pseudo(b * nh * s * hd, 100 + idx as u64), vec![b, nh, s, hd], Device::Cpu)
            .unwrap()
            .to_dtype(DType::BF16)
            .unwrap();
        let kn_cpu = Tensor::from_vec(pseudo(b * nkv * s * hd, 200 + idx as u64), vec![b, nkv, s, hd], Device::Cpu)
            .unwrap()
            .to_dtype(DType::BF16)
            .unwrap();
        let vn_cpu = Tensor::from_vec(pseudo(b * nkv * s * hd, 300 + idx as u64), vec![b, nkv, s, hd], Device::Cpu)
            .unwrap()
            .to_dtype(DType::BF16)
            .unwrap();

        let q_gpu = q_cpu.to_device(dev).unwrap();
        let kn_gpu = kn_cpu.to_device(dev).unwrap();
        let vn_gpu = vn_cpu.to_device(dev).unwrap();

        k_cpu.kv_append_quant_nvfp4_inplace(&mut ks_cpu, &kn_cpu, pos).unwrap();
        v_cpu.kv_append_quant_nvfp4_inplace(&mut vs_cpu, &vn_cpu, pos).unwrap();
        k_gpu.kv_append_quant_nvfp4_inplace(&mut ks_gpu, &kn_gpu, pos).unwrap();
        v_gpu.kv_append_quant_nvfp4_inplace(&mut vs_gpu, &vn_gpu, pos).unwrap();

        pos += s;
        let k_gpu_h = k_gpu.to_device(Device::Cpu).unwrap().narrow(2, 0, pos).unwrap().contiguous().unwrap();
        let ks_gpu_h = ks_gpu.to_device(Device::Cpu).unwrap().narrow(2, 0, pos).unwrap().contiguous().unwrap();
        let k_cpu_s = k_cpu.narrow(2, 0, pos).unwrap().contiguous().unwrap();
        let ks_cpu_s = ks_cpu.narrow(2, 0, pos).unwrap().contiguous().unwrap();
        let kgb = k_gpu_h.flatten_all().unwrap().to_vec1::<u8>().unwrap();
        let kcb = k_cpu_s.flatten_all().unwrap().to_vec1::<u8>().unwrap();
        let ksgb = ks_gpu_h.flatten_all().unwrap().to_vec1::<u8>().unwrap();
        let kscb = ks_cpu_s.flatten_all().unwrap().to_vec1::<u8>().unwrap();
        let diff_k = kgb.iter().zip(&kcb).filter(|(a, b)| a != b).count();
        let diff_ks = ksgb.iter().zip(&kscb).filter(|(a, b)| a != b).count();
        assert_eq!((diff_k, diff_ks), (0, 0), "s={s} pos={pos}: quant mismatch diff_k={diff_k} diff_ks={diff_ks}");

        let out_cpu = q_cpu
            .flash_attention_nvfp4kv(
                &k_cpu.narrow(2, 0, pos).unwrap(),
                &v_cpu.narrow(2, 0, pos).unwrap(),
                &ks_cpu.narrow(2, 0, pos).unwrap(),
                &vs_cpu.narrow(2, 0, pos).unwrap(),
                scale,
                true,
            )
            .unwrap();
        let out_gpu = q_gpu
            .flash_attention_nvfp4kv(
                &k_gpu.narrow(2, 0, pos).unwrap(),
                &v_gpu.narrow(2, 0, pos).unwrap(),
                &ks_gpu.narrow(2, 0, pos).unwrap(),
                &vs_gpu.narrow(2, 0, pos).unwrap(),
                scale,
                true,
            )
            .unwrap();

        let (max_abs, cos) = compare(&to_f32_vec(&out_gpu), &to_f32_vec(&out_cpu));
        assert!(
            max_abs < 2e-2 && cos > 0.9999,
            "s={s} pos={pos}: max_abs={max_abs} cos={cos}"
        );
    }
}

#[test]
fn nvfp4_kv_dec_prep_and_gqa_match_cpu_ref() {
    let dev = init();
    let (nh, nkv, hd) = (32usize, 2usize, 128usize);
    let scale = 3.87f32 / (hd as f32).sqrt();
    assert!(Tensor::dec_flash_gqa_supported(dev, hd, nh / nkv, 2));

    for &t_kv in &[1usize, 64, 4096] {
        let cap = t_kv + 8;
        let mut k_gpu = Tensor::zeros(vec![1, nkv, cap, hd / 2], DType::U8, dev).unwrap();
        let mut v_gpu = Tensor::zeros(vec![1, nkv, cap, hd / 2], DType::U8, dev).unwrap();
        let mut ks_gpu = Tensor::zeros(vec![1, nkv, cap, hd / 16], DType::U8, dev).unwrap();
        let mut vs_gpu = Tensor::zeros(vec![1, nkv, cap, hd / 16], DType::U8, dev).unwrap();

        let mut k_cpu = Tensor::zeros(vec![1, nkv, cap, hd / 2], DType::U8, Device::Cpu).unwrap();
        let mut v_cpu = Tensor::zeros(vec![1, nkv, cap, hd / 2], DType::U8, Device::Cpu).unwrap();
        let mut ks_cpu = Tensor::zeros(vec![1, nkv, cap, hd / 16], DType::U8, Device::Cpu).unwrap();
        let mut vs_cpu = Tensor::zeros(vec![1, nkv, cap, hd / 16], DType::U8, Device::Cpu).unwrap();

        if t_kv > 1 {
            let kn_cpu = Tensor::from_vec(pseudo(nkv * (t_kv - 1) * hd, 500 + t_kv as u64), vec![1, nkv, t_kv - 1, hd], Device::Cpu)
                .unwrap()
                .to_dtype(DType::BF16)
                .unwrap();
            let vn_cpu = Tensor::from_vec(pseudo(nkv * (t_kv - 1) * hd, 600 + t_kv as u64), vec![1, nkv, t_kv - 1, hd], Device::Cpu)
                .unwrap()
                .to_dtype(DType::BF16)
                .unwrap();
            k_cpu.kv_append_quant_nvfp4_inplace(&mut ks_cpu, &kn_cpu, 0).unwrap();
            v_cpu.kv_append_quant_nvfp4_inplace(&mut vs_cpu, &vn_cpu, 0).unwrap();
            k_gpu.kv_append_quant_nvfp4_inplace(&mut ks_gpu, &kn_cpu.to_device(dev).unwrap(), 0).unwrap();
            v_gpu.kv_append_quant_nvfp4_inplace(&mut vs_gpu, &vn_cpu.to_device(dev).unwrap(), 0).unwrap();
        }

        let q_vec = pseudo(nh * hd, 700 + t_kv as u64);
        let k_vec = pseudo(nkv * hd, 800 + t_kv as u64);
        let v_vec = pseudo(nkv * hd, 900 + t_kv as u64);
        let mut qkv_flat = Vec::with_capacity((nh + 2 * nkv) * hd);
        qkv_flat.extend_from_slice(&q_vec);
        qkv_flat.extend_from_slice(&k_vec);
        qkv_flat.extend_from_slice(&v_vec);
        let qkv_gpu = Tensor::from_vec(qkv_flat, vec![1, (nh + 2 * nkv) * hd], dev)
            .unwrap()
            .to_dtype(DType::BF16)
            .unwrap();

        let q_cpu = Tensor::from_vec(q_vec, vec![1, nh, 1, hd], Device::Cpu)
            .unwrap()
            .to_dtype(DType::BF16)
            .unwrap();
        let k_last_cpu = Tensor::from_vec(k_vec, vec![1, nkv, 1, hd], Device::Cpu)
            .unwrap()
            .to_dtype(DType::BF16)
            .unwrap();
        let v_last_cpu = Tensor::from_vec(v_vec, vec![1, nkv, 1, hd], Device::Cpu)
            .unwrap()
            .to_dtype(DType::BF16)
            .unwrap();
        k_cpu.kv_append_quant_nvfp4_inplace(&mut ks_cpu, &k_last_cpu, t_kv - 1).unwrap();
        v_cpu.kv_append_quant_nvfp4_inplace(&mut vs_cpu, &v_last_cpu, t_kv - 1).unwrap();

        let cos_gpu = Tensor::zeros(vec![cap, hd], DType::BF16, dev).unwrap();
        let sin_gpu = Tensor::zeros(vec![cap, hd], DType::BF16, dev).unwrap();
        let pos_dev = Tensor::from_vec(vec![(t_kv - 1) as u32], vec![1usize], dev).unwrap();
        let tkv_dev = Tensor::from_vec(vec![t_kv as u32], vec![1usize], dev).unwrap();

        let q_out = Tensor::dec_attn_prep(
            (&qkv_gpu, 0),
            (&qkv_gpu, nh * hd),
            Some((&qkv_gpu, (nh + nkv) * hd)),
            None,
            None,
            false,
            &cos_gpu,
            &sin_gpu,
            &pos_dev,
            0,
            &pos_dev,
            &mut k_gpu,
            &mut v_gpu,
            Some((&mut ks_gpu, &mut vs_gpu)),
            nh,
            nkv,
            hd,
            hd,
            1e-5,
        )
        .unwrap();

        let (gqa_out, _) = q_out
            .dec_flash_gqa(
                &k_gpu,
                &v_gpu,
                Some((&ks_gpu, &vs_gpu)),
                &tkv_dev,
                scale,
                None,
                32,
                None,
                true,
                false,
            )
            .unwrap();
        let gqa_out = gqa_out.unwrap();

        let dev_out = q_out
            .flash_attention_nvfp4kv_dev(&k_gpu, &v_gpu, &ks_gpu, &vs_gpu, &tkv_dev, scale, true)
            .unwrap();

        let ref_out = q_cpu
            .flash_attention_nvfp4kv(
                &k_cpu.narrow(2, 0, t_kv).unwrap(),
                &v_cpu.narrow(2, 0, t_kv).unwrap(),
                &ks_cpu.narrow(2, 0, t_kv).unwrap(),
                &vs_cpu.narrow(2, 0, t_kv).unwrap(),
                scale,
                true,
            )
            .unwrap();

        let ref_v = to_f32_vec(&ref_out);
        let (max_abs_gqa, cos_gqa) = compare(&to_f32_vec(&gqa_out), &ref_v);
        assert!(
            max_abs_gqa < 2e-2 && cos_gqa > 0.9999,
            "gqa t_kv={t_kv}: max_abs={max_abs_gqa} cos={cos_gqa}"
        );
        let (max_abs_dev, cos_dev) = compare(&to_f32_vec(&dev_out), &ref_v);
        assert!(
            max_abs_dev < 2e-2 && cos_dev > 0.9999,
            "dev t_kv={t_kv}: max_abs={max_abs_dev} cos={cos_dev}"
        );
    }
}

#[test]
fn nvfp4_gqa_splitkv_matches_cpu_ref() {
    let dev = init();
    let hd = 128usize;
    let scale = 1.0f32 / (hd as f32).sqrt();

    let cases: &[(usize, usize, usize, usize, bool, DType)] = &[
        (32, 2, 1, 1, true, DType::BF16),
        (32, 2, 2, 8, true, DType::BF16),
        (32, 2, 4, 64, true, DType::BF16),
        (32, 2, 7, 65, true, DType::BF16),
        (32, 2, 8, 513, true, DType::BF16),
        (32, 2, 8, 4096, true, DType::BF16),
        (32, 2, 12, 513, true, DType::BF16),
        (32, 2, 16, 4096, true, DType::BF16),
        (32, 2, 8, 4096, false, DType::BF16),
        (16, 4, 8, 513, true, DType::BF16),
        (16, 4, 4, 4096, false, DType::F16),
        (32, 2, 8, 4096, true, DType::F16),
        (32, 2, 16, 513, false, DType::F16),
    ];

    for (ci, &(nh, nkv, t_q, t_kv, causal, dt)) in cases.iter().enumerate() {
        let cap = t_kv + 16;
        let q_cpu = Tensor::from_vec(pseudo(nh * t_q * hd, 1000 + ci as u64), vec![1, nh, t_q, hd], Device::Cpu)
            .unwrap()
            .to_dtype(dt)
            .unwrap();
        let kn_cpu = Tensor::from_vec(pseudo(nkv * t_kv * hd, 2000 + ci as u64), vec![1, nkv, t_kv, hd], Device::Cpu)
            .unwrap()
            .to_dtype(dt)
            .unwrap();
        let vn_cpu = Tensor::from_vec(pseudo(nkv * t_kv * hd, 3000 + ci as u64), vec![1, nkv, t_kv, hd], Device::Cpu)
            .unwrap()
            .to_dtype(dt)
            .unwrap();

        let mut k_cpu = Tensor::zeros(vec![1, nkv, cap, hd / 2], DType::U8, Device::Cpu).unwrap();
        let mut v_cpu = Tensor::zeros(vec![1, nkv, cap, hd / 2], DType::U8, Device::Cpu).unwrap();
        let mut ks_cpu = Tensor::zeros(vec![1, nkv, cap, hd / 16], DType::U8, Device::Cpu).unwrap();
        let mut vs_cpu = Tensor::zeros(vec![1, nkv, cap, hd / 16], DType::U8, Device::Cpu).unwrap();
        k_cpu.kv_append_quant_nvfp4_inplace(&mut ks_cpu, &kn_cpu, 0).unwrap();
        v_cpu.kv_append_quant_nvfp4_inplace(&mut vs_cpu, &vn_cpu, 0).unwrap();

        let k_gpu = k_cpu.to_device(dev).unwrap();
        let v_gpu = v_cpu.to_device(dev).unwrap();
        let ks_gpu = ks_cpu.to_device(dev).unwrap();
        let vs_gpu = vs_cpu.to_device(dev).unwrap();
        let q_gpu = q_cpu.to_device(dev).unwrap();

        let out_cpu = q_cpu
            .flash_attention_nvfp4kv(
                &k_cpu.narrow(2, 0, t_kv).unwrap(),
                &v_cpu.narrow(2, 0, t_kv).unwrap(),
                &ks_cpu.narrow(2, 0, t_kv).unwrap(),
                &vs_cpu.narrow(2, 0, t_kv).unwrap(),
                scale,
                causal,
            )
            .unwrap();
        let out_gpu = q_gpu
            .flash_attention_nvfp4kv(
                &k_gpu.narrow(2, 0, t_kv).unwrap(),
                &v_gpu.narrow(2, 0, t_kv).unwrap(),
                &ks_gpu.narrow(2, 0, t_kv).unwrap(),
                &vs_gpu.narrow(2, 0, t_kv).unwrap(),
                scale,
                causal,
            )
            .unwrap();

        let (max_abs, cos) = compare(&to_f32_vec(&out_gpu), &to_f32_vec(&out_cpu));
        assert!(
            max_abs < 2e-2 && cos > 0.9999,
            "case {ci} (nh={nh} nkv={nkv} tq={t_q} tkv={t_kv} causal={causal} dt={dt:?}): max_abs={max_abs} cos={cos}"
        );
    }
}

#[test]
#[ignore]
fn nvfp4_gqa_splitkv_bench_300k() {
    let dev = init();
    let (nh, nkv, t_q, t_kv, hd) = (32usize, 2usize, 8usize, 300_000usize, 128usize);
    let scale = 1.0f32 / (hd as f32).sqrt();
    let q = Tensor::zeros(vec![1, nh, t_q, hd], DType::BF16, dev).unwrap();
    let k = Tensor::zeros(vec![1, nkv, t_kv, hd / 2], DType::U8, dev).unwrap();
    let v = Tensor::zeros(vec![1, nkv, t_kv, hd / 2], DType::U8, dev).unwrap();
    let ks = Tensor::zeros(vec![1, nkv, t_kv, hd / 16], DType::U8, dev).unwrap();
    let vs = Tensor::zeros(vec![1, nkv, t_kv, hd / 16], DType::U8, dev).unwrap();

    for _ in 0..10 {
        let _ = q.flash_attention_nvfp4kv(&k, &v, &ks, &vs, scale, true).unwrap();
    }
    synaptix_core::device::cuda::synchronize_all(0).unwrap();
    let t0 = std::time::Instant::now();
    let iters = 50;
    for _ in 0..iters {
        let _ = q.flash_attention_nvfp4kv(&k, &v, &ks, &vs, scale, true).unwrap();
    }
    synaptix_core::device::cuda::synchronize_all(0).unwrap();
    let ms_per_layer = t0.elapsed().as_secs_f64() * 1e3 / (iters as f64);
    eprintln!(
        "nvfp4_gqa_splitkv 300K (nh={nh} nkv={nkv} tq={t_q} tkv={t_kv}): {ms_per_layer:.3} ms/layer, 13-layer = {:.2} ms",
        ms_per_layer * 13.0
    );
}
