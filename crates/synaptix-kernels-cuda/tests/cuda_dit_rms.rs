use synaptix_core::device::Device;
use synaptix_core::dtype::DType;
use synaptix_core::tensor::Tensor;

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

fn to_f32_vec(t: &Tensor) -> Vec<f32> {
    t.to_dtype(DType::F32).unwrap().to_device(Device::Cpu).unwrap().flatten_all().unwrap().to_vec1::<f32>().unwrap()
}

fn to_u8_vec(t: &Tensor) -> Vec<u8> {
    t.to_device(Device::Cpu).unwrap().flatten_all().unwrap().to_vec1::<u8>().unwrap()
}

fn dequant_mxfp8(packed: &Tensor, scales: &Tensor, rows: usize, k: usize) -> Vec<f32> {
    let p = to_u8_vec(packed);
    let s = to_u8_vec(scales);
    let mut out = vec![0.0f32; rows * k];
    for r in 0..rows {
        synaptix_core::quant::mxfp8::row_f32(&p, &s, k, r, &mut out[r * k..(r + 1) * k]);
    }
    out
}

fn check_mxfp8_close(pq_got: &Tensor, sc_got: &Tensor, pq_ref: &Tensor, sc_ref: &Tensor, rows: usize, k: usize, label: &str) {
    let g = dequant_mxfp8(pq_got, sc_got, rows, k);
    let r = dequant_mxfp8(pq_ref, sc_ref, rows, k);
    let mut max_abs = 0.0f32;
    let (mut dot, mut ng, mut nr) = (0.0f64, 0.0f64, 0.0f64);
    for (&a, &b) in g.iter().zip(&r) {
        assert!(a.is_finite(), "{label}: non-finite");
        max_abs = max_abs.max((a - b).abs());
        dot += a as f64 * b as f64;
        ng += a as f64 * a as f64;
        nr += b as f64 * b as f64;
    }
    let cos = dot / (ng.sqrt() * nr.sqrt()).max(1e-30);
    assert!(cos > 0.9999 && max_abs <= 0.30, "{label}: cos={cos:.6}, max_abs={max_abs:.5}");
}

fn check_f32_close(got: &[f32], want: &[f32], tol: f32, label: &str) {
    assert_eq!(got.len(), want.len());
    let mut max_abs = 0.0f32;
    for (&a, &b) in got.iter().zip(want) {
        assert!(a.is_finite(), "{label}: non-finite");
        max_abs = max_abs.max((a - b).abs());
    }
    assert!(max_abs <= tol, "{label}: max_abs={max_abs} > {tol}");
}

#[test]
fn dit_rms_matches_decomposed_bf16_and_f16() {
    synaptix_kernels_cpu::ensure_registered();
    synaptix_kernels_cuda::ensure_registered();
    let dev = Device::Cuda(0);
    let (m, d, eps) = (67usize, 4608usize, 1e-6f32);

    for dt in [DType::BF16, DType::F16] {
        let x = Tensor::from_vec(make_vals(m * d, 1, 2.0), (m, d), Device::Cpu).unwrap().to_dtype(dt).unwrap().to_device(dev).unwrap();
        let o = Tensor::from_vec(make_vals(m * d, 2, 1.5), (m, d), Device::Cpu).unwrap().to_dtype(dt).unwrap().to_device(dev).unwrap();
        let w1 = Tensor::from_vec(make_vals(d, 3, 1.2), (d,), Device::Cpu).unwrap().to_dtype(dt).unwrap().to_device(dev).unwrap();
        let w2 = Tensor::from_vec(make_vals(d, 4, 1.2), (d,), Device::Cpu).unwrap().to_dtype(dt).unwrap().to_device(dev).unwrap();
        let w3 = Tensor::from_vec(make_vals(d, 5, 1.2), (d,), Device::Cpu).unwrap().to_dtype(dt).unwrap().to_device(dev).unwrap();
        let mod_row = Tensor::from_vec(make_vals(4 * d, 6, 0.8), (1, 4 * d), Device::Cpu).unwrap().to_dtype(dt).unwrap().to_device(dev).unwrap();
        let zero = Tensor::zeros((1, d), dt, dev).unwrap();

        let scale_msa = mod_row.narrow(1, 0, d).unwrap();
        let gate_msa_raw = mod_row.narrow(1, d, d).unwrap();
        let scale_mlp = mod_row.narrow(1, 2 * d, d).unwrap();
        let gate_mlp_raw = mod_row.narrow(1, 3 * d, d).unwrap();

        let (pq_got, sc_got) = x.rms_w_scale_quant_mxfp8(&w1, &scale_msa, eps).unwrap();
        let ref_n1 = x.rms_norm_fused(&w1, eps, false).unwrap().fused_mod_row(&scale_msa.contiguous().unwrap(), &zero).unwrap();
        let (pq_ref, sc_ref) = ref_n1.mxfp8_quantize_act().unwrap();
        check_mxfp8_close(&pq_got, &sc_got, &pq_ref, &sc_ref, m, d, &format!("rwsq {dt:?}"));

        let (x_mid_got, next_got) = x.rms_gate_res_rms_mod_quant_mxfp8(&o, &w2, &gate_msa_raw, Some((&w3, &scale_mlp)), eps).unwrap();
        let (pq2_got, sc2_got) = next_got.unwrap();

        let on_ref = o.rms_norm_fused(&w2, eps, false).unwrap();
        let g_ref = gate_msa_raw.contiguous().unwrap().tanh().unwrap();
        let x_mid_ref = x.add(&on_ref.broadcast_mul(&g_ref).unwrap()).unwrap();
        check_f32_close(&to_f32_vec(&x_mid_got), &to_f32_vec(&x_mid_ref), 2e-2, &format!("rgrq x_mid {dt:?}"));

        let n2_ref = x_mid_ref.rms_norm_fused(&w3, eps, false).unwrap().fused_mod_row(&scale_mlp.contiguous().unwrap(), &zero).unwrap();
        let (pq2_ref, sc2_ref) = n2_ref.mxfp8_quantize_act().unwrap();
        check_mxfp8_close(&pq2_got, &sc2_got, &pq2_ref, &sc2_ref, m, d, &format!("rgrq next {dt:?}"));

        let (x_end_got, none_got) = x_mid_got.rms_gate_res_rms_mod_quant_mxfp8(&o, &w2, &gate_mlp_raw, None, eps).unwrap();
        assert!(none_got.is_none());
        let g2_ref = gate_mlp_raw.contiguous().unwrap().tanh().unwrap();
        let x_end_ref = x_mid_got.add(&on_ref.broadcast_mul(&g2_ref).unwrap()).unwrap();
        check_f32_close(&to_f32_vec(&x_end_got), &to_f32_vec(&x_end_ref), 2e-2, &format!("rgrq end {dt:?}"));
    }
}

#[test]
fn qkv_qk_norm_rope_inplace_matches_decomposed() {
    synaptix_kernels_cpu::ensure_registered();
    synaptix_kernels_cuda::ensure_registered();
    let dev = Device::Cuda(0);
    let (s, h, hd, eps) = (37usize, 18usize, 256usize, 1e-5f32);

    for dt in [DType::BF16, DType::F16] {
        let qkv_orig = Tensor::from_vec(make_vals(s * 3 * h * hd, 10, 1.5), (s, 3 * h * hd), Device::Cpu).unwrap().to_dtype(dt).unwrap().to_device(dev).unwrap();
        let norm_q = Tensor::from_vec(make_vals(hd, 11, 1.2), (hd,), Device::Cpu).unwrap().to_dtype(dt).unwrap().to_device(dev).unwrap();
        let norm_k = Tensor::from_vec(make_vals(hd, 12, 1.2), (hd,), Device::Cpu).unwrap().to_dtype(dt).unwrap().to_device(dev).unwrap();
        let angles = make_vals(s * (hd / 2), 13, 3.14);
        let cos = Tensor::from_vec(angles.iter().map(|a| a.cos()).collect(), (s, hd / 2), dev).unwrap();
        let sin = Tensor::from_vec(angles.iter().map(|a| a.sin()).collect(), (s, hd / 2), dev).unwrap();

        let q_ref_in = qkv_orig.narrow(1, 0, h * hd).unwrap().contiguous().unwrap().reshape((s, h, hd)).unwrap();
        let k_ref_in = qkv_orig.narrow(1, h * hd, h * hd).unwrap().contiguous().unwrap().reshape((s, h, hd)).unwrap();
        let v_ref_in = qkv_orig.narrow(1, 2 * h * hd, h * hd).unwrap().contiguous().unwrap();

        let q_ref = q_ref_in.rms_norm_fused(&norm_q, eps, false).unwrap().transpose(0, 1).unwrap().contiguous().unwrap().rope_split_partial_fused(&cos, &sin, hd).unwrap().transpose(0, 1).unwrap().contiguous().unwrap();
        let k_ref = k_ref_in.rms_norm_fused(&norm_k, eps, false).unwrap().transpose(0, 1).unwrap().contiguous().unwrap().rope_split_partial_fused(&cos, &sin, hd).unwrap().transpose(0, 1).unwrap().contiguous().unwrap();

        let mut qkv = qkv_orig.add_scalar(0.0).unwrap();
        qkv.qkv_qk_norm_rope_inplace(&norm_q, &norm_k, &cos, &sin, s, h, hd, eps).unwrap();

        let q_got = qkv.narrow(1, 0, h * hd).unwrap().contiguous().unwrap();
        let k_got = qkv.narrow(1, h * hd, h * hd).unwrap().contiguous().unwrap();
        let v_got = qkv.narrow(1, 2 * h * hd, h * hd).unwrap().contiguous().unwrap();

        check_f32_close(&to_f32_vec(&q_got), &to_f32_vec(&q_ref), 1.5e-2, &format!("qkv q {dt:?}"));
        check_f32_close(&to_f32_vec(&k_got), &to_f32_vec(&k_ref), 1.5e-2, &format!("qkv k {dt:?}"));
        assert_eq!(to_f32_vec(&v_got), to_f32_vec(&v_ref_in), "qkv v untouched {dt:?}");
    }
}
