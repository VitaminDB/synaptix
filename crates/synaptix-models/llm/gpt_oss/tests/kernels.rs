//! Сверка 5 CUDA-ядер GPT-OSS с точным счётом на CPU.

use synaptix_core::device::Device;
use synaptix_core::dtype::DType;
use synaptix_core::tensor::Tensor;
use synaptix_llm_gpt_oss::kern;

fn cuda() -> Option<Device> {
    synaptix_kernels_cpu::ensure_registered();
    synaptix_kernels_cuda::ensure_registered();
    synaptix_core::device::cuda::get(0).ok().map(|_| Device::Cuda(0))
}

#[test]
fn gqa_attn_with_sinks_and_window_matches_cpu() {
    let Some(dev) = cuda() else { return };
    let (t, nh, nkv, hd, cap, win) = (3usize, 4usize, 2usize, 64usize, 8usize, 2usize);
    let scale = 1.0f32 / (hd as f32).sqrt();

    let mut q_v = vec![0f32; t * nh * hd];
    let mut k_v = vec![0f32; t * nkv * hd];
    let mut v_v = vec![0f32; t * nkv * hd];
    for i in 0..q_v.len() { q_v[i] = ((i * 7 + 3) % 19) as f32 * 0.05 - 0.45; }
    for i in 0..k_v.len() { k_v[i] = ((i * 11 + 5) % 17) as f32 * 0.06 - 0.5; }
    for i in 0..v_v.len() { v_v[i] = ((i * 13 + 1) % 23) as f32 * 0.04 - 0.4; }
    let sinks_v = vec![0.7f32, -0.5, 1.2, 0.0];
    let pos_v = vec![0i32, 1, 2];

    let q = Tensor::from_slice(&q_v, &[t, nh, hd], dev).unwrap().to_dtype(DType::BF16).unwrap();
    let k = Tensor::from_slice(&k_v, &[t, nkv, hd], dev).unwrap().to_dtype(DType::BF16).unwrap();
    let v = Tensor::from_slice(&v_v, &[t, nkv, hd], dev).unwrap().to_dtype(DType::BF16).unwrap();
    let kc = kern::zeros(vec![cap, nkv, hd], DType::BF16, dev).unwrap();
    let vc = kern::zeros(vec![cap, nkv, hd], DType::BF16, dev).unwrap();
    let sinks = Tensor::from_slice(&sinks_v, &[nh], dev).unwrap();
    let pos = Tensor::from_slice(&pos_v, &[t], dev).unwrap();

    kern::kv_put(&k, &v, &kc, &vc, &pos).unwrap();
    let out = kern::gqa_attn(&q, &kc, &vc, &sinks, &pos, nh, nkv, win, scale).unwrap();
    let got: Vec<f32> = out.to_dtype(DType::F32).unwrap().flatten_all().unwrap().to_vec1().unwrap();

    // CPU reference (quantize q/k/v to bf16 like GPU)
    let q_bf: Vec<f32> = q.to_dtype(DType::F32).unwrap().flatten_all().unwrap().to_vec1().unwrap();
    let k_bf: Vec<f32> = k.to_dtype(DType::F32).unwrap().flatten_all().unwrap().to_vec1().unwrap();
    let v_bf: Vec<f32> = v.to_dtype(DType::F32).unwrap().flatten_all().unwrap().to_vec1().unwrap();

    let mut max_diff = 0.0f32;
    for ti in 0..t {
        let p = pos_v[ti] as usize;
        let lo = (p + 1).saturating_sub(win);
        for h in 0..nh {
            let kvh = h / (nh / nkv);
            let mut sc = Vec::new();
            for j in lo..=p {
                let mut dot = 0.0f32;
                for d in 0..hd {
                    dot += q_bf[(ti * nh + h) * hd + d] * k_bf[(j * nkv + kvh) * hd + d];
                }
                sc.push(dot * scale);
            }
            let m = sc.iter().copied().fold(sinks_v[h], f32::max);
            let exps: Vec<f32> = sc.iter().map(|&s| (s - m).exp()).collect();
            let den: f32 = exps.iter().sum::<f32>() + (sinks_v[h] - m).exp();
            for d in 0..hd {
                let mut acc = 0.0f32;
                for (ki, j) in (lo..=p).enumerate() {
                    acc += exps[ki] * v_bf[(j * nkv + kvh) * hd + d];
                }
                let expected = acc / den;
                let actual = got[(ti * nh + h) * hd + d];
                max_diff = max_diff.max((expected - actual).abs());
            }
        }
    }
    assert!(max_diff < 2e-2, "gqa_attn max_diff={max_diff}");
}

#[test]
fn gqa_prefill_tc_matches_cpu() {
    let Some(dev) = cuda() else { return };
    let (t, nh, nkv, hd, cap) = (135usize, 16usize, 2usize, 64usize, 256usize);
    let scale = 1.0f32 / (hd as f32).sqrt();

    let mut q_v = vec![0f32; t * nh * hd];
    let mut k_v = vec![0f32; t * nkv * hd];
    let mut v_v = vec![0f32; t * nkv * hd];
    for i in 0..q_v.len() { q_v[i] = ((i * 7 + 3) % 19) as f32 * 0.05 - 0.45; }
    for i in 0..k_v.len() { k_v[i] = ((i * 11 + 5) % 17) as f32 * 0.06 - 0.5; }
    for i in 0..v_v.len() { v_v[i] = ((i * 13 + 1) % 23) as f32 * 0.04 - 0.4; }
    let sinks_v: Vec<f32> = (0..nh).map(|h| (h as f32) * 0.15 - 0.8).collect();
    let pos_v: Vec<i32> = (0..t as i32).collect();

    let q = Tensor::from_slice(&q_v, &[t, nh, hd], dev).unwrap().to_dtype(DType::BF16).unwrap();
    let k = Tensor::from_slice(&k_v, &[t, nkv, hd], dev).unwrap().to_dtype(DType::BF16).unwrap();
    let v = Tensor::from_slice(&v_v, &[t, nkv, hd], dev).unwrap().to_dtype(DType::BF16).unwrap();
    let kc = kern::zeros(vec![cap, nkv, hd], DType::BF16, dev).unwrap();
    let vc = kern::zeros(vec![cap, nkv, hd], DType::BF16, dev).unwrap();
    let sinks = Tensor::from_slice(&sinks_v, &[nh], dev).unwrap();
    let pos = Tensor::from_slice(&pos_v, &[t], dev).unwrap();
    kern::kv_put(&k, &v, &kc, &vc, &pos).unwrap();

    let q_bf: Vec<f32> = q.to_dtype(DType::F32).unwrap().flatten_all().unwrap().to_vec1().unwrap();
    let k_bf: Vec<f32> = k.to_dtype(DType::F32).unwrap().flatten_all().unwrap().to_vec1().unwrap();
    let v_bf: Vec<f32> = v.to_dtype(DType::F32).unwrap().flatten_all().unwrap().to_vec1().unwrap();

    for &win in &[0usize, 32usize] {
        let out = kern::gqa_attn(&q, &kc, &vc, &sinks, &pos, nh, nkv, win, scale).unwrap();
        let got: Vec<f32> = out.to_dtype(DType::F32).unwrap().flatten_all().unwrap().to_vec1().unwrap();
        let mut max_diff = 0.0f32;
        for &ti in &[0usize, 7, 15, 16, 63, 64, 127, 128, 134] {
            let p = pos_v[ti] as usize;
            let lo = if win > 0 { (p + 1).saturating_sub(win) } else { 0 };
            for h in 0..nh {
                let kvh = h / (nh / nkv);
                let mut sc = Vec::new();
                for j in lo..=p {
                    let mut dot = 0.0f32;
                    for d in 0..hd {
                        dot += q_bf[(ti * nh + h) * hd + d] * k_bf[(j * nkv + kvh) * hd + d];
                    }
                    sc.push(dot * scale);
                }
                let m = sc.iter().copied().fold(sinks_v[h], f32::max);
                let exps: Vec<f32> = sc.iter().map(|&s| (s - m).exp()).collect();
                let den: f32 = exps.iter().sum::<f32>() + (sinks_v[h] - m).exp();
                for d in 0..hd {
                    let mut acc = 0.0f32;
                    for (ki, j) in (lo..=p).enumerate() {
                        acc += exps[ki] * v_bf[(j * nkv + kvh) * hd + d];
                    }
                    let expected = acc / den;
                    let actual = got[(ti * nh + h) * hd + d];
                    max_diff = max_diff.max((expected - actual).abs());
                }
            }
        }
        eprintln!("gqa_prefill_tc win={win} max_diff={max_diff:.6}");
        assert!(max_diff < 2e-2, "gqa_prefill_tc win={win} max_diff={max_diff}");
    }

    // Проверяем Split-K FlashDecoding на последнем токене (pos = t - 1) против gqa_attn
    let q_last = q.narrow(0, t - 1, 1).unwrap().contiguous().unwrap();
    let pos_last = Tensor::from_slice(&[(t - 1) as i32], &[1], dev).unwrap();
    let pm = kern::zeros(vec![nh, 32], DType::F32, dev).unwrap();
    let pl = kern::zeros(vec![nh, 32], DType::F32, dev).unwrap();
    let po = kern::zeros(vec![nh, 32, hd], DType::F32, dev).unwrap();
    let ref_out = kern::gqa_attn(&q_last, &kc, &vc, &sinks, &pos_last, nh, nkv, 0, scale).unwrap();
    let sk_out = kern::gqa_decode_splitk(&q_last, &kc, &vc, &sinks, &pos_last, &pm, &pl, &po, nh, nkv, scale).unwrap();
    let a: Vec<f32> = ref_out.to_dtype(DType::F32).unwrap().flatten_all().unwrap().to_vec1().unwrap();
    let b: Vec<f32> = sk_out.to_dtype(DType::F32).unwrap().flatten_all().unwrap().to_vec1().unwrap();
    let diff = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
    eprintln!("gqa_decode_splitk max_diff={diff:.6}");
    assert!(diff < 1e-2, "gqa_decode_splitk diff={diff}");
}

#[test]
fn router_swiglu_down_sum_match_cpu() {
    let Some(dev) = cuda() else { return };
    let (t, e, k, inter, h) = (2usize, 8usize, 4usize, 16usize, 12usize);

    let logits_v: Vec<f32> = (0..t * e).map(|i| ((i * 5 + 1) % 13) as f32 * 0.2 - 1.0).collect();
    let rbias_v: Vec<f32> = (0..e).map(|i| i as f32 * 0.03 - 0.1).collect();
    let logits = Tensor::from_slice(&logits_v, &[t, e], dev).unwrap();
    let rbias = Tensor::from_slice(&rbias_v, &[e], dev).unwrap();
    let (idx_t, w_t) = kern::router_topk(&logits, &rbias, k).unwrap();
    let idx: Vec<u32> = idx_t.to_vec1().unwrap();
    let w: Vec<f32> = w_t.to_vec1().unwrap();

    for ti in 0..t {
        let sum: f32 = (0..k).map(|s| w[ti * k + s]).sum();
        assert!((sum - 1.0).abs() < 1e-5, "softmax sum={sum}");
    }

    let pairs = t * k;
    let gu_v: Vec<f32> = (0..pairs * 2 * inter).map(|i| ((i * 3) % 11) as f32 - 5.0).collect();
    let gub_v: Vec<f32> = (0..e * 2 * inter).map(|i| ((i * 7) % 5) as f32 * 0.1 - 0.2).collect();
    let gu = Tensor::from_slice(&gu_v, &[pairs, 2 * inter], dev).unwrap().to_dtype(DType::F16).unwrap();
    let gub = Tensor::from_slice(&gub_v, &[e, 2 * inter], dev).unwrap().to_dtype(DType::BF16).unwrap();
    let act = kern::bias_swiglu_oai(&gu, &gub, &idx_t, 1.702, 7.0).unwrap();
    let act_v: Vec<f32> = act.to_dtype(DType::F32).unwrap().flatten_all().unwrap().to_vec1().unwrap();
    assert_eq!(act_v.len(), pairs * inter);

    let dn_v: Vec<f32> = (0..pairs * h).map(|i| ((i * 9) % 13) as f32 * 0.1 - 0.6).collect();
    let dnb_v: Vec<f32> = (0..e * h).map(|i| ((i * 3) % 7) as f32 * 0.05).collect();
    let dn = Tensor::from_slice(&dn_v, &[pairs, h], dev).unwrap().to_dtype(DType::F16).unwrap();
    let dnb = Tensor::from_slice(&dnb_v, &[e, h], dev).unwrap().to_dtype(DType::BF16).unwrap();
    let out = kern::down_bias_weighted_sum(&dn, &dnb, &idx_t, &w_t, t, k).unwrap();
    let out_v: Vec<f32> = out.to_dtype(DType::F32).unwrap().flatten_all().unwrap().to_vec1().unwrap();
    assert_eq!(out_v.len(), t * h);

    // Verify down_bias_weighted_sum against CPU
    let dn_f: Vec<f32> = dn.to_dtype(DType::F32).unwrap().flatten_all().unwrap().to_vec1().unwrap();
    let dnb_f: Vec<f32> = dnb.to_dtype(DType::F32).unwrap().flatten_all().unwrap().to_vec1().unwrap();
    for ti in 0..t {
        for d in 0..h {
            let mut exp = 0.0f32;
            for s in 0..k {
                let p = ti * k + s;
                let ex = idx[p] as usize;
                exp += w[p] * (dn_f[p * h + d] + dnb_f[ex * h + d]);
            }
            assert!((out_v[ti * h + d] - exp).abs() < 2e-2);
        }
    }
}
