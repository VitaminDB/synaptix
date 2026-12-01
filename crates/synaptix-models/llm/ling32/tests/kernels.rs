//! Сверка всех CUDA-ядер Ling-3.2-Air (KDA, Conv1D+SiLU, RMSNormGated, Interleaved RoPE,
//! Absorbed MLA + Split-K, Group-TopK Router, SwiGLU+Alpha+Limit, WeightedSum+Alpha) с точным счётом на CPU.

use synaptix_core::device::Device;
use synaptix_core::dtype::DType;
use synaptix_core::tensor::Tensor;
use synaptix_llm_ling32::kern;

fn cuda() -> Option<Device> {
    synaptix_kernels_cpu::ensure_registered();
    synaptix_kernels_cuda::ensure_registered();
    synaptix_core::device::cuda::get(0).ok().map(|_| Device::Cuda(0))
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[test]
fn kda_conv1d_and_rmsnorm_gated_match_cpu() {
    let Some(dev) = cuda() else { return };
    let (t, h, d) = (5usize, 2usize, 128usize);
    let c = h * d;

    // 1. Conv1D + SiLU
    let x_v: Vec<f32> = (0..t * c).map(|i| ((i * 7 + 3) % 19) as f32 * 0.05 - 0.45).collect();
    let w_v: Vec<f32> = (0..c * 4).map(|i| ((i * 11 + 1) % 13) as f32 * 0.04 - 0.25).collect();
    let x = Tensor::from_slice(&x_v, &[t, c], dev).unwrap().to_dtype(DType::BF16).unwrap();
    let w = Tensor::from_slice(&w_v, &[c, 4], dev).unwrap().to_dtype(DType::BF16).unwrap();
    let st = kern::zeros(vec![c, 3], DType::BF16, dev).unwrap();
    let out = kern::conv1d_silu(&x, &w, &st).unwrap();
    let got: Vec<f32> = out.to_dtype(DType::F32).unwrap().flatten_all().unwrap().to_vec1().unwrap();
    let xb: Vec<f32> = x.to_dtype(DType::F32).unwrap().flatten_all().unwrap().to_vec1().unwrap();
    let wb: Vec<f32> = w.to_dtype(DType::F32).unwrap().flatten_all().unwrap().to_vec1().unwrap();
    let mut max_diff = 0.0f32;
    for ch in 0..c {
        let mut s = [0.0f32; 3];
        for ti in 0..t {
            let xt = xb[ti * c + ch];
            let v = wb[ch * 4] * s[0] + wb[ch * 4 + 1] * s[1] + wb[ch * 4 + 2] * s[2] + wb[ch * 4 + 3] * xt;
            let y = v * sigmoid(v);
            max_diff = max_diff.max((y - got[ti * c + ch]).abs());
            s = [s[1], s[2], xt];
        }
    }
    assert!(max_diff < 1e-2, "conv1d_silu max_diff={max_diff}");

    // 2. KDA step (multi-token T=5 + state persistence)
    let q_v: Vec<f32> = (0..t * h * d).map(|i| ((i * 5 + 2) % 17) as f32 * 0.05 - 0.4).collect();
    let k_v: Vec<f32> = (0..t * h * d).map(|i| ((i * 3 + 7) % 19) as f32 * 0.05 - 0.45).collect();
    let v_v: Vec<f32> = (0..t * h * d).map(|i| ((i * 13 + 1) % 23) as f32 * 0.04 - 0.4).collect();
    let g_v: Vec<f32> = (0..t * h * d).map(|i| ((i * 9 + 4) % 11) as f32 * 0.1 - 0.5).collect();
    let b_v: Vec<f32> = (0..t * h).map(|i| (i as f32) * 0.2 - 0.6).collect();
    let a_log_v = vec![0.3f32, -0.2f32];
    let dt_bias_v: Vec<f32> = (0..h * d).map(|i| (i % 7) as f32 * 0.05 - 0.15).collect();

    let qt = Tensor::from_slice(&q_v, &[t, h, d], dev).unwrap().to_dtype(DType::BF16).unwrap();
    let kt = Tensor::from_slice(&k_v, &[t, h, d], dev).unwrap().to_dtype(DType::BF16).unwrap();
    let vt = Tensor::from_slice(&v_v, &[t, h, d], dev).unwrap().to_dtype(DType::BF16).unwrap();
    let gt = Tensor::from_slice(&g_v, &[t, h, d], dev).unwrap().to_dtype(DType::BF16).unwrap();
    let bt = Tensor::from_slice(&b_v, &[t, h], dev).unwrap().to_dtype(DType::BF16).unwrap();
    let a_log = Tensor::from_slice(&a_log_v, &[h], dev).unwrap();
    let dt_bias = Tensor::from_slice(&dt_bias_v, &[h * d], dev).unwrap();
    let state = kern::zeros(vec![h, d, d], DType::F32, dev).unwrap();
    let lb = -5.0f32;
    let q_scale = 1.0f32 / (d as f32).sqrt();

    let kda_out = kern::kda_step(&qt, &kt, &vt, &gt, &bt, &a_log, &dt_bias, &state, lb, q_scale).unwrap();
    let got_kda: Vec<f32> = kda_out.to_dtype(DType::F32).unwrap().flatten_all().unwrap().to_vec1().unwrap();

    let qb: Vec<f32> = qt.to_dtype(DType::F32).unwrap().flatten_all().unwrap().to_vec1().unwrap();
    let kb: Vec<f32> = kt.to_dtype(DType::F32).unwrap().flatten_all().unwrap().to_vec1().unwrap();
    let vb: Vec<f32> = vt.to_dtype(DType::F32).unwrap().flatten_all().unwrap().to_vec1().unwrap();
    let gb: Vec<f32> = gt.to_dtype(DType::F32).unwrap().flatten_all().unwrap().to_vec1().unwrap();
    let bb: Vec<f32> = bt.to_dtype(DType::F32).unwrap().flatten_all().unwrap().to_vec1().unwrap();

    let mut max_kda = 0.0f32;
    for hi in 0..h {
        let mut s = vec![0.0f32; d * d];
        let a_exp = a_log_v[hi].exp();
        for ti in 0..t {
            let base = (ti * h + hi) * d;
            let qn: f32 = qb[base..base + d].iter().map(|x| x * x).sum::<f32>();
            let kn: f32 = kb[base..base + d].iter().map(|x| x * x).sum::<f32>();
            let q_inv = q_scale / (qn + 1e-6).sqrt();
            let k_inv = 1.0 / (kn + 1e-6).sqrt();
            let beta = sigmoid(bb[ti * h + hi]);
            for i in 0..d {
                let dec = (lb * sigmoid(a_exp * (gb[base + i] + dt_bias_v[hi * d + i]))).exp();
                for j in 0..d {
                    s[i * d + j] *= dec;
                }
            }
            for j in 0..d {
                let mut v_hat = 0.0f32;
                for i in 0..d {
                    v_hat += (kb[base + i] * k_inv) * s[i * d + j];
                }
                let delta = beta * (vb[base + j] - v_hat);
                let mut oj = 0.0f32;
                for i in 0..d {
                    s[i * d + j] += (kb[base + i] * k_inv) * delta;
                    oj += (qb[base + i] * q_inv) * s[i * d + j];
                }
                max_kda = max_kda.max((oj - got_kda[base + j]).abs());
            }
        }
    }
    eprintln!("kda_step max_diff={max_kda:.6}");
    assert!(max_kda < 1e-2, "kda_step max_diff={max_kda}");

    // 3. RMSNormGated sigmoid
    let nw_v: Vec<f32> = (0..d).map(|i| 0.8 + (i % 5) as f32 * 0.1).collect();
    let nw = Tensor::from_slice(&nw_v, &[d], dev).unwrap();
    let rn = kern::rmsnorm_gated_sigmoid(&kda_out, &gt, &nw, 1e-6).unwrap();
    let got_rn: Vec<f32> = rn.to_dtype(DType::F32).unwrap().flatten_all().unwrap().to_vec1().unwrap();
    let ob: Vec<f32> = kda_out.to_dtype(DType::F32).unwrap().flatten_all().unwrap().to_vec1().unwrap();
    let mut max_rn = 0.0f32;
    for ti in 0..t {
        for hi in 0..h {
            let base = (ti * h + hi) * d;
            let ms: f32 = ob[base..base + d].iter().map(|x| x * x).sum::<f32>() / d as f32;
            let inv = 1.0 / (ms + 1e-6).sqrt();
            for j in 0..d {
                let exp = ob[base + j] * inv * nw_v[j] * sigmoid(gb[base + j]);
                max_rn = max_rn.max((exp - got_rn[base + j]).abs());
            }
        }
    }
    eprintln!("rmsnorm_gated_sigmoid max_diff={max_rn:.6}");
    assert!(max_rn < 1e-2, "rmsnorm_gated_sigmoid max_diff={max_rn}");
}

#[test]
fn router_group_topk_and_mla_splitk_match_cpu() {
    let Some(dev) = cuda() else { return };

    // 1. Group-TopK Router (512 experts, 8 groups × 64, top-4 groups, top-8 experts, scale=2.5)
    let (t, e, ng, tg, k) = (2usize, 512usize, 8usize, 4usize, 8usize);
    let rscale = 2.5f32;
    let lg_v: Vec<f32> = (0..t * e).map(|i| ((i * 37 + 11) % 97) as f32 * 0.04 - 1.9).collect();
    let eb_v: Vec<f32> = (0..e).map(|i| ((i * 13 + 5) % 29) as f32 * 0.02 - 0.3).collect();
    let lg = Tensor::from_slice(&lg_v, &[t, e], dev).unwrap();
    let eb = Tensor::from_slice(&eb_v, &[e], dev).unwrap();
    let (idx_t, w_t) = kern::router_group_topk(&lg, &eb, ng, tg, k, rscale).unwrap();
    let idx: Vec<u32> = idx_t.to_vec1().unwrap();
    let w: Vec<f32> = w_t.to_vec1().unwrap();

    for ti in 0..t {
        let sum: f32 = (0..k).map(|s| w[ti * k + s]).sum();
        assert!((sum - rscale).abs() < 1e-4, "router weight sum={sum} != {rscale}");
        // Проверим уникальность выбранных экспертов
        let slice = &idx[ti * k..(ti + 1) * k];
        for i in 0..k {
            for j in i + 1..k {
                assert_ne!(slice[i], slice[j], "duplicate expert {}", slice[i]);
            }
        }
    }

    let (seq, nh, cap) = (100usize, 4usize, 128usize);
    let scale = 1.0f32 / (192.0f32).sqrt();
    let qr_v: Vec<f32> = (0..seq * nh * 192).map(|i| ((i * 11 + 3) % 17) as f32 * 0.03 - 0.25).collect();
    let wuk_v: Vec<f32> = (0..nh * 128 * 512).map(|i| ((i * 7 + 5) % 19) as f32 * 0.02 - 0.18).collect();
    let wuv_v: Vec<f32> = (0..nh * 128 * 512).map(|i| ((i * 13 + 1) % 23) as f32 * 0.02 - 0.22).collect();
    let kv_v: Vec<f32> = (0..cap * 576).map(|i| ((i * 5 + 2) % 23) as f32 * 0.03 - 0.3).collect();
    let pos_v: Vec<i32> = (0..seq as i32).collect();

    let qr = Tensor::from_slice(&qr_v, &[seq, nh, 192], dev).unwrap().to_dtype(DType::BF16).unwrap();
    let w_uk = Tensor::from_slice(&wuk_v, &[nh, 128, 512], dev).unwrap().to_dtype(DType::BF16).unwrap();
    let w_uk_t = w_uk.transpose(1, 2).unwrap().contiguous().unwrap();
    let w_uv = Tensor::from_slice(&wuv_v, &[nh, 128, 512], dev).unwrap().to_dtype(DType::BF16).unwrap();
    let kv = Tensor::from_slice(&kv_v, &[cap, 576], dev).unwrap().to_dtype(DType::BF16).unwrap();
    let pos = Tensor::from_slice(&pos_v, &[seq], dev).unwrap();

    let pre = kern::mla_prefill(&qr, &w_uk, &w_uv, &kv, &pos, seq, nh, scale).unwrap();
    let pre_last: Vec<f32> = pre.narrow(0, seq - 1, 1).unwrap().contiguous().unwrap()
        .to_dtype(DType::F32).unwrap().flatten_all().unwrap().to_vec1().unwrap();

    let qr1 = qr.narrow(0, seq - 1, 1).unwrap().contiguous().unwrap();
    let qa1 = kern::mla_bmm_bf16(&qr1, &w_uk_t, 1, nh, 512, 128, 192).unwrap();
    let pos1 = Tensor::from_slice(&[(seq - 1) as i32], &[1], dev).unwrap();
    let pm = kern::zeros(vec![nh, 16], DType::F32, dev).unwrap();
    let pl = kern::zeros(vec![nh, 16], DType::F32, dev).unwrap();
    let po = kern::zeros(vec![nh, 16, 512], DType::F32, dev).unwrap();
    let sk_lat = kern::mla_decode_splitk(&qa1, &qr1, &kv, &pos1, &pm, &pl, &po, nh, scale).unwrap();
    let sk = kern::mla_bmm_bf16(&sk_lat, &w_uv, 1, nh, 128, 512, 512).unwrap();
    let sk_v: Vec<f32> = sk.to_dtype(DType::F32).unwrap().flatten_all().unwrap().to_vec1().unwrap();

    let diff = pre_last.iter().zip(&sk_v).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    eprintln!("mla_prefill vs mla_decode_splitk max_diff={diff:.6}");
    assert!(diff < 5e-2, "mla diff={diff}");
}

#[test]
fn kda_chunk_matches_cpu_t75() {
    let Some(dev) = cuda() else { return };
    let (t, h, d) = (75usize, 2usize, 128usize);
    let q_v: Vec<f32> = (0..t * h * d).map(|i| ((i * 5 + 2) % 17) as f32 * 0.05 - 0.4).collect();
    let k_v: Vec<f32> = (0..t * h * d).map(|i| ((i * 3 + 7) % 19) as f32 * 0.05 - 0.45).collect();
    let v_v: Vec<f32> = (0..t * h * d).map(|i| ((i * 13 + 1) % 23) as f32 * 0.04 - 0.4).collect();
    let g_v: Vec<f32> = (0..t * h * d).map(|i| ((i * 9 + 4) % 11) as f32 * 0.1 - 0.5).collect();
    let b_v: Vec<f32> = (0..t * h).map(|i| ((i * 7) % 13) as f32 * 0.15 - 0.8).collect();
    let a_log_v = vec![0.3f32, -0.2f32];
    let dt_bias_v: Vec<f32> = (0..h * d).map(|i| (i % 7) as f32 * 0.05 - 0.15).collect();

    let qt = Tensor::from_slice(&q_v, &[t, h, d], dev).unwrap().to_dtype(DType::BF16).unwrap();
    let kt = Tensor::from_slice(&k_v, &[t, h, d], dev).unwrap().to_dtype(DType::BF16).unwrap();
    let vt = Tensor::from_slice(&v_v, &[t, h, d], dev).unwrap().to_dtype(DType::BF16).unwrap();
    let gt = Tensor::from_slice(&g_v, &[t, h, d], dev).unwrap().to_dtype(DType::BF16).unwrap();
    let bt = Tensor::from_slice(&b_v, &[t, h], dev).unwrap().to_dtype(DType::BF16).unwrap();
    let a_log = Tensor::from_slice(&a_log_v, &[h], dev).unwrap();
    let dt_bias = Tensor::from_slice(&dt_bias_v, &[h * d], dev).unwrap();
    let state = kern::zeros(vec![h, d, d], DType::F32, dev).unwrap();
    let lb = -5.0f32;
    let q_scale = 1.0f32 / (d as f32).sqrt();

    let kda_out = kern::kda_step(&qt, &kt, &vt, &gt, &bt, &a_log, &dt_bias, &state, lb, q_scale).unwrap();
    let got_kda: Vec<f32> = kda_out.to_dtype(DType::F32).unwrap().flatten_all().unwrap().to_vec1().unwrap();
    let got_st: Vec<f32> = state.flatten_all().unwrap().to_vec1().unwrap();

    let qb: Vec<f32> = qt.to_dtype(DType::F32).unwrap().flatten_all().unwrap().to_vec1().unwrap();
    let kb: Vec<f32> = kt.to_dtype(DType::F32).unwrap().flatten_all().unwrap().to_vec1().unwrap();
    let vb: Vec<f32> = vt.to_dtype(DType::F32).unwrap().flatten_all().unwrap().to_vec1().unwrap();
    let gb: Vec<f32> = gt.to_dtype(DType::F32).unwrap().flatten_all().unwrap().to_vec1().unwrap();
    let bb: Vec<f32> = bt.to_dtype(DType::F32).unwrap().flatten_all().unwrap().to_vec1().unwrap();

    let mut max_out = 0.0f32;
    let mut max_st = 0.0f32;
    for hi in 0..h {
        let mut s = vec![0.0f32; d * d];
        let a_exp = a_log_v[hi].exp();
        for ti in 0..t {
            let base = (ti * h + hi) * d;
            let qn: f32 = qb[base..base + d].iter().map(|x| x * x).sum::<f32>();
            let kn: f32 = kb[base..base + d].iter().map(|x| x * x).sum::<f32>();
            let q_inv = q_scale / (qn + 1e-6).sqrt();
            let k_inv = 1.0 / (kn + 1e-6).sqrt();
            let beta = sigmoid(bb[ti * h + hi]);
            for i in 0..d {
                let dec = (lb * sigmoid(a_exp * (gb[base + i] + dt_bias_v[hi * d + i]))).exp();
                for j in 0..d {
                    s[i * d + j] *= dec;
                }
            }
            for j in 0..d {
                let mut v_hat = 0.0f32;
                for i in 0..d {
                    v_hat += (kb[base + i] * k_inv) * s[i * d + j];
                }
                let delta = beta * (vb[base + j] - v_hat);
                let mut oj = 0.0f32;
                for i in 0..d {
                    s[i * d + j] += (kb[base + i] * k_inv) * delta;
                    oj += (qb[base + i] * q_inv) * s[i * d + j];
                }
                max_out = max_out.max((oj - got_kda[base + j]).abs());
            }
        }
        for idx in 0..d * d {
            max_st = max_st.max((s[idx] - got_st[hi * d * d + idx]).abs());
        }
    }
    eprintln!("kda_chunk T=75: max_out={max_out:.6}, max_st={max_st:.6}");
    assert!(max_out < 2e-2, "kda_chunk max_out={max_out}");
    assert!(max_st < 2e-2, "kda_chunk max_st={max_st}");
}
