//! Заводской ModelOpt NVFP4 в бандле: деквант весов движком (тайловые шкалы,
//! склейка q|gate, общий множитель) против декванта оригинала.
//!
//! `SYN_MUSE15_BUNDLE=<бандл .syn> SYN_MUSE15_ORIGIN=<каталог NVFP4> cargo test
//! -p synaptix-llm-muse-glimmer --test modelopt_weights -- --nocapture`

use synaptix_core::device::Device;
use synaptix_core::dtype::DType;
use synaptix_core::tensor::Tensor;
use synaptix_io::weights::safetensors::{scan_shards, SafetensorsLoader};
use synaptix_llm_common::WeightSource;
use synaptix_llm_muse_glimmer::MuseWeights;

fn origin_dequant(l: &SafetensorsLoader, base: &str) -> (Vec<f32>, usize, usize) {
    let (p, _, shape) = l.raw_bytes(&format!("{base}.weight")).unwrap();
    let (s, _, _) = l.raw_bytes(&format!("{base}.weight_scale")).unwrap();
    let (g, _, _) = l.raw_bytes(&format!("{base}.weight_scale_2")).unwrap();
    let g = f32::from_le_bytes([g[0], g[1], g[2], g[3]]);
    let (n, k) = (shape[0], shape[1] * 2);
    // nvfp4_ct: вес = e2m1 · шкала / global — у ModelOpt global = 1 / scale_2.
    (synaptix_core::quant::nvfp4_ct::dequant(p, s, 1.0 / g, n, k), n, k)
}

fn ours(w: &MuseWeights, key: &str) -> Vec<f32> {
    let q = WeightSource::quant(w, key, Device::Cuda(0)).expect("квант-вес в бандле").expect("загрузка");
    q.dequantize(DType::BF16)
        .and_then(|t| t.to_dtype(DType::F32))
        .and_then(|t| t.flatten_all())
        .and_then(|t| t.to_vec1::<f32>())
        .unwrap()
}

fn check(name: &str, a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len(), "{name}: размер");
    let mut worst = 0f32;
    let mut scale = 0f32;
    for (x, y) in a.iter().zip(b) {
        worst = worst.max((x - y).abs() / y.abs().max(1e-30).max(1e-6));
        scale = scale.max(y.abs());
    }
    let rel_max = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max) / scale;
    println!("{name}: {} значений, max|Δ|/max|w| = {rel_max:.2e}", a.len());
    // BF16-округление: 2^-8 относительной.
    assert!(rel_max < 1e-2, "{name}: расхождение {rel_max}");
    let _ = worst;
}

#[test]
fn modelopt_nvfp4_matches_origin() {
    let (Ok(bundle), Ok(origin)) = (std::env::var("SYN_MUSE15_BUNDLE"), std::env::var("SYN_MUSE15_ORIGIN")) else { return };
    synaptix_kernels_cpu::ensure_registered();
    synaptix_kernels_cuda::ensure_registered();
    let w = MuseWeights::load(&bundle, Device::Cuda(0), DType::BF16).unwrap();
    let l = SafetensorsLoader::open_sharded(&scan_shards(std::path::Path::new(&origin)).unwrap()).unwrap();
    let lm = "model.language_model";

    // q|gate склеены по головам.
    let (q, _, k) = origin_dequant(&l, &format!("{lm}.layers.0.self_attn.q_proj"));
    let (g, _, _) = origin_dequant(&l, &format!("{lm}.layers.0.self_attn.gate_proj"));
    let hd = w.config.head_dim;
    let mut fused = Vec::with_capacity(q.len() * 2);
    for h in 0..w.config.num_attention_heads {
        fused.extend_from_slice(&q[h * hd * k..(h + 1) * hd * k]);
        fused.extend_from_slice(&g[h * hd * k..(h + 1) * hd * k]);
    }
    check("layers.0 q|gate", &ours(&w, "model.layers.0.self_attn.q_proj.weight"), &fused);
    for (key, base) in [
        ("model.layers.0.self_attn.k_proj.weight", format!("{lm}.layers.0.self_attn.k_proj")),
        ("model.layers.17.self_attn.o_proj.weight", format!("{lm}.layers.17.self_attn.o_proj")),
        ("model.layers.51.mlp.down_proj.weight", format!("{lm}.layers.51.mlp.down_proj")),
        ("model.layers.30.mlp.gate_proj.weight", format!("{lm}.layers.30.mlp.gate_proj")),
        ("lm_head.weight", "lm_head".to_string()),
    ] {
        let (r, _, _) = origin_dequant(&l, &base);
        check(key, &ours(&w, key), &r);
    }

    // Эмбеддинг: строки gather'ом NVFP4-таблицы с множителем.
    let (emb, _, k) = origin_dequant(&l, &format!("{lm}.embed_tokens"));
    let q = WeightSource::quant(&w, "model.embed_tokens.weight", Device::Cuda(0)).unwrap().unwrap();
    let ids: Vec<u32> = vec![0, 1, 200000, 12345, 202047, 129, 130];
    let t = Tensor::from_vec(ids.clone(), vec![ids.len()], Device::Cuda(0)).unwrap();
    let got = q.embed_gather(&t).and_then(|t| t.to_dtype(DType::F32)).and_then(|t| t.flatten_all()).and_then(|t| t.to_vec1::<f32>()).unwrap();
    let want: Vec<f32> = ids.iter().flat_map(|&i| emb[i as usize * k..(i as usize + 1) * k].to_vec()).collect();
    check("embed_gather", &got, &want);
    // Та же таблица после перемешивания (сырые коды освобождены).
    q.ensure_shuffled().unwrap();
    let got = q.embed_gather(&t).and_then(|t| t.to_dtype(DType::F32)).and_then(|t| t.flatten_all()).and_then(|t| t.to_vec1::<f32>()).unwrap();
    check("embed_gather (перемешанная)", &got, &want);
}
