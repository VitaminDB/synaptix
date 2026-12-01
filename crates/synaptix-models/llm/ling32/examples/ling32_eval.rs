use std::path::PathBuf;
use std::time::Instant;

use synaptix_core::device::Device;
use synaptix_core::dtype::DType;
use synaptix_llm_ling32::{Ling32Pipeline, Ling32Weights};

fn compare_bundles(a_path: &PathBuf, b_path: &PathBuf, dev: Device) -> Result<(), Box<dyn std::error::Error>> {
    let wa = Ling32Weights::open(a_path)?;
    let wb = Ling32Weights::open(b_path)?;
    let names = [
        "lm_head.weight",
        "model.layers.2.attention.q_proj.weight",
        "model.layers.2.attention.o_proj.weight",
        "model.layers.5.attention.q_proj.weight",
        "model.layers.5.attention.kv_b_proj.weight",
        "model.layers.2.mlp.shared_experts.gate_proj.weight",
    ];
    for name in names {
        let qa = wa.bundle.load_quant(name, dev).transpose()?;
        let qb = wb.bundle.load_quant(name, dev).transpose()?;
        if let (Some(qa), Some(qb)) = (qa, qb) {
            let da = qa.dequantize(DType::BF16)?.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
            let db = qb.dequantize(DType::BF16)?.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
            let (mut dot, mut na, mut nb, mut maxd) = (0.0f64, 0.0f64, 0.0f64, 0.0f32);
            for (&x, &y) in da.iter().zip(&db) {
                dot += (x as f64) * (y as f64);
                na += (x as f64) * (x as f64);
                nb += (y as f64) * (y as f64);
                maxd = maxd.max((x - y).abs());
            }
            let cos = dot / (na.sqrt() * nb.sqrt() + 1e-12);
            let rel = (na + nb - 2.0 * dot).max(0.0).sqrt() / (na.sqrt() + 1e-12);
            println!("{name:52} ({:?} vs {:?}): cos={cos:.6} rel_l2={rel:.5} max_diff={maxd:.5}", qa.dtype(), qb.dtype());
        }
    }
    for (base, alpha_name) in [
        ("model.layers.2.mlp.experts.gate_up_proj", "model.layers.2.mlp.experts.gate_up_proj_alpha"),
        ("model.layers.2.mlp.experts.down_proj", "model.layers.2.mlp.experts.down_proj_alpha"),
        ("model.layers.20.mlp.experts.gate_up_proj", "model.layers.20.mlp.experts.gate_up_proj_alpha"),
        ("model.layers.20.mlp.experts.down_proj", "model.layers.20.mlp.experts.down_proj_alpha"),
    ] {
        let aa: Vec<f32> = wa.tensor(alpha_name, Device::Cpu, DType::F32)?.to_vec1()?;
        let ab: Vec<f32> = wb.tensor(alpha_name, Device::Cpu, DType::F32)?.to_vec1()?;
        let qa = wa.bundle.load_quant_expert(base, 0, dev).transpose()?.unwrap();
        let qb = wb.bundle.load_quant_expert(base, 0, dev).transpose()?.unwrap();
        let da = qa.dequantize(DType::BF16)?.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        let db = qb.dequantize(DType::BF16)?.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        let (mut dot, mut na, mut nb, mut maxd) = (0.0f64, 0.0f64, 0.0f64, 0.0f32);
        for (&x, &y) in da.iter().zip(&db) {
            let xa = x * aa[0];
            let yb = y * ab[0];
            dot += (xa as f64) * (yb as f64);
            na += (xa as f64) * (xa as f64);
            nb += (yb as f64) * (yb as f64);
            maxd = maxd.max((xa - yb).abs());
        }
        let cos = dot / (na.sqrt() * nb.sqrt() + 1e-12);
        let rel = (na + nb - 2.0 * dot).max(0.0).sqrt() / (na.sqrt() + 1e-12);
        println!("{base:52} E0 (a={:.2e} vs {:.2e}): cos={cos:.6} rel_l2={rel:.5} max_diff={maxd:.5}", aa[0], ab[0]);
    }
    if let Ok(cal) = synaptix_core::quant::calib::load(std::path::Path::new("/home/master/Storage/Нейросети/Модели/datasets/calib/ling32-calib.safetensors")) {
        let shards = synaptix_io::weights::safetensors::scan_shards(std::path::Path::new("/home/master/Storage/Нейросети/Модели/_hf/Ling-3.2-air"))?;
        let hf = synaptix_io::weights::safetensors::SafetensorsLoader::open_sharded(&shards)?;
        for l in [2usize, 20] {
            let base = format!("model.layers.{l}.mlp.experts.gate_up_proj");
            let alpha_name = format!("{base}_alpha");
            let g_raw = hf.raw_bytes(&format!("model.layers.{l}.mlp.experts.0.gate_proj.weight")).unwrap();
            let gs_raw = hf.raw_bytes(&format!("model.layers.{l}.mlp.experts.0.gate_proj.weight_scale_inv")).unwrap();
            let u_raw = hf.raw_bytes(&format!("model.layers.{l}.mlp.experts.0.up_proj.weight")).unwrap();
            let us_raw = hf.raw_bytes(&format!("model.layers.{l}.mlp.experts.0.up_proj.weight_scale_inv")).unwrap();
            let deq_fp8 = |raw: &[u8], sraw: &[u8], n: usize, k: usize, sk: usize| -> Vec<f32> {
                let sc = unsafe { std::slice::from_raw_parts(sraw.as_ptr() as *const f32, sraw.len() / 4) };
                let mut o = vec![0f32; n * k];
                for r in 0..n {
                    for c in 0..k {
                        o[r * k + c] = synaptix_core::quant::nvfp4_ct::e4m3_to_f32(raw[r * k + c]) * sc[(r / 128) * sk + (c / 128)];
                    }
                }
                o
            };
            let mut w_hf = deq_fp8(g_raw.0, gs_raw.0, 768, 2560, gs_raw.2[1]);
            w_hf.extend_from_slice(&deq_fp8(u_raw.0, us_raw.0, 768, 2560, us_raw.2[1]));
            let aa: Vec<f32> = wa.tensor(&alpha_name, Device::Cpu, DType::F32)?.to_vec1()?;
            let ab: Vec<f32> = wb.tensor(&alpha_name, Device::Cpu, DType::F32)?.to_vec1()?;
            let da: Vec<f32> = wa.bundle.load_quant_expert(&base, 0, dev).transpose()?.unwrap().dequantize(DType::BF16)?.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?;
            let db: Vec<f32> = wb.bundle.load_quant_expert(&base, 0, dev).transpose()?.unwrap().dequantize(DType::BF16)?.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?;
            let h = &cal[&format!("{base}@gram")];
            let ht = synaptix_core::tensor::Tensor::from_slice(h, &[2560, 2560], dev)?;
            let ea: Vec<f32> = w_hf.iter().zip(&da).map(|(r, q)| r - q * aa[0]).collect();
            let eb: Vec<f32> = w_hf.iter().zip(&db).map(|(r, q)| r - q * ab[0]).collect();
            let eat = synaptix_core::tensor::Tensor::from_slice(&ea, &[1536, 2560], dev)?;
            let ebt = synaptix_core::tensor::Tensor::from_slice(&eb, &[1536, 2560], dev)?;
            let wht = synaptix_core::tensor::Tensor::from_slice(&w_hf, &[1536, 2560], dev)?;
            let loss = |e: &synaptix_core::tensor::Tensor| -> Result<f32, Box<dyn std::error::Error>> {
                let eh = e.matmul(&ht)?;
                let prod = eh.mul(e)?.sum_all()?.to_device(Device::Cpu)?.flatten_all()?.to_vec1::<f32>()?[0];
                Ok(prod)
            };
            let lref = loss(&wht)?;
            let la = loss(&eat)?;
            let lb = loss(&ebt)?;
            let wmse_a: f64 = ea.iter().map(|&v| (v as f64) * (v as f64)).sum();
            let wmse_b: f64 = eb.iter().map(|&v| (v as f64) * (v as f64)).sum();
            println!("L{l:02} E0 H-loss: OLD={la:.6} ({:.3}%) | NEW(0.01)={lb:.6} ({:.3}%) | W-MSE: OLD={wmse_a:.4} NEW={wmse_b:.4}", 100.0 * la / lref, 100.0 * lb / lref);
            let amax = w_hf.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            let g1 = amax / (6.0 * 448.0);
            let ws1: Vec<f32> = w_hf.iter().map(|v| v / g1).collect();
            let imp0 = cal.get(&format!("{base}#0")).map(|v| v.as_slice());
            let deq_nv = |p: Vec<u8>, s: Vec<u8>| -> Result<Vec<f32>, Box<dyn std::error::Error>> {
                let mut out = vec![0f32; 1536 * 2560];
                for r in 0..1536 {
                    synaptix_kernels_cpu::quant::dequant::nvfp4_dequant_row(&p[r * 1280..(r + 1) * 1280], &s, r, 2560, &mut out[r * 2560..(r + 1) * 2560]);
                }
                Ok(out)
            };
            let (ps, ss) = synaptix_llm_ling32::convert::gptq::search_nvfp4_gpu(&ws1, 1536, 2560, imp0, dev)?;
            let ds = deq_nv(ps, ss)?;
            let es: Vec<f32> = w_hf.iter().zip(&ds).map(|(r, q)| r - q * g1).collect();
            let ls = loss(&synaptix_core::tensor::Tensor::from_slice(&es, &[1536, 2560], dev)?)?;
            let wmse_s: f64 = es.iter().map(|&v| (v as f64) * (v as f64)).sum();
            println!("L{l:02} E0 search-only: H-loss={ls:.6} ({:.3}%) | W-MSE={wmse_s:.4}", 100.0 * ls / lref);
            for damp in [0.05f64, 0.1, 0.25] {
                let g = (amax * 1.05) / (6.0 * 448.0);
                let ws: Vec<f32> = w_hf.iter().map(|v| v / g).collect();
                let tr = synaptix_llm_ling32::convert::gptq::build_transfers(h, 2560, damp, dev)?;
                let (pg, sg) = synaptix_llm_ling32::convert::gptq::gptq_nvfp4_gpu(&ws, 1536, 2560, imp0, &tr, dev)?;
                let dg = deq_nv(pg, sg)?;
                let eg: Vec<f32> = w_hf.iter().zip(&dg).map(|(r, q)| r - q * g).collect();
                let lg = loss(&synaptix_core::tensor::Tensor::from_slice(&eg, &[1536, 2560], dev)?)?;
                let wmse_g: f64 = eg.iter().map(|&v| (v as f64) * (v as f64)).sum();
                println!("L{l:02} E0 GPTQ(d={damp:.2}): H-loss={lg:.6} ({:.3}%) | W-MSE={wmse_g:.4}", 100.0 * lg / lref);
            }
        }
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        return Err("usage: ling32_eval <bundle.syn> <eval.txt> [--tokens N] [--chunk C] | --compare <a.syn> <b.syn>".into());
    }
    synaptix_kernels_cpu::ensure_registered();
    synaptix_kernels_cuda::ensure_registered();
    let dev = Device::Cuda(0);

    if args[1] == "--compare" && args.len() >= 4 {
        return compare_bundles(&PathBuf::from(&args[2]), &PathBuf::from(&args[3]), dev);
    }
    if args[1] == "--mix" && args.len() >= 5 {
        let text = String::from_utf8_lossy(&std::fs::read(&args[4])?).into_owned();
        let max_tokens: usize = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(1024);
        let pipe = Ling32Pipeline::load_mixed(&args[2], &args[3], dev, Some(max_tokens + 64))?;
        let mut ids = pipe.encode(&text)?;
        if ids.len() > max_tokens {
            ids.truncate(max_tokens);
        }
        let mut cache = pipe.new_cache()?;
        let n = ids.len() - 1;
        let v = pipe.config().text.vocab_size;
        let t0 = Instant::now();
        let mut nll = 0.0f64;
        let mut pos = 0usize;
        while pos < n {
            let len = (n - pos).min(512);
            let logits = pipe.model.forward_all_logits(&ids[pos..pos + len], &mut cache)?;
            let host: Vec<f32> = logits.flatten_all()?.to_vec1::<f32>()?;
            for r in 0..len {
                let row = &host[r * v..(r + 1) * v];
                let target = ids[pos + r + 1] as usize;
                let mut m = f32::NEG_INFINITY;
                for &x in row { if x > m { m = x; } }
                let mut sum = 0.0f64;
                for &x in row { sum += ((x - m) as f64).exp(); }
                nll -= (row[target] - m) as f64 - sum.ln();
            }
            pos += len;
        }
        let ppl = (nll / n as f64).exp();
        println!("MIX dense={} exp={}: tokens={n}, nll={:.5}, ppl={ppl:.4}, time={:.1}s", args[2], args[3], nll / n as f64, t0.elapsed().as_secs_f64());
        return Ok(());
    }

    let bundle = PathBuf::from(&args[1]);
    let text = String::from_utf8_lossy(&std::fs::read(&args[2])?).into_owned();
    let mut max_tokens: usize = 1024;
    let mut chunk_size: usize = 256;
    let mut i = 3;
    while i < args.len() {
        if i + 1 >= args.len() {
            return Err(format!("missing value for {}", args[i]).into());
        }
        let v: usize = args[i + 1].parse()?;
        match args[i].as_str() {
            "--tokens" => max_tokens = v,
            "--chunk" => chunk_size = v,
            other => return Err(format!("unknown arg: {other}").into()),
        }
        i += 2;
    }

    let pipe = Ling32Pipeline::load(&bundle, dev, Some(max_tokens + 64))?;
    let mut ids = pipe.encode(&text)?;
    if ids.len() > max_tokens {
        ids.truncate(max_tokens);
    }
    if ids.len() < 2 {
        return Err("need at least 2 tokens".into());
    }
    let n = ids.len() - 1;
    let v = pipe.config().text.vocab_size;
    let mut cache = pipe.new_cache()?;

    let t0 = Instant::now();
    let mut nll = 0.0f64;
    let mut tail_nll = 0.0f64;
    let mut tail_cnt = 0usize;
    let tail_start = n.saturating_sub(n / 4);
    let mut pos = 0usize;
    while pos < n {
        let len = (n - pos).min(chunk_size);
        let logits = pipe.model.forward_all_logits(&ids[pos..pos + len], &mut cache)?;
        let host: Vec<f32> = logits.flatten_all()?.to_vec1::<f32>()?;
        let mut cnll = 0.0f64;
        for r in 0..len {
            let row = &host[r * v..(r + 1) * v];
            let target = ids[pos + r + 1] as usize;
            let mut m = f32::NEG_INFINITY;
            for &x in row {
                if x > m {
                    m = x;
                }
            }
            let mut sum = 0.0f64;
            for &x in row {
                sum += ((x - m) as f64).exp();
            }
            let lp = -((row[target] - m) as f64 - sum.ln());
            nll += lp;
            cnll += lp;
            if pos + r >= tail_start {
                tail_nll += lp;
                tail_cnt += 1;
            }
        }
        eprintln!(
            "  chunk {pos}..{}: ppl={:.4} (zc={}/{})",
            pos + len,
            (cnll / len as f64).exp(),
            pipe.model.zc_active_layers(),
            pipe.model.moe_layer_count()
        );
        pos += len;
    }
    let dt = t0.elapsed().as_secs_f64();
    let mean_nll = nll / n as f64;
    let ppl = mean_nll.exp();
    let tail_ppl = (tail_nll / tail_cnt.max(1) as f64).exp();
    println!(
        "eval {}: tokens={n}, nll={mean_nll:.5}, ppl={ppl:.4}, tail_ppl(last {tail_cnt})={tail_ppl:.4}, time={dt:.2}s ({:.1} tok/s), zc={}/{}",
        bundle.display(),
        n as f64 / dt,
        pipe.model.zc_active_layers(),
        pipe.model.moe_layer_count(),
    );
    Ok(())
}
