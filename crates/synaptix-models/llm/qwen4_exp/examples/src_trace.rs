//! Где расходятся две загрузки одной модели (например каталог HF и бандл):
//! послойное относительное расхождение скрытых состояний на одном тексте.
//!
//!   src_trace <модель A> <модель B> <текст.txt> [токенов, 64]
//!
//! `--precision bf16|f16|mxfp8|nvfp4` — точность весов, которых нет в
//! источнике готовыми (как у `logit_kl`).

use std::collections::BTreeMap;
use std::path::PathBuf;

use synaptix_core::device::Device;
use synaptix_core::dtype::DType;
use synaptix_core::precision::PrecisionConfig;
use synaptix_core::tensor::Tensor;
use synaptix_llm_qwen4_exp::Qwen4ExpPipeline;

type Trace = BTreeMap<String, Vec<f32>>;

fn host(t: &Tensor) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
    Ok(t.to_device(Device::Cpu)?.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?)
}

fn rel(a: &[f32], b: &[f32]) -> f64 {
    let num: f64 = a.iter().zip(b).map(|(x, y)| ((x - y) as f64).powi(2)).sum();
    let den: f64 = a.iter().map(|x| (*x as f64).powi(2)).sum();
    (num / den.max(1e-30)).sqrt()
}

fn run(path: &str, text: &str, n: usize, prec: PrecisionConfig) -> Result<(Vec<u32>, Trace), Box<dyn std::error::Error>> {
    let p = Qwen4ExpPipeline::load_with_precision(&PathBuf::from(path), Device::Cuda(0), prec, Some(n + 64))?;
    let ids: Vec<u32> = p.encode(text)?.into_iter().take(n).collect();
    let mut cache = p.make_cache(n + 8)?;
    let (logits, tr) = p.model.forward_traced(&ids, &mut cache, true)?;
    let mut out = Trace::new();
    for (k, t) in tr {
        out.insert(k, host(&t)?);
    }
    out.insert("logits".into(), host(&logits)?);
    Ok((ids, out))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut a: Vec<String> = std::env::args().collect();
    let prec = precision_named(take_flag(&mut a, "--precision").as_deref());
    if a.len() < 4 {
        return Err("usage: src_trace <модель A> <модель B> <текст> [токенов]".into());
    }
    synaptix_kernels_cpu::ensure_registered();
    synaptix_kernels_cuda::ensure_registered();
    let text = String::from_utf8_lossy(&std::fs::read(&a[3])?).into_owned();
    let n: usize = a.get(4).and_then(|s| s.parse().ok()).unwrap_or(64);
    let (ia, ta) = run(&a[1], &text, n, prec)?;
    let (ib, tb) = run(&a[2], &text, n, prec)?;
    if ia != ib {
        println!("токены различаются: A {} шт., B {} шт.", ia.len(), ib.len());
    }
    let mut keys: Vec<&String> = ta.keys().collect();
    let idx = |k: &str| -> (usize, usize) {
        let num = k.rsplit('_').next().and_then(|s| s.parse().ok()).unwrap_or(usize::MAX);
        let ord = if k.starts_with("in_") { 0 } else if k.starts_with("mixer") { 1 } else { 2 };
        (num, ord)
    };
    keys.sort_by_key(|k| idx(k));
    for k in keys {
        match tb.get(k) {
            Some(b) if b.len() == ta[k].len() => println!("{k:24} {:.5}", rel(&ta[k], b)),
            Some(b) => println!("{k:24} размер {} против {}", ta[k].len(), b.len()),
            None => println!("{k:24} нет в B"),
        }
    }
    Ok(())
}

/// Забрать из аргументов `--имя значение` (переменные окружения не используем).
fn take_flag(args: &mut Vec<String>, name: &str) -> Option<String> {
    let i = args.iter().position(|a| a == name)?;
    if i + 1 >= args.len() {
        return None;
    }
    let v = args.remove(i + 1);
    args.remove(i);
    Some(v)
}

fn precision_named(name: Option<&str>) -> PrecisionConfig {
    match name {
        Some("bf16") => PrecisionConfig::dense(synaptix_core::dtype::DType::BF16),
        Some("f16") => PrecisionConfig::dense(synaptix_core::dtype::DType::F16),
        Some("mxfp8") => PrecisionConfig::mxfp8(),
        _ => PrecisionConfig::nvfp4(),
    }
}
