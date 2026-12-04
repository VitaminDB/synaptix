//! Сравнение бандлов Qwen4Exp по логитам (см. `synaptix_llm_common::logit_eval`).
//!
//!   logit_kl <bundle.syn> <текст.txt> --save <ref.bin> [токенов]   — эталон
//!   logit_kl <bundle.syn> <текст.txt> --ref  <ref.bin> [токенов]   — сравнение
//!
//! Флаги: `--precision bf16|f16|mxfp8|nvfp4` (по умолчанию nvfp4) — точность
//! весов, которых нет в источнике готовыми (каталог HF: `f16` — эталон без
//! кванта); `--head`, `--embed`, `--kv` — тип головы, эмбеддинга, KV-кэша.

use synaptix_core::device::Device;
use synaptix_core::precision::{parse_dtype, PrecisionConfig};
use synaptix_llm_common::logit_eval;
use synaptix_llm_qwen4_exp::Qwen4ExpPipeline;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    synaptix_kernels_cpu::ensure_registered();
    synaptix_kernels_cuda::ensure_registered();
    let mut args: Vec<String> = std::env::args().collect();
    let mut prec = precision_named(take_flag(&mut args, "--precision").as_deref());
    let dt = |v: Option<String>| v.as_deref().and_then(parse_dtype);
    if let Some(d) = dt(take_flag(&mut args, "--head")) {
        prec.lm_head = d;
    }
    if let Some(d) = dt(take_flag(&mut args, "--embed")) {
        prec.embed = d;
    }
    if let Some(d) = dt(take_flag(&mut args, "--kv")) {
        prec.kv = d;
    }
    logit_eval::cli(&args, &|bundle, limit| {
        let p = std::rc::Rc::new(Qwen4ExpPipeline::load_with_precision(bundle, Device::Cuda(0), prec, Some(limit + 64))?);
        let vocab = p.config.vocab_size;
        let mut cache = p.make_cache(limit + 8)?;
        let (pf, pe) = (p.clone(), p);
        Ok((
            Box::new(move |ids: &[u32]| Ok(pf.model.forward(ids, &mut cache)?)),
            Box::new(move |t: &str| Ok(pe.encode(t)?)),
            vocab,
        ))
    })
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
