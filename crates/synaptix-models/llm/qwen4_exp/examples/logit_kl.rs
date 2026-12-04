//! Сравнение бандлов Qwen4Exp по логитам (см. `synaptix_llm_common::logit_eval`).
//!
//!   logit_kl <bundle.syn> <текст.txt> --save <ref.bin> [токенов]   — эталон
//!   logit_kl <bundle.syn> <текст.txt> --ref  <ref.bin> [токенов]   — сравнение
//!
//! `LOGIT_KL_PRECISION=bf16|mxfp8|nvfp4` (по умолчанию nvfp4) — точность
//! весов, которых нет в бандле готовыми (каталог HF: `bf16` — эталон без кванта);
//! `LOGIT_KL_HEAD`, `LOGIT_KL_EMBED` — отдельно для головы и эмбеддинга;
//! `LOGIT_KL_KV=mxfp8|f16|bf16` — тип KV-кэша.

use synaptix_core::device::Device;
use synaptix_core::precision::PrecisionConfig;
use synaptix_llm_common::logit_eval;
use synaptix_llm_qwen4_exp::Qwen4ExpPipeline;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    synaptix_kernels_cpu::ensure_registered();
    synaptix_kernels_cuda::ensure_registered();
    let args: Vec<String> = std::env::args().collect();
    logit_eval::cli(&args, &|bundle, limit| {
        let p = std::rc::Rc::new(Qwen4ExpPipeline::load_with_precision(bundle, Device::Cuda(0), precision(), Some(limit + 64))?);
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

fn precision() -> PrecisionConfig {
    let mut p = base_precision();
    let dt = |v: &str| synaptix_core::precision::parse_dtype(v);
    if let Some(d) = std::env::var("LOGIT_KL_HEAD").ok().as_deref().and_then(dt) {
        p.lm_head = d;
    }
    if let Some(d) = std::env::var("LOGIT_KL_EMBED").ok().as_deref().and_then(dt) {
        p.embed = d;
    }
    if let Some(d) = std::env::var("LOGIT_KL_KV").ok().as_deref().and_then(dt) {
        p.kv = d;
    }
    p
}

fn base_precision() -> PrecisionConfig {
    match std::env::var("LOGIT_KL_PRECISION").as_deref() {
        Ok("bf16") => PrecisionConfig::dense(synaptix_core::dtype::DType::BF16),
        Ok("f16") => PrecisionConfig::dense(synaptix_core::dtype::DType::F16),
        Ok("mxfp8") => PrecisionConfig::mxfp8(),
        _ => PrecisionConfig::nvfp4(),
    }
}
