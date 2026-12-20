//! Сравнение по логитам (`synaptix_llm_common::logit_eval`) для моделей на
//! общем `DecoderModel`: Qwen3, Llama, LFM3, Gemma-3, Muse Glimmer и гибрид
//! (Qwen3.5/3.8, Qwen2.5-часть Audio Flamingo).
//!
//!   decoder_kl <bundle.syn> <текст.txt> --save <ref.bin> [токенов]   — эталон
//!   decoder_kl <bundle.syn> <текст.txt> --ref  <ref.bin> [токенов]   — сравнение
//!
//! Флаги: `--compute bf16|f16` (по умолчанию bf16), `--kv bf16|f16|mxfp8`
//! (по умолчанию как счёт), `--precision mxfp8|nvfp4` — квант плотных весов при
//! загрузке (по умолчанию нет: веса как записаны в бандле); `--attn`, `--mlp`,
//! `--head`, `--embed` — тип отдельных групп весов. Кусок префилла —
//! `LOGIT_KL_CHUNK` (общий для `logit_eval`): сравнение двух нарезок одного
//! текста — `--save` с одним куском и `--ref` с другим.
//!
//! Профиль фасада здесь не участвует: KV берётся ровно тот, что задан, в том
//! числе MXFP8 при выключенном в фасаде `KV_MXFP8_DISABLED`.

use std::path::Path;

use synaptix::facade::arch::{detect_llm_arch, LlmArch};
use synaptix_core::device::Device;
use synaptix_core::precision::{parse_dtype, PrecisionConfig};
use synaptix_core::tensor::Tensor;
use synaptix_llm_common::logit_eval;
use synaptix_llm_common::model::DecoderModel;
use synaptix_tokenizer::hf::HfTokenizer;
use synaptix_tokenizer::Tokenizer;

type Error = Box<dyn std::error::Error>;

fn take_flag(args: &mut Vec<String>, name: &str) -> Option<String> {
    let i = args.iter().position(|a| a == name)?;
    let v = args.get(i + 1).cloned();
    args.drain(i..(i + 2).min(args.len()));
    v
}

/// Модель и токенизатор пайплайна, собранного под точность `p`.
fn load(path: &Path, p: PrecisionConfig, cap: usize) -> Result<(DecoderModel, HfTokenizer, usize), Error> {
    let dev = Device::Cuda(0);
    let cap = Some(cap);
    Ok(match detect_llm_arch(path)? {
        LlmArch::Qwen3 => {
            let x = synaptix_llm_qwen3::pipeline::Qwen3Pipeline::load_with_precision(path, dev, p, cap)?;
            let v = x.config.vocab_size;
            (x.model, x.tokenizer, v)
        }
        LlmArch::Llama => {
            let x = synaptix_llm_llama::pipeline::LlamaPipeline::load_with_precision(path, dev, p, cap)?;
            let v = x.config.vocab_size;
            (x.model, x.tokenizer, v)
        }
        LlmArch::Lfm3 => {
            let x = synaptix_llm_lfm3::pipeline::Lfm3Pipeline::load_with_precision(path, dev, p, cap)?;
            let v = x.config.vocab_size;
            (x.model, x.tokenizer, v)
        }
        LlmArch::Gemma3 => {
            let x = synaptix_llm_gemma3::pipeline::GemmaPipeline::load_with_precision(path, dev, p, cap)?;
            let v = x.config.vocab_size;
            (x.model, x.tokenizer, v)
        }
        LlmArch::Hybrid => {
            let x = synaptix_llm_qwen3_next_hybrid::pipeline::HybridPipeline::load_with_precision(path, dev, p, cap)?;
            let v = x.config.vocab_size;
            (x.model, x.tokenizer, v)
        }
        LlmArch::MuseGlimmer => {
            let x = synaptix_llm_muse_glimmer::MusePipeline::load_with_precision(path, dev, p, cap)?;
            let v = x.config.vocab_size;
            (x.model, x.tokenizer, v)
        }
        a => return Err(format!("decoder_kl: архитектура {a:?} не на общем DecoderModel").into()),
    })
}

fn main() -> Result<(), Error> {
    synaptix_kernels_cpu::ensure_registered();
    synaptix_kernels_cuda::ensure_registered();
    let mut args: Vec<String> = std::env::args().collect();
    let dt = |v: Option<String>, what: &str| -> Result<Option<_>, Error> {
        v.map(|s| parse_dtype(&s).ok_or_else(|| format!("{what}: тип {s}").into())).transpose()
    };
    let compute = dt(take_flag(&mut args, "--compute"), "--compute")?.unwrap_or(synaptix_core::dtype::DType::BF16);
    let kv = dt(take_flag(&mut args, "--kv"), "--kv")?.unwrap_or(compute);
    let mut prec = match take_flag(&mut args, "--precision").as_deref() {
        Some("mxfp8") => PrecisionConfig::mxfp8(),
        Some("nvfp4") => PrecisionConfig::nvfp4(),
        _ => PrecisionConfig::dense(compute),
    };
    prec.compute = compute;
    for (flag, slot) in [("--attn", 0), ("--mlp", 1), ("--head", 2), ("--embed", 3)] {
        if let Some(d) = dt(take_flag(&mut args, flag), flag)? {
            match slot {
                0 => prec.attn_w = d,
                1 => prec.mlp_w = d,
                2 => prec.lm_head = d,
                _ => prec.embed = d,
            }
        }
    }
    prec.kv = kv;
    eprintln!("точность {prec:?}");
    logit_eval::cli(&args, &|bundle, limit| {
        let (model, tok, vocab) = load(bundle, prec, limit + 64)?;
        let model = std::rc::Rc::new(model);
        if model.kv_all_dense() && matches!(kv, synaptix_core::dtype::DType::MXFP8 | synaptix_core::dtype::DType::NVFP4) {
            eprintln!("внимание: ни один слой не держит квантованный KV {kv:?} (голова/окно/flash)");
        }
        let mut cache = model.make_kv_cache(1, limit + 8)?;
        let dev = Device::Cuda(0);
        Ok((
            Box::new(move |ids: &[u32]| -> Result<Tensor, Error> {
                let t = Tensor::from_vec(ids.to_vec(), vec![1usize, ids.len()], dev)?;
                Ok(synaptix_core::grad::no_grad(|| -> Result<Tensor, Error> {
                    let h = model.forward_trunk(&t, &mut cache)?;
                    Ok(model.heads_all(&h)?)
                })?)
            }),
            Box::new(move |t: &str| Ok(tok.encode(t, true)?.ids)),
            vocab,
        ))
    })
}
