//! `synaptix quantize` — квантование и перекодировка модели в `.syn`.
//!
//! Источник — `.syn` (плотный или уже квантованный NVFP4/MXFP8/SQ), `.gguf`
//! (блоки ggml) или каталог HF (safetensors BF16/F16/F32 или FP8 с блочными
//! масштабами): из каталога бандл пишется сразу, без промежуточного
//! `synaptix convert`. Матрицы attn/mlp/экспертов/головы деквантуются на
//! карте в F16 и кодируются целевым форматом (`Tensor::quantize_to`),
//! остальные тензоры и файлы копируются как есть. Двойной квант из уже
//! квантованного источника — осознанный выбор (`--keep-quant` его отключает).

use std::path::PathBuf;
use std::sync::Arc;

use synaptix_core::device::Device;
use synaptix_core::dtype::DType;
use synaptix_core::precision::parse_dtype;
use synaptix_io::weights::transcode::TranscodeSpec;

pub struct QuantizeArgs {
    pub input: PathBuf,
    pub output: PathBuf,
    pub format: String,
    pub attn: Option<String>,
    pub lm_head: Option<String>,
    pub embed: Option<String>,
    pub keep_quant: bool,
    pub device: String,
    pub calib: Option<PathBuf>,
    /// `auto` | `on` | `off` — компенсация ошибки (блочный GPTQ).
    pub gptq: String,
    pub origin: Option<PathBuf>,
    pub include: Vec<String>,
    pub vision: Option<String>,
    pub rule: Vec<String>,
    pub policy: Option<String>,
    pub component: Vec<String>,
    pub plan: bool,
    /// Адаптер PEFT (каталог): `α/r · B·A` вмёрживается в матрицы до кванта.
    pub lora: Option<PathBuf>,
}

/// Поле `config.json` бандла (в т. ч. внутри `text_config`).
fn config_u64(path: &std::path::Path, key: &str) -> Option<u64> {
    let bytes = synaptix_io::weights::syn_bundle::read_model_file(path, "config.json")?;
    let v: serde_json::Value = serde_json::from_slice(&bytes).ok()?;
    let get = |v: &serde_json::Value| v.get(key).and_then(|n| n.as_u64());
    // Языковая часть бывает вложена: `text_config`, `language_config`
    // (MOSS-Audio), `thinker_config.text_config` (Qwen3-Omni).
    get(&v)
        .or_else(|| v.get("text_config").and_then(get))
        .or_else(|| v.get("language_config").and_then(get))
        .or_else(|| v.get("thinker_config").and_then(|t| t.get("text_config")).and_then(get))
}

fn num_layers(path: &std::path::Path) -> Option<usize> {
    config_u64(path, "num_hidden_layers").map(|n| n as usize)
}


/// Пресет `llm`: правила крайних слоёв (первый и последний), общих экспертов
/// и таблиц позиций.
fn llm_rules(path: &std::path::Path) -> Result<Vec<(String, Option<DType>)>, String> {
    let n = num_layers(path).ok_or("--policy llm: нет num_hidden_layers в config.json")?;
    let m = Some(DType::MXFP8);
    // `model.layers.N.` входит и в `model.language_model.layers.N.`, и в
    // `llm.model.layers.N.`, но не в `mtp.layers.0.` — у MTP-слоя эксперты
    // остаются NVFP4, как у прочих (иначе +0,35 ГБ на карте у Qwen3.5-MoE 35B).
    Ok(vec![
        ("model.layers.0.".into(), m),
        (format!("model.layers.{}.", n - 1), m),
        ("shared_expert".into(), m),
        // таблицы, из которых читают строки, — как есть
        ("pos_embed".into(), None),
        ("position_embedding".into(), None),
    ])
}

fn fmt(s: &str, what: &str) -> Result<Option<DType>, String> {
    match s.to_ascii_lowercase().as_str() {
        "none" | "keep" | "-" => Ok(None),
        // Q4_0 ggml: кодируется на CPU, на ARM-процессоре — целочисленный dot (телефон)
        "q4_0" | "q40" => Ok(Some(DType::Ggml(synaptix_core::quant::ggml::GgmlType::Q4_0))),
        // Q4_K ggml (суперблок 256, шкала и минимум на 32): точнее Q4_0 при том же объёме
        "q4_k" | "q4k" => Ok(Some(DType::Ggml(synaptix_core::quant::ggml::GgmlType::Q4K))),
        "q5_k" | "q5k" => Ok(Some(DType::Ggml(synaptix_core::quant::ggml::GgmlType::Q5K))),
        "iq3_s128" | "iq3s128" => Ok(Some(DType::Ggml(synaptix_core::quant::ggml::GgmlType::Iq3S128))),
        other => match parse_dtype(other) {
            Some(d) if d.is_quantized() && !matches!(d, DType::Ggml(_)) => Ok(Some(d)),
            _ => Err(format!("{what}: `{s}` — ожидается nvfp4 | mxfp8 | sq1…sq8 | q8row | q4_0 | q4_k | q5_k | iq3_s128 | none")),
        },
    }
}

pub fn run(args: QuantizeArgs) -> Result<(), Box<dyn std::error::Error>> {
    let hf_plan = if args.input.is_dir() {
        if args.origin.is_some() {
            return Err("--origin не нужен: источник и так каталог HF".into());
        }
        if args.keep_quant {
            return Err("--keep-quant: в каталоге HF нет квантованных весов".into());
        }
        Some(synaptix_bundle::pack_plan::PackPlan::scan(&args.input)?)
    } else {
        None
    };
    // Пресеты политики. Качество важнее «влезет ли»: размещение — дело
    // движка (оффлоад), чувствительные веса — MXFP8 или как есть.
    //   llm     — MLP/эксперты NVFP4; внимание, эмбеддинг, голова, зрение,
    //             общие эксперты, первый и последний слой — MXFP8;
    //   encoder — текстовые энкодеры и LLM внутри генераторов: всё MXFP8;
    //   dit     — блоки DiT (видео/картинки/аудио): MXFP8 (`--format`
    //             меняет MLP); модуляция/эмбеддеры/выходы и прочие
    //             компоненты (VAE) — как есть.
    let policy = args.policy.clone();
    let llm = policy.as_deref() == Some("llm");
    let mx = || Some("mxfp8".to_string());
    let none = || Some("none".to_string());
    let (main, attn_a, head_a, embed_a, vision_a) = match policy.as_deref() {
        None => (fmt(&args.format, "--format")?.ok_or("--format обязан быть форматом кванта")?, args.attn.clone(), args.lm_head.clone(), args.embed.clone(), args.vision.clone()),
        Some("llm") => (DType::NVFP4, args.attn.clone().or_else(mx), args.lm_head.clone().or_else(mx), args.embed.clone().or_else(mx), args.vision.clone().or_else(mx)),
        Some("encoder") => (DType::MXFP8, args.attn.clone().or_else(mx), args.lm_head.clone().or_else(mx), args.embed.clone().or_else(mx), args.vision.clone().or_else(mx)),
        Some("dit") => {
            // Медиа-модели — MXFP8 целиком (решение владельца: качество).
            let f = if args.format == "sq4" { DType::MXFP8 } else { fmt(&args.format, "--format")?.ok_or("--format")? };
            (f, args.attn.clone().or_else(mx), args.lm_head.clone().or_else(none), args.embed.clone().or_else(none), args.vision.clone())
        }
        Some(p) => return Err(format!("--policy {p}: известны llm | encoder | dit").into()),
    };
    let args = QuantizeArgs { attn: attn_a, lm_head: head_a, embed: embed_a, vision: vision_a, ..args };
    let mut rules: Vec<(String, Option<DType>)> = Vec::new();
    for r in &args.rule {
        let (p, f) = r.rsplit_once('=').ok_or_else(|| format!("--rule `{r}`: ожидается ПОДСТРОКА=ФОРМАТ"))?;
        rules.push((p.to_string(), fmt(f, "--rule")?));
    }
    if llm {
        rules.extend(llm_rules(&args.input)?);
    } else if policy.is_some() {
        // таблицы, из которых читают строки, — как есть
        rules.push(("pos_embed".into(), None));
        rules.push(("position_embedding".into(), None));
    }
    let vision = match &args.vision {
        Some(v) => fmt(v, "--vision")?,
        None => None,
    };
    let attn = match &args.attn {
        Some(a) => fmt(a, "--attn")?,
        None => Some(main),
    };
    // Форматы с кодировщиком на CPU; IQ3_S-128 кодируется на карте.
    let q8 = matches!(main, DType::Q8Row)
        || matches!(main, DType::Ggml(t) if t != synaptix_core::quant::ggml::GgmlType::Iq3S128);
    let lm_head = match &args.lm_head {
        Some(a) => fmt(a, "--lm-head")?,
        None if q8 => None,
        None => Some(main),
    };
    let embed = match &args.embed {
        Some(a) => {
            let d = fmt(a, "--embed")?;
            if matches!(d, Some(DType::NVFP4)) {
                return Err("--embed nvfp4: у NVFP4-таблицы нет gather — используйте mxfp8 или sqN".into());
            }
            d
        }
        None => None,
    };
    let experts = if q8 { None } else { Some(main) };
    let origin = match &args.origin {
        Some(d) => Some(synaptix_io::weights::transcode::Origin(synaptix_io::weights::hf_origin::HfOrigin::open(d)?)),
        None => None,
    };
    let deltas = match &args.lora {
        Some(dir) => {
            let d = synaptix_io::weights::transcode::WeightDeltas::from_peft_dir(dir, None)?;
            println!("  LoRA:       {} ({} матриц)", dir.display(), d.map.len());
            Some(d)
        }
        None => None,
    };
    let spec = TranscodeSpec { attn, mlp: Some(main), experts, lm_head, embed, requant: !args.keep_quant, quantize_dense: true, include: args.include.clone(), vision, rules, components: args.component.clone(), deltas, origin };
    if args.plan {
        let items = match &hf_plan {
            Some(p) => synaptix_io::weights::transcode::plan_hf(p, &spec)?,
            None => synaptix_io::weights::transcode::plan(&args.input, &spec)?,
        };
        let mut g: std::collections::BTreeMap<(String, String, String, String), usize> = Default::default();
        for (c, n, cur, t) in &items {
            let pat: String = n.split('.').map(|p| if p.chars().all(|ch| ch.is_ascii_digit()) { "N" } else { p }).collect::<Vec<_>>().join(".");
            *g.entry((c.clone(), pat, cur.clone(), synaptix_core::precision::dtype_name(*t))).or_default() += 1;
        }
        println!("План {} ({}):", args.input.display(), spec.key());
        for ((c, pat, cur, t), n) in g {
            println!("  {c:<12} {n:>4} × {pat:<60} {cur} → {t}");
        }
        return Ok(());
    }
    let device = if args.device.starts_with("cuda") {
        let ord = args.device.split(':').nth(1).and_then(|s| s.parse().ok()).unwrap_or(0);
        Device::Cuda(ord)
    } else if q8 {
        Device::Cpu
    } else {
        return Err("квантование считается на карте: --device cuda[:N]".into());
    };
    synaptix::init()?;
    if let Some(c) = &args.calib {
        let t = synaptix_core::quant::calib::load(c)?;
        let grams = t.keys().filter(|k| k.ends_with(synaptix_core::quant::calib::GRAM_SUFFIX)).count();
        println!("  калибровка: {} ({} тензоров, матриц связей входов {grams})", c.display(), t.len());
        match args.gptq.as_str() {
            "off" => std::env::set_var("SYN_QUANT_GPTQ", "0"),
            "on" if grams == 0 => return Err("--gptq on: в калибровке нет матриц связей входов (соберите её `synaptix calibrate <модель> <текст.txt>`)".into()),
            "on" | "auto" => {}
            o => return Err(format!("--gptq {o}: auto | on | off").into()),
        }
        println!("  компенсация ошибки: {}", if args.gptq == "off" || grams == 0 { "нет" } else { "да (блочный GPTQ: NVFP4, IQ3_S-128)" });
        synaptix_core::quant::calib::set_table(Some(t));
    } else if args.gptq == "on" {
        return Err("--gptq on требует --calib с матрицами связей входов".into());
    }
    let src_formats = synaptix::facade::arch::bundle_quant_formats(&args.input);
    println!("Quantize {} → {}", args.input.display(), args.output.display());
    println!("  spec:       {}", spec.key());
    if !src_formats.is_empty() {
        let s: Vec<String> = src_formats.iter().map(|(f, n)| format!("{f}×{n}")).collect();
        println!("  источник:   уже квантован ({}) — {}", s.join(", "), if args.keep_quant { "оставляем как есть" } else { "двойной квант" });
    }
    let progress: synaptix_io::weights::transcode::Progress = Arc::new(|done, total, name| {
        eprint!("\r  [{done}/{total}] {name:<70}");
    });
    let report = match &hf_plan {
        Some(p) => synaptix::facade::llm::transcode_hf(p, &args.output, &spec, device, Some(progress))?,
        None => synaptix::facade::llm::transcode_bundle(&args.input, &args.output, &spec, device, Some(progress))?,
    };
    eprintln!();
    println!("Done: {}", args.output.display());
    println!("  тензоров:   {} перекодировано", report.tensors);
    println!("  веса:       {:.2} → {:.2} ГБ", report.bytes_before as f64 / 1e9, report.bytes_after as f64 / 1e9);
    println!("  время:      {:.1} с", report.seconds);
    Ok(())
}
