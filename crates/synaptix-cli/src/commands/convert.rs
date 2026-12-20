use std::path::PathBuf;

use synaptix_bundle::BundleBuilder;

pub struct ConvertArgs {
    pub input: PathBuf,
    pub output: PathBuf,
    pub format: String,
    pub arch: Option<String>,
    pub component: Option<String>,
    pub mmproj: Option<PathBuf>,
    pub dtype: String,
    pub tokenizer: Option<PathBuf>,
    pub id: Option<String>,
    pub sha256: bool,
    pub blake3: bool,
}

pub fn run(args: ConvertArgs) -> Result<(), Box<dyn std::error::Error>> {
    // Каталог HF (шарды + config/tokenizer/…) — тем же планом, что страница
    // пакетов Synthos. Расширение у каталога не смотрим: в `Qwen3.8-27B`
    // точка — часть имени.
    if args.input.is_dir() {
        if is_mistral5_origin(&args.input) {
            return convert_mistral5(&args);
        }
        if synaptix_llm_muse_glimmer::convert::is_modelopt_origin(&args.input) {
            return convert_muse_modelopt(&args);
        }
        return convert_dir_to_syn(&args);
    }
    let from_ext = args.input.extension().and_then(|e| e.to_str()).unwrap_or("");
    let to_ext = args.output.extension().and_then(|e| e.to_str()).unwrap_or("");
    match (from_ext, to_ext) {
        ("safetensors", "syn") => convert_safetensors_to_syn(&args),
        ("gguf", "syn") => convert_gguf_to_syn(&args),
        _ => Err(format!(
            "unsupported conversion: {} → {} (supported: safetensors → syn, gguf → syn)",
            from_ext, to_ext
        ).into()),
    }
}

#[cfg(not(feature = "gguf"))]
fn convert_gguf_to_syn(_args: &ConvertArgs) -> Result<(), Box<dyn std::error::Error>> {
    Err("поддержка GGUF выключена: пересоберите с `--features gguf`".into())
}

#[cfg(feature = "gguf")]
fn convert_gguf_to_syn(args: &ConvertArgs) -> Result<(), Box<dyn std::error::Error>> {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::Arc;
    use synaptix_gguf::{convert_to_syn, ConvertOptions, OutDtype};

    let dtype = match args.dtype.to_ascii_lowercase().as_str() {
        // `auto`/`keep`: квантованные тензоры остаются блоками ggml (манифест
        // `ggml:<тип>`), плавающие — своим типом; `f16` и прочие — деквант.
        "auto" | "keep" => OutDtype::Keep,
        "dequant" => OutDtype::Auto,
        "f16" | "fp16" | "half" => OutDtype::F16,
        "bf16" => OutDtype::BF16,
        "f32" | "fp32" => OutDtype::F32,
        other => return Err(format!("неизвестный --dtype `{other}` (keep|dequant|f16|bf16|f32)").into()),
    };

    let opts = ConvertOptions {
        dtype,
        bundle_id: args.id.clone(),
        mmproj: args.mmproj.clone(),
        tokenizer_json: args.tokenizer.clone(),
        extra_files: Vec::new(),
        sha256: args.sha256,
        blake3: args.blake3,
    };

    println!("Converting {} → {}", args.input.display(), args.output.display());
    if let Some(m) = &args.mmproj {
        println!("  mmproj:     {}", m.display());
    }
    println!("  dtype:      {}", args.dtype);

    let total = Arc::new(AtomicU64::new(0));
    let done = Arc::new(AtomicU64::new(0));
    let last = Arc::new(AtomicU64::new(0));
    let (t, d, l) = (total.clone(), done.clone(), last.clone());
    let cb: synaptix_bundle::ProgressCallback = Arc::new(move |ev| {
        use synaptix_bundle::ProgressEvent as E;
        match ev {
            E::Plan { total_bytes, total_items, payload_bytes } => {
                t.store(total_bytes.max(1), Ordering::Relaxed);
                println!(
                    "  план: {total_items} чанков, payload {:.2} ГБ",
                    payload_bytes as f64 / 1e9
                );
            }
            E::ItemStart { index, name, bytes } => {
                println!("  [{index}] {name} — {:.2} ГБ", bytes as f64 / 1e9);
            }
            E::Bytes { delta } => {
                let cur = d.fetch_add(delta, Ordering::Relaxed) + delta;
                let tot = t.load(Ordering::Relaxed);
                let pct = cur * 100 / tot.max(1);
                if pct > l.load(Ordering::Relaxed) {
                    l.store(pct, Ordering::Relaxed);
                    print!("\r      {pct}% ({:.1}/{:.1} ГБ)", cur as f64 / 1e9, tot as f64 / 1e9);
                    use std::io::Write;
                    let _ = std::io::stdout().flush();
                }
            }
            E::ItemDone { .. } => println!(),
            E::Finalizing => println!("  финализация..."),
            E::Done => {}
        }
    });

    let report = convert_to_syn(&args.input, &args.output, &opts, Some(cb))?;
    println!("Done: {}", report.output.display());
    println!("  arch:       {}", report.arch);
    println!("  bundle_id:  {}", report.bundle_id);
    for (name, n) in &report.components {
        println!("  component {name}: {n} тензоров");
    }
    println!("  files:      {}", report.files.join(", "));
    println!("  payload:    {:.2} ГБ", report.payload_bytes as f64 / 1e9);
    if report.kept_quant > 0 {
        println!("  кванты:     {} тензоров оставлены блоками ggml (quant_manifest.json)", report.kept_quant);
    }
    Ok(())
}

/// Оригинал Mistral 5 (`params.json` с гибридным шаблоном и GDP, веса
/// `consolidated-*`): своя упаковка без переквантования.
fn is_mistral5_origin(dir: &std::path::Path) -> bool {
    std::fs::read(dir.join("params.json"))
        .ok()
        .and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok())
        .is_some_and(|v| v.get("hybrid_layer_pattern").is_some() && v.get("gdp").is_some())
}

fn convert_mistral5(args: &ConvertArgs) -> Result<(), Box<dyn std::error::Error>> {
    use std::sync::atomic::Ordering::Relaxed;
    println!("Converting {} → {} (Mistral 5: заводские MXFP4/MXFP8, без переквантования)", args.input.display(), args.output.display());
    let t0 = std::time::Instant::now();
    let r = synaptix_llm_mistral5::convert::convert(&args.input, &args.output, None)?;
    let s = &r.stats;
    println!("Done: {} за {:.0} с", args.output.display(), t0.elapsed().as_secs_f64());
    println!("  тензоров {}, MXFP8 {}, стопок экспертов MXFP4 {}", r.tensors, r.mxfp8, r.expert_stacks);
    println!("  MXFP8 по заводской шкале (как vLLM): изменилось при округлении {:.1} % значений, насыщено {}", 100.0 * s.off_grid.load(Relaxed) as f64 / s.mxfp8_elems.load(Relaxed).max(1) as f64, s.saturated.load(Relaxed));
    Ok(())
}

/// ModelOpt NVFP4-пакет Muse Glimmer: коды и шкалы без переквантования.
/// Башня зрения — из BF16-оригинала (`--mmproj <каталог>` или соседний
/// каталог без `-NVFP4`), драфтер — соседний `<пакет>-assistant`.
fn convert_muse_modelopt(args: &ConvertArgs) -> Result<(), Box<dyn std::error::Error>> {
    use synaptix_llm_muse_glimmer::convert::{convert, Sources};
    let dir = args.input.clone();
    let name = dir.file_name().and_then(|s| s.to_str()).unwrap_or("").to_string();
    // Соседний каталог годится, только если скачан целиком: все шарды из
    // индекса на месте (недокачанные `hf download` держит в `.cache`).
    let complete = |p: &std::path::Path| -> bool {
        if !p.join("config.json").is_file() {
            return false;
        }
        match std::fs::read(p.join("model.safetensors.index.json")).ok().and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok()) {
            Some(idx) => idx["weight_map"].as_object().is_some_and(|m| m.values().filter_map(|v| v.as_str()).all(|f| p.join(f).is_file())),
            None => p.join("model.safetensors").is_file(),
        }
    };
    let sibling = |n: String| -> Option<std::path::PathBuf> {
        let p = dir.with_file_name(n);
        complete(&p).then_some(p)
    };
    let bf16 = args.mmproj.clone().or_else(|| sibling(name.replace("-NVFP4", "")).filter(|p| *p != dir));
    let draft = sibling(format!("{name}-assistant"));
    println!("Converting {} → {} (ModelOpt NVFP4: коды и шкалы без переквантования)", dir.display(), args.output.display());
    println!("  зрение:  {}", bf16.as_ref().map(|p| p.display().to_string()).unwrap_or_else(|| "нет (бандл без зрения)".into()));
    println!("  драфтер: {}", draft.as_ref().map(|p| p.display().to_string()).unwrap_or_else(|| "нет".into()));
    let t0 = std::time::Instant::now();
    let r = convert(&Sources { quant: dir, bf16, draft }, &args.output, None)?;
    println!("Done: {} за {:.0} с", args.output.display(), t0.elapsed().as_secs_f64());
    println!("  тензоров {}, NVFP4 {}, зрение BF16 {}, драфтер {}", r.tensors, r.nvfp4, r.bf16_vision, r.draft);
    Ok(())
}

fn convert_dir_to_syn(args: &ConvertArgs) -> Result<(), Box<dyn std::error::Error>> {
    let mut plan = synaptix_bundle::pack_plan::PackPlan::scan(&args.input)?;
    if let Some(id) = &args.id {
        plan.meta.id = id.clone();
    }
    if let Some(arch) = &args.arch {
        plan.meta.arch = arch.clone();
    }
    println!("Converting {} → {}", args.input.display(), args.output.display());
    println!("  bundle_id:  {}", plan.meta.id);
    println!("  arch:       {}", plan.meta.arch);
    for c in plan.components.iter().filter(|c| c.enabled) {
        println!("  component:  {} ({} шардов)", c.name, c.paths.len());
    }
    for f in plan.aux.iter().filter(|f| f.enabled) {
        println!("  file:       {}", f.rel);
    }
    for w in &plan.warnings {
        println!("  warning:    {w}");
    }
    plan.into_builder()?.write(&args.output)?;
    println!("Done: {}", args.output.display());
    Ok(())
}

fn convert_safetensors_to_syn(args: &ConvertArgs) -> Result<(), Box<dyn std::error::Error>> {
    let id = args.id.clone().unwrap_or_else(|| {
        args.input
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("converted")
            .to_string()
    });
    let arch = args.arch.clone().unwrap_or_else(|| "unknown".into());
    let component = args.component.clone().unwrap_or_else(|| "main".into());

    println!("Converting {} → {}", args.input.display(), args.output.display());
    println!("  bundle_id:  {}", id);
    println!("  arch:       {}", arch);
    println!("  component:  {}", component);

    let mut builder = BundleBuilder::new(id, "0.1.0")
        .arch(arch)
        .component(component.clone(), "")
        .add_safetensors_component(&component, vec![args.input.clone()], None);
    let dir = args.input.parent().map(|p| p.to_path_buf()).unwrap_or_default();
    for name in [
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "preprocessor_config.json",
        "special_tokens_map.json",
    ] {
        let p = if name == "tokenizer.json" { args.tokenizer.clone().unwrap_or_else(|| dir.join(name)) } else { dir.join(name) };
        if p.is_file() {
            println!("  file:       {name}");
            builder = builder.add_file_path(name, &p, synaptix_bundle::FileTag::Inference)?;
        }
    }

    let count = builder.item_count();
    println!("  tensors to pack: {}", count);
    println!("Writing bundle...");
    builder.write(&args.output)?;
    println!("Done: {}", args.output.display());
    Ok(())
}
