use std::path::PathBuf;
use std::process::Command;

use synaptix_core::device::Device;
use synaptix_core::dtype::DType;
use synaptix_core::tensor::Tensor;
use synaptix_video_minimax_h3 as h3;

pub struct H3Args {
    pub model_dir: PathBuf,
    pub prompt: String,
    pub negative_prompt: Option<String>,
    pub output: PathBuf,
    pub encoder: Option<PathBuf>,
    pub first_frame: Option<PathBuf>,
    pub last_frame: Option<PathBuf>,
    pub refs: Vec<PathBuf>,
    pub ref_mute_video: bool,
    pub ref_image_size: String,
    pub width: usize,
    pub height: usize,
    pub duration: f64,
    pub frames: Option<usize>,
    pub steps: usize,
    pub cfg_scale: f32,
    pub seed: Option<u64>,
    pub lora: Option<PathBuf>,
    pub lora_strength: f32,
    pub quant_transformer: Option<String>,
    pub quant_encoder: Option<String>,
    pub compute_dtype: Option<String>,
    pub memory_mode: String,
    pub pipeline: Option<String>,
    pub list_pipelines: bool,
    pub variant: Option<String>,
    pub device: usize,
    pub prof: bool,
    pub keep_wav: bool,
    pub keyframe_fit: String,
    pub sampler: String,
    pub cfg_rescale: f32,
    pub guider_skip_steps: usize,
    pub sigma_shift_video: Option<f64>,
    pub sigma_shift_audio: Option<f64>,
    pub vae_tile: Option<usize>,
    pub ref_mute: Vec<usize>,
    pub restyle: Option<PathBuf>,
    pub restyle_strength: f32,
    pub no_codecopsd: bool,
}

/// Метка времени от старта команды — для разбивки по фазам.
fn ts() -> String {
    static T0: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    format!("{:.1}с", T0.get_or_init(std::time::Instant::now).elapsed().as_secs_f32())
}

fn random_seed() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64 ^ ((std::process::id() as u64) << 32))
        .unwrap_or(1)
        % 1_000_000_007
}

fn parse_dtype(s: Option<&str>, default: DType, dense: DType) -> Result<DType, String> {
    match s.map(|x| x.to_lowercase()) {
        None => Ok(default),
        Some(q) => match q.as_str() {
            "none" | "dense" => Ok(dense),
            "bf16" => Ok(DType::BF16),
            "f16" => Ok(DType::F16),
            "f32" => Ok(DType::F32),
            "nvfp4" => Ok(DType::NVFP4),
            "mxfp6" | "fp6" => Ok(DType::MXFP6),
            "mxfp8" | "fp8" => Ok(DType::MXFP8),
            other => Err(format!("неизвестный dtype: {other} (bf16|f16|mxfp8|mxfp6|nvfp4)")),
        },
    }
}

pub fn run(args: H3Args) -> Result<(), Box<dyn std::error::Error>> {
    ts();
    if args.list_pipelines {
        for s in h3::spec::registry() {
            let lora = if s.needs_lora { " [нужна Turbo LoRA]" } else { "" };
            println!(
                "{:<14} {:<7} шагов {:<3} cfg {:<4} — {}{}",
                s.name,
                s.variant.dir_name(),
                s.default_steps,
                s.default_cfg,
                s.desc,
                lora
            );
        }
        return Ok(());
    }

    synaptix_kernels_cpu::ensure_registered();
    synaptix_kernels_cuda::ensure_registered();

    h3::runtime::set_h3_prof(args.prof);
    let mode = h3::H3MemoryMode::parse(&args.memory_mode)
        .ok_or_else(|| format!("неизвестный memory-mode: {}", args.memory_mode))?;
    mode.install();

    let device = Device::Cuda(args.device);
    let compute = parse_dtype(args.compute_dtype.as_deref(), DType::BF16, DType::BF16)?;
    let quant_dit = parse_dtype(args.quant_transformer.as_deref(), DType::NVFP4, compute)?;
    // FP8-внимание выключено (precision::ATTENTION_FP8_DISABLED): DiT считает внимание в BF16.
    let _fp8 = synaptix_core::precision::AttentionFp8Guard::new(quant_dit.is_quantized());
    let quant_enc = parse_dtype(args.quant_encoder.as_deref(), DType::NVFP4, compute)?;
    let keyframe_crop = match args.keyframe_fit.as_str() {
        "stretch" => false,
        "crop" | "center-crop" => true,
        other => return Err(format!("--keyframe-fit: stretch | crop, а не `{other}`").into()),
    };
    let sampler = match args.sampler.as_str() {
        "res-multistep" | "res_multistep" => h3::pipeline::SamplerKind::ResMultistep,
        "euler" => h3::pipeline::SamplerKind::Euler,
        other => return Err(format!("--sampler: res-multistep | euler, а не `{other}`").into()),
    };
    h3::runtime::set_sigma_shift(args.sigma_shift_video, args.sigma_shift_audio);
    h3::runtime::set_vae_tile(args.vae_tile);
    h3::runtime::set_load_reserve_bytes(13 << 29);
    let seed = args.seed.unwrap_or_else(random_seed);

    let ref_sources = args
        .refs
        .iter()
        .enumerate()
        .map(|(i, p)| h3::refs::RefSource::from_path(p, !args.ref_mute_video && !args.ref_mute.contains(&(i + 1))))
        .collect::<Result<Vec<_>, _>>()?;
    h3::refs::validate(&ref_sources)?;
    if !ref_sources.is_empty() && (args.first_frame.is_some() || args.last_frame.is_some()) {
        return Err("референсы (ref2va) и ключевые кадры (fl2va) — разные чекпойнты, вместе не идут".into());
    }
    let ref_image_size = match args.ref_image_size.as_str() {
        "match" => h3::refs::RefImageSize::Match,
        "max" => h3::refs::RefImageSize::Max,
        other => return Err(format!("неизвестный ref-image-size: {other} (match|max)").into()),
    };

    let spec = match &args.pipeline {
        Some(name) => Some(
            h3::spec::by_name(name)
                .ok_or_else(|| format!("неизвестный пайплайн: {name}"))?,
        ),
        None => None,
    };
    if let Some(sp) = &spec {
        use h3::spec::Conditioning as C;
        let got = match (&args.first_frame, &args.last_frame) {
            _ if !ref_sources.is_empty() => C::References,
            _ if args.restyle.is_some() => C::VideoAudio,
            (Some(_), Some(_)) => C::FirstLastFrame,
            (Some(_), None) => C::FirstFrame,
            (None, Some(_)) => C::LastFrame,
            (None, None) => C::None,
        };
        if got != sp.conditioning {
            return Err(format!("пайплайн {} ждёт {:?}, а по флагам выходит {got:?}", sp.name, sp.conditioning).into());
        }
        if sp.needs_lora && args.lora.is_none() {
            return Err(format!("пайплайн {} требует --lora (Turbo LoRA)", sp.name).into());
        }
    }
    if args.restyle.is_some() && (!ref_sources.is_empty() || args.first_frame.is_some() || args.last_frame.is_some()) {
        return Err("--restyle не сочетается с референсами и ключевыми кадрами".into());
    }
    let variant = args
        .variant
        .as_deref()
        .map(|v| h3::config::H3Variant::parse(v).ok_or_else(|| format!("--variant: fl2va | ref2va, а не `{v}`")))
        .transpose()?
        .or(spec.as_ref().map(|s| s.variant))
        .unwrap_or(if ref_sources.is_empty() {
            h3::config::H3Variant::Fl2va
        } else {
            h3::config::H3Variant::Ref2va
        });
    let source = h3::H3Source::open(&args.model_dir, variant)?;
    if source.variant() != variant && args.variant.is_some() {
        eprintln!("[h3 {}] бандл содержит вариант {:?}, запрошен {variant:?}", ts(), source.variant());
    }
    let steps = if args.steps > 0 {
        args.steps
    } else {
        spec.as_ref().map(|s| s.default_steps).unwrap_or(20)
    };
    let cfg_scale = if args.cfg_scale > 0.0 {
        args.cfg_scale
    } else {
        spec.as_ref().map(|s| s.default_cfg).unwrap_or(1.0)
    };

    let frame_count = args
        .frames
        .unwrap_or_else(|| h3::config::frames_for_duration(args.duration));
    // Кратно 32: VAE ×16 и патч DiT 2×2.
    let snap = |v: usize| (v / 32).max(1) * 32;
    if snap(args.width) != args.width || snap(args.height) != args.height {
        eprintln!("[h3] кадр {}x{} → {}x{} (кратно 32)", args.width, args.height, snap(args.width), snap(args.height));
    }
    let geometry = h3::pipeline::Geometry::new(snap(args.width), snap(args.height), frame_count);
    eprintln!(
        "[h3] {}x{} {} кадров ({:.2} с), латент {}x{}x{}, аудио {} латент-кадров",
        geometry.width,
        geometry.height,
        geometry.frame_count,
        geometry.frame_count as f64 / h3::config::FPS,
        geometry.latent_t,
        geometry.latent_h,
        geometry.latent_w,
        geometry.audio_t
    );

    let encoder_source = match &args.encoder {
        Some(p) => h3::H3EncoderSource::open(p)?,
        None => h3::H3EncoderSource::from_model(&source).ok_or_else(|| {
            format!("в {} нет энкодера — укажите --encoder", source.path().display())
        })?,
    };
    eprintln!("[h3 {}] загрузка энкодера Qwen3-VL из {}", ts(), encoder_source.path().display());
    let encoder = h3::text_encoder::EncoderHandle::load_source(&encoder_source, device, compute, quant_enc)?;

    let mut images: Vec<(Tensor, h3::text_encoder::ImageGrid)> = Vec::new();
    let mut keyframe_paths: Vec<(usize, PathBuf)> = Vec::new();
    if let Some(p) = &args.first_frame {
        keyframe_paths.push((0, p.clone()));
    }
    if let Some(p) = &args.last_frame {
        keyframe_paths.push((geometry.frame_count - 1, p.clone()));
    }
    let mut keyframe_rgb: Vec<Tensor> = Vec::new();
    for (_, p) in &keyframe_paths {
        let raw = synaptix_io::image::png::load_image(p, Device::Cpu)?;
        let img = synaptix_io::image::fit_image(&raw, geometry.width, geometry.height, keyframe_crop)?;
        let (patches, grid) = encoder.prepare_image(&img)?;
        images.push((patches, grid));
        keyframe_rgb.push(img);
    }

    let ref_media = if ref_sources.is_empty() {
        Vec::new()
    } else {
        eprintln!("[h3 {}] декодирование референсов", ts());
        let media = h3::refs::decode(
            &ref_sources,
            &h3::refs::RefOptions {
                image_size: ref_image_size,
                target_width: geometry.width,
                target_height: geometry.height,
                frame_count: geometry.frame_count,
            },
        )?;
        for (src, m) in ref_sources.iter().zip(&media) {
            eprintln!("[h3 {}]   {} — {}", ts(), src.path().display(), m.describe());
        }
        media
    };

    let merge = encoder.merge_size();
    let grids: Vec<h3::text_encoder::ImageGrid> = images.iter().map(|(_, g)| *g).collect();
    let codecopsd_lora = if !ref_media.is_empty() && !args.no_codecopsd {
        h3::LoraWeights::auto_discover_codecopsd(&args.model_dir, source.variant())
    } else {
        None
    };
    let mut prune_masks: Option<Vec<Option<h3::codec_pruning::PruneMasks>>> = None;
    let mut vision_keep_vec: Option<Vec<bool>> = None;
    let presentation = if !ref_media.is_empty() {
        let inputs = h3::refs::encoder_inputs(&encoder, &ref_media)?;
        images = inputs.vision;
        if codecopsd_lora.is_some() {
            let masks = h3::codec_pruning::prune_ref_media(&ref_media);
            let (kept, total): (usize, usize) = masks
                .iter()
                .flatten()
                .fold((0, 0), |(k, t), m| (k + m.kept_count(), t + m.total_count()));
            if total > 0 {
                eprintln!(
                    "[h3 {}] CodecOPSD: оставлено {kept}/{total} токенов референсов (−{:.1}%)",
                    ts(),
                    (1.0 - kept as f64 / total as f64) * 100.0
                );
            }
            let vk = h3::codec_pruning::vision_token_keep(
                &ref_media,
                &masks,
                &inputs.items,
                merge,
                encoder.encoder().temporal_patch_size(),
            );
            if !vk.is_empty() {
                let vk_kept = vk.iter().filter(|&&b| b).count();
                eprintln!(
                    "[h3 {}] CodecOPSD VLM: оставлено {vk_kept}/{} vision-токенов (−{:.1}%)",
                    ts(),
                    vk.len(),
                    (1.0 - vk_kept as f64 / vk.len() as f64) * 100.0
                );
                vision_keep_vec = Some(vk);
            }
            prune_masks = Some(masks);
        }
        h3::text_encoder::presentation_ref2va(&args.prompt, &inputs.items, merge)
    } else if grids.is_empty() {
        h3::text_encoder::presentation_t2va(&args.prompt)
    } else {
        h3::text_encoder::presentation_fl2va(&args.prompt, &grids, merge)
    };

    eprintln!("[h3 {}] кодирование промпта", ts());
    let cond = encoder.encode_with_vision_keep(&presentation, &images, vision_keep_vec.as_deref())?;
    let negative = match args.negative_prompt.as_deref().map(str::trim).filter(|n| !n.is_empty()) {
        Some(np) if cfg_scale > 1.0 => Some(encoder.encode(&h3::text_encoder::presentation_t2va(np), &[])?),
        _ => {
            if cfg_scale > 1.0 {
                eprintln!("[h3 {}] [внимание] cfg {cfg_scale} без --negative-prompt: CFG выключен (у H3 нет шаблона пустого негатива)", ts());
            }
            None
        }
    };
    drop(encoder);
    h3::memory::trim_pool(device);

    eprintln!("[h3 {}] загрузка DiT ({}, {:?})", ts(), source.path().display(), source.variant());
    let mut ckpt = h3::H3Checkpoint::open_source(source.clone(), device, compute)?;
    if let Some(lp) = &args.lora {
        let lw = h3::LoraWeights::open(lp, device, args.lora_strength)?;
        ckpt = ckpt.with_lora(std::sync::Arc::new(lw));
        eprintln!("[h3 {}] LoRA {} (сила {})", ts(), lp.display(), args.lora_strength);
    }
    if let Some(cp) = &codecopsd_lora {
        let clw = h3::LoraWeights::open(cp, device, 1.0)?;
        ckpt = ckpt.with_cond_lora(std::sync::Arc::new(clw));
        eprintln!("[h3 {}] CodecOPSD condition LoRA: {}", ts(), cp.display());
    }

    let mut sched = h3::H3Scheduler::new(
        steps,
        ckpt.config.sigma_shift_video as f64,
        ckpt.config.sigma_shift_audio as f64,
    );

    let conditioning = h3::pipeline::Conditioning {
        context: cond.hidden,
        text_tags: cond.tags,
    };
    let mut req = h3::pipeline::DenoiseRequest::new(geometry, &conditioning);
    req.text_keep = cond.text_keep;
    let neg_cond;
    if let Some(n) = negative {
        neg_cond = h3::pipeline::Conditioning { context: n.hidden, text_tags: n.tags };
        req.negative = Some(&neg_cond);
        req.guider = h3::guider::GuiderParams {
            cfg_scale,
            rescale: args.cfg_rescale,
            skip_steps: args.guider_skip_steps,
        };
    }
    req.sampler = match (&args.lora, sampler) {
        (Some(lp), h3::pipeline::SamplerKind::ResMultistep)
            if lp.file_name().map(|n| n.to_string_lossy().to_lowercase()).unwrap_or_default().contains("turbo")
                && std::env::var("H3_SAMPLER").is_err() =>
        {
            eprintln!("[h3 {}] Turbo LoRA: сэмплер Euler", ts());
            h3::pipeline::SamplerKind::Euler
        }
        _ => sampler,
    };
    req.seed = Some(seed);
    eprintln!("[h3 {}] seed {seed}", ts());
    req.keyframes = keyframe_paths
        .iter()
        .map(|(i, _)| h3::layout::Keyframe { resolved_frame_index: *i })
        .collect();

    if !ref_media.is_empty() && !ckpt.config.supports_references() {
        return Err(format!(
            "чекпойнт {} — партиция FL2VA, референсы понимает только Ref2VA",
            source.path().display()
        )
        .into());
    }
    // Референсы кодируются до загрузки DiT: VAE на кадре 2048 px или на
    // 15-секундном видео нужна свободная карта.
    if !ref_media.is_empty() {
        eprintln!("[h3 {}] кодирование референсов через VAE", ts());
        let vw = h3::loader::ComponentLoader::open_component(&source, h3::H3Component::VideoVae, device)?;
        let enc = h3::vae::VaeEncoder::load(&vw, ckpt.vae_config()?, device, compute)?;
        let has_audio = ref_media.iter().any(|m| match m {
            h3::refs::RefMedia::Audio(_) => true,
            h3::refs::RefMedia::Video(v) => v.audio.is_some(),
            h3::refs::RefMedia::Image(_) => false,
        });
        let audio_enc = if has_audio {
            let aw = h3::loader::ComponentLoader::open_component(&source, h3::H3Component::AudioVae, device)?;
            Some(h3::audio_vae::AudioVae::load_full(&aw, ckpt.audio_vae_config()?, device, compute)?)
        } else {
            None
        };
        let latents = h3::refs::encode_latents_pruned(
            &ref_media,
            &enc,
            audio_enc.as_ref(),
            ckpt.config.patch_size,
            device,
            seed,
            prune_masks.as_deref(),
        )?;
        drop(enc);
        drop(audio_enc);
        h3::memory::trim_pool(device);
        req.refs = latents.blocks;
        req.cond_rows = latents.cond_rows;
        req.ref_keeps = latents.ref_keeps;
    }
    drop(ref_media);

    if let Some(src_path) = &args.restyle {
        eprintln!("[h3 {}] restyle: кодирование {} (сила {})", ts(), src_path.display(), args.restyle_strength);
        let vw = h3::loader::ComponentLoader::open_component(&source, h3::H3Component::VideoVae, device)?;
        let enc = h3::vae::VaeEncoder::load(&vw, ckpt.vae_config()?, device, compute)?;
        let aw = h3::loader::ComponentLoader::open_component(&source, h3::H3Component::AudioVae, device)?;
        let aenc = h3::audio_vae::AudioVae::load_full(&aw, ckpt.audio_vae_config()?, device, compute)?;
        let src = h3::restyle::encode_source(src_path, geometry, &enc, &aenc, device)?;
        drop(enc);
        drop(aenc);
        h3::memory::trim_pool(device);
        let (tail, v0, a0) = h3::restyle::start(&sched, args.restyle_strength, &src, seed, device, compute)?;
        eprintln!("[h3 {}] restyle: {} из {} шагов", ts(), tail.steps(), sched.steps());
        sched = tail;
        req.init_video = Some(v0);
        req.init_audio = Some(a0);
    }

    if !keyframe_rgb.is_empty() {
        eprintln!("[h3 {}] кодирование ключевых кадров через VAE", ts());
        let vae_cfg = ckpt.vae_config()?;
        let vw = h3::loader::ComponentLoader::open_component(&source, h3::H3Component::VideoVae, device)?;
        let enc = h3::vae::VaeEncoder::load(&vw, vae_cfg, device, compute)?;
        let mut latents = Vec::with_capacity(keyframe_rgb.len());
        for img in &keyframe_rgb {
            let d = img.dims().to_vec();
            let x = img
                .to_device(device)?
                .reshape(vec![1, d[0], 1, d[1], d[2]])?
                .mul_scalar(2.0)?
                .add_scalar(-1.0)?;
            latents.push(enc.encode(&x)?);
        }
        drop(enc);
        h3::memory::trim_pool(device);
        req.cond_rows.video = h3::pipeline::cond_rows_from_keyframe_latents(
            &latents,
            ckpt.config.patch_size,
            None,
            seed,
        )?;
    }

    h3::runtime::set_load_reserve_bytes(h3::memory::load_reserve_for(
        &geometry,
        &ckpt.config,
        compute,
        !keyframe_paths.is_empty() || !ref_sources.is_empty(),
        args.lora.is_some() || codecopsd_lora.is_some(),
    ));
    let dit = h3::dit::H3Dit::load(&ckpt, device, compute, quant_dit)?;
    let prep = h3::pipeline::prepare(&dit, &req, &sched)?;

    let plan = h3::memory::plan(
        &ckpt,
        &prep.plan,
        prep.layout.seq_len,
        quant_dit,
        compute,
        compute,
        mode,
        device,
    )?;
    eprintln!("[h3 {}] {}", ts(), plan.summary());

    let steps = sched.steps();
    eprintln!("[h3 {}] предвычисление adaLN на {steps} шагов", ts());
    let cache = h3::pipeline::build_adaln_cache(&dit, &ckpt, &prep, compute)?;

    eprintln!(
        "[h3] денойзинг: {steps} шагов, {}, сэмплер {:?}",
        if req.negative.is_some() { format!("cfg {cfg_scale}") } else { "без CFG".into() },
        req.sampler
    );
    let progress = |p: h3::pipeline::DenoiseProgress| {
        eprint!("\r[h3 {}] шаг {}/{} sigma {:.4}   ", ts(), p.step, p.total, p.sigma);
    };
    let hooks = h3::pipeline::DenoiseHooks {
        progress: Some(&progress),
        cancel: None,
    };
    let out = h3::pipeline::denoise_av(&dit, &cache, &prep, &req, &sched, &hooks)?;
    eprintln!();
    eprintln!("[h3 {}] денойзинг готов", ts());

    drop(cache);
    drop(prep);
    drop(dit);
    h3::memory::trim_pool(device);

    eprintln!("[h3 {}] декодирование видео", ts());
    let vae_cfg = ckpt.vae_config()?;
    let vw = h3::loader::ComponentLoader::open_component(&source, h3::H3Component::VideoVae, device)?;
    let vdec = h3::vae::VaeDecoder::load(&vw, vae_cfg, device, compute)?;
    let rgb = vdec.decode(&out.video_latent)?;
    drop(vdec);
    drop(vw);
    h3::memory::trim_pool(device);

    eprintln!("[h3 {}] декодирование звука", ts());
    let acfg = ckpt.audio_vae_config()?;
    let aw = h3::loader::ComponentLoader::open_component(&source, h3::H3Component::AudioVae, device)?;
    let adec = h3::audio_vae::AudioVae::load_decoder(&aw, acfg, device, compute)?;
    let wave = adec.decode(&out.audio_latent)?;
    let sample_rate = adec.sample_rate();
    drop(adec);
    h3::memory::trim_pool(device);

    write_mp4(&rgb, Some(&wave), sample_rate, h3::config::FPS, &args.output, args.keep_wav)?;
    eprintln!("[h3 {}] записано: {}", ts(), args.output.display());
    Ok(())
}

fn write_wav(path: &PathBuf, wave: &Tensor, sample_rate: usize) -> Result<(), Box<dyn std::error::Error>> {
    let pcm = h3::audio_vae::interleave_stereo(wave)?;
    let channels = wave.dims()[1] as u16;
    let bits = 16u16;
    let byte_rate = sample_rate as u32 * channels as u32 * (bits / 8) as u32;
    let block_align = channels * (bits / 8);
    let data_len = (pcm.len() * 2) as u32;
    let mut buf = Vec::with_capacity(44 + pcm.len() * 2);
    buf.extend_from_slice(b"RIFF");
    buf.extend_from_slice(&(36 + data_len).to_le_bytes());
    buf.extend_from_slice(b"WAVEfmt ");
    buf.extend_from_slice(&16u32.to_le_bytes());
    buf.extend_from_slice(&1u16.to_le_bytes());
    buf.extend_from_slice(&channels.to_le_bytes());
    buf.extend_from_slice(&(sample_rate as u32).to_le_bytes());
    buf.extend_from_slice(&byte_rate.to_le_bytes());
    buf.extend_from_slice(&block_align.to_le_bytes());
    buf.extend_from_slice(&bits.to_le_bytes());
    buf.extend_from_slice(b"data");
    buf.extend_from_slice(&data_len.to_le_bytes());
    for s in &pcm {
        let v = (s.clamp(-1.0, 1.0) * 32767.0) as i16;
        buf.extend_from_slice(&v.to_le_bytes());
    }
    std::fs::write(path, buf)?;
    Ok(())
}

fn write_mp4(
    rgb: &Tensor,
    wave: Option<&Tensor>,
    sample_rate: usize,
    fps: f64,
    out: &PathBuf,
    keep_wav: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let dir = std::env::temp_dir().join(format!("synaptix_h3_{}_{nanos}", std::process::id()));
    std::fs::create_dir_all(&dir)?;

    let frames = h3::vae::rgb_to_frames(rgb)?;
    for (i, fr) in frames.iter().enumerate() {
        let (h, w) = (fr.dims()[1], fr.dims()[2]);
        let planar: Vec<f32> = fr
            .to_device(Device::Cpu)?
            .to_dtype(DType::F32)?
            .reshape(vec![3 * h * w])?
            .to_vec1::<f32>()?;
        let mut ppm = format!("P6\n{w} {h}\n255\n").into_bytes();
        ppm.reserve(3 * h * w);
        for y in 0..h {
            for x in 0..w {
                for c in 0..3 {
                    let v = planar[c * h * w + y * w + x];
                    ppm.push((v.clamp(0.0, 1.0) * 255.0).round() as u8);
                }
            }
        }
        std::fs::write(dir.join(format!("f{i:05}.ppm")), ppm)?;
    }

    let wav = dir.join("audio.wav");
    if let Some(w) = wave {
        write_wav(&wav, w, sample_rate)?;
    }

    let mut cmd = Command::new("ffmpeg");
    cmd.args(["-v", "error", "-y"])
        .arg("-framerate")
        .arg(format!("{fps}"))
        .arg("-i")
        .arg(dir.join("f%05d.ppm"));
    if wave.is_some() {
        cmd.arg("-i").arg(&wav).arg("-c:a").arg("aac").arg("-b:a").arg("192k").arg("-shortest");
    }
    let status = cmd
        .arg("-c:v")
        .arg("libx264")
        .arg("-crf")
        .arg("17")
        .arg("-pix_fmt")
        .arg("yuv420p")
        .arg(out)
        .status()?;
    if !status.success() {
        return Err("ffmpeg завершился с ошибкой".into());
    }
    if keep_wav {
        if let Some(parent) = out.parent() {
            let dest = parent.join(format!(
                "{}.wav",
                out.file_stem().and_then(|s| s.to_str()).unwrap_or("audio")
            ));
            let _ = std::fs::copy(&wav, dest);
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}
