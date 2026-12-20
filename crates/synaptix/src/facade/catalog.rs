use std::path::{Path, PathBuf};

use super::params::Task;

#[derive(Debug, Clone, PartialEq)]
pub struct ModelPlan {
    pub id: String,
    pub title: String,
    pub task: Task,
    pub arch: String,
    pub description: String,
    pub components: Vec<(String, PathBuf)>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Skipped {
    pub path: PathBuf,
    pub reason: String,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct CatalogPlan {
    pub models: Vec<ModelPlan>,
    pub skipped: Vec<Skipped>,
}

#[derive(Debug, Clone)]
struct File {
    path: PathBuf,
    stem: String,
    arch: String,
}

fn slug(s: &str) -> String {
    let mut out = String::new();
    for c in s.to_lowercase().chars() {
        if c.is_ascii_alphanumeric() {
            out.push(c);
        } else if !out.ends_with('-') && !out.is_empty() {
            out.push('-');
        }
    }
    out.trim_end_matches('-').to_string()
}

fn pretty(stem: &str) -> String {
    let s = stem.to_lowercase();
    let known: &[(&str, &str)] = &[
        ("flux.1-dev", "FLUX.1 dev"),
        ("flux.2-dev", "FLUX.2 dev"),
        ("flux.2-klein-4b", "FLUX.2 klein 4B"),
        ("flux.2-klein-9b", "FLUX.2 klein 9B"),
        ("flux.2-klein-base-4b", "FLUX.2 klein base 4B"),
        ("sdxl-base-1.0", "SDXL 1.0"),
        ("qwen-image-2.1", "Qwen-Image 2.1"),
        ("qwen-image-edit", "Qwen-Image Edit"),
        ("qwen-image-edit-2511", "Qwen-Image Edit 2511"),
        ("ideogram-4.6-dev", "Ideogram 4.6 dev"),
        ("ltx-2.3-22b-dev", "LTX-2.3 22B"),
        ("ltx-2.3-22b-distilled-1.1", "LTX-2.3 22B distilled"),
        ("minimax-h3-fl2va", "MiniMax H3 (кадры → видео)"),
        ("minimax-h3-ref2va", "MiniMax H3 (по образцу)"),
        ("acestep_v15_xl_base", "ACE-Step 1.5 XL"),
        ("acestep_v15_xl_turbo", "ACE-Step 1.5 XL turbo"),
        ("ace-music-v1-flash", "ACE Music V1 Flash"),
        ("yue2-3b", "YuE 2 3B"),
        ("omnivoice", "OmniVoice"),
        ("vibevoice-1.5b", "VibeVoice 1.5B"),
        ("vibevoice-7b", "VibeVoice 7B"),
        ("voxcpm2", "VoxCPM 2"),
        ("audio8-tts-realistic-air", "Audio8 TTS Realistic Air"),
        ("fish-drama-3", "Fish Audio Drama 3"),
        ("seed-vc-v2", "Seed-VC v2 (смена голоса)"),
        ("seed-vc-v1", "Seed-VC v1 (смена голоса)"),
        ("supertonic-3", "Supertonic 3"),
        ("leokani-tts-7m", "Leokani TTS 7M"),
        ("silero-tts-v5-6-ru", "Silero TTS v5.6"),
        ("silero-tts-v5-cis-base", "Silero TTS v5 СНГ"),
        ("silero-tts-v5-cis-base-nostress", "Silero TTS v5 СНГ (без ударений)"),
        ("silero-tts-v5-cis-ext", "Silero TTS v5 СНГ ext"),
        ("silero-tts-v5-caucasian", "Silero TTS v5 Кавказ"),
        ("silero-tts-v5-turkic", "Silero TTS v5 тюркские"),
        ("f5-tts-ru-v1-base", "F5-TTS Russian v1"),
        ("f5-tts-ru-accent-10k", "F5-TTS Russian accent 10k"),
        ("f5-tts-ru-accent-20k", "F5-TTS Russian accent 20k"),
        ("f5-tts-ru-accent", "F5-TTS Russian accent"),
        ("f5-tts-ru-v2", "F5-TTS Russian v2"),
        ("f5-tts-ru-v4-winter-102k", "F5-TTS Russian v4 winter 102k"),
        ("f5-tts-ru-v4-winter-150k", "F5-TTS Russian v4 winter 150k"),
        ("f5-tts-ru-v4-winter", "F5-TTS Russian v4 winter"),
        ("whisper-large-v3-turbo", "Whisper large v3 turbo"),
        ("whisper-tiny", "Whisper tiny"),
        ("gigaam-v3", "GigaAM v3"),
        ("gigaam-v4-ctc", "GigaAM v4"),
        ("bge-m3", "BGE-M3"),
        ("qwen3-embedding-0.6b", "Qwen3 Embedding 0.6B"),
        ("qwen3-embedding-4b", "Qwen3 Embedding 4B"),
        ("qwen3-embedding-8b", "Qwen3 Embedding 8B"),
        ("qwen3-reranker-0.6b", "Qwen3 Reranker 0.6B"),
        ("qwen3-reranker-4b", "Qwen3 Reranker 4B"),
        ("qwen3-reranker-8b", "Qwen3 Reranker 8B"),
        ("gemma-4-26b-a4b-it", "Gemma 4 26B A4B"),
        ("gemma-4-e2b-it", "Gemma 4 E2B"),
        ("gemma-4-e4b-it", "Gemma 4 E4B"),
        ("qwen3-1.7b", "Qwen3 1.7B"),
        ("lfm3-1.7b", "LFM3 1.7B"),
        ("muse-glimmer-30b", "Muse Glimmer 30B"),
        ("qwen3.8-27b", "Qwen3.8 27B"),
        ("qwen3.8-flash-next", "Qwen3.8 Flash Next"),
        ("qwen3.6 27b", "Qwen3.6 27B"),
        ("ornith-1.5-35b-a3b", "Ornith 1.5 35B A3B"),
    ];
    known.iter().find(|(k, _)| *k == s).map(|(_, v)| v.to_string()).unwrap_or_else(|| stem.to_string())
}

fn single(f: &File, task: Task, arch: &str, description: &str) -> ModelPlan {
    ModelPlan {
        id: slug(&f.stem),
        title: pretty(&f.stem),
        task,
        arch: arch.to_string(),
        description: description.to_string(),
        components: vec![("model".into(), f.path.clone())],
    }
}

pub fn plan_dir(dir: &Path) -> CatalogPlan {
    let mut paths: Vec<PathBuf> = std::fs::read_dir(dir)
        .map(|rd| rd.flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "syn")).collect())
        .unwrap_or_default();
    paths.sort();
    plan_files(&paths)
}

pub fn plan_files(paths: &[PathBuf]) -> CatalogPlan {
    let files: Vec<File> = paths
        .iter()
        .map(|p| File {
            path: p.clone(),
            stem: p.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default(),
            arch: super::arch::arch_key(p).unwrap_or_default().to_lowercase(),
        })
        .collect();
    plan_parsed(&files)
}

fn plan_parsed(files: &[File]) -> CatalogPlan {
    let mut out = CatalogPlan::default();
    let name = |f: &File| f.stem.to_lowercase();
    let find = |pred: &dyn Fn(&File) -> bool| files.iter().find(|f| pred(f)).map(|f| f.path.clone());

    let ltx_encoder = find(&|f| f.arch == "gemma3" && name(f).contains("ltx"));
    // LTX-2.5: Gemma 4 12B unified (свой кодер); апскейлер ×2 побайтно как у 2.3.
    let ltx25_encoder = find(&|f| f.arch.starts_with("gemma4") && name(f).contains("ltx") && !name(f).contains("enhancer"));
    let ltx25_parts: Vec<(String, PathBuf)> = files
        .iter()
        .filter(|f| f.arch == "ltx-2.5")
        .filter_map(|f| {
            let n = name(f);
            let role = if n.contains("duration-head") {
                "duration_head"
            } else if n.contains("temporal-upscaler") {
                "temporal_upscaler"
            } else if n.contains("ic-lora-pixel-spatial-upscaler") {
                "detail_lora"
            } else if n.contains("video-vae-diffusion") {
                "diff_vae"
            } else if n.contains("distilled-lora") {
                // дистилл-LoRA стадии 2 полного (dev) чекпойнта
                "distilled_lora"
            } else if n.contains("ic-lora-ingredients") {
                // IC-LoRA Ingredients: лист-референс героев, предметов, места
                "ic_lora_ingredients"
            } else {
                return None;
            };
            Some((role.to_string(), f.path.clone()))
        })
        .collect();
    let ltx_upscaler = find(&|f| f.arch == "ltx-2.3" && name(f).contains("upscaler"));
    let ltx_distill_lora = find(&|f| f.arch == "ltx-2.3" && name(f).contains("distilled-lora"));
    let ltx_ic: Vec<(String, PathBuf)> = files
        .iter()
        .filter(|f| f.arch == "ltx-2.3" && name(f).contains("ic-lora"))
        .map(|f| {
            let n = name(f);
            let role = if n.contains("lipdub") {
                "ic_lora_lipdub"
            } else if n.contains("motion") {
                "ic_lora_motion"
            } else if n.contains("union") {
                "ic_lora_union"
            } else {
                "ic_lora"
            };
            (role.to_string(), f.path.clone())
        })
        .collect();
    let h3_encoder = find(&|f| f.arch == "qwen3_vl" && name(f).contains("minimax"));
    // Улучшатель промпта Ideogram (Qwen3-VL с LoRA) — часть модели картинок,
    // не отдельный чат.
    let ideogram_mp = find(&|f| f.arch == "qwen3_vl" && name(f).contains("ideogram") && name(f).contains("magic-prompt"));
    let ace_vae = find(&|f| f.arch == "ace-step-vae");
    let ace_lm_big = find(&|f| name(f).starts_with("acestep_5hz_lm") && name(f).contains("4b"));
    let ace_lm_small = find(&|f| name(f).starts_with("acestep_5hz_lm") && !name(f).contains("4b"));
    let yue_vae = find(&|f| f.arch == "yue2_vae");

    let is_component = |f: &File| {
        Some(&f.path) == ltx_encoder.as_ref()
            || Some(&f.path) == ltx25_encoder.as_ref()
            || ltx25_parts.iter().any(|(_, p)| *p == f.path)
            || Some(&f.path) == ltx_upscaler.as_ref()
            || Some(&f.path) == ltx_distill_lora.as_ref()
            || ltx_ic.iter().any(|(_, p)| *p == f.path)
            || Some(&f.path) == h3_encoder.as_ref()
            || Some(&f.path) == ideogram_mp.as_ref()
            || Some(&f.path) == ace_vae.as_ref()
            || Some(&f.path) == ace_lm_big.as_ref()
            || Some(&f.path) == ace_lm_small.as_ref()
            || Some(&f.path) == yue_vae.as_ref()
    };

    for f in files {
        if is_component(f) {
            continue;
        }
        let n = name(f);
        let plan = match f.arch.as_str() {
            "gemma4" | "gemma3" | "qwen3_5" | "qwen3_vl" | "qwen3_5_moe" | "wemm_qwen3_5_moe" | "moss_audio" | "musicflamingo" | "qwen3_omni_moe" | "minicpmv4_7" | "qwen4_exp" | "qwen4_moe" | "muse_glimmer" | "llama" | "qwen3_next" | "lfm3" | "inkling2_loop" | "inkling2" | "hy_v4_flash" | "hy_v4_flash_text" | "gpt_oss" | "mistral5" | "bailing_moe_v3_vl" | "bailing_hybrid" | "bailing_moe_v3" if !n.contains("embedding") => {
                Some(single(f, Task::Llm, &f.arch, "Языковая модель"))
            }
            "qwen3" if n.contains("embedding") => Some(single(f, Task::Embed, "qwen3_embedding", "Эмбеддинги для поиска по смыслу")),
            "qwen3" if n.contains("reranker") => Some(single(f, Task::Rerank, "qwen3_reranker", "Переранжирование найденного для поиска")),
            "qwen3" => Some(single(f, Task::Llm, "qwen3", "Языковая модель")),
            "xlm-roberta" if n.contains("reranker") => Some(single(f, Task::Rerank, "bge_reranker", "Переранжирование найденного для поиска")),
            "xlm-roberta" => Some(single(f, Task::Embed, "bge_m3", "Эмбеддинги для поиска по смыслу")),
            "whisper" => Some(single(f, Task::Asr, "whisper", "Распознавание речи")),
            "conformer" => Some(single(f, Task::Asr, "gigaam", "Распознавание русской речи")),
            "gigaam" => Some(single(f, Task::Asr, "gigaam", "Распознавание русской и английской речи с пунктуацией: GigaAM v4, быстро и на процессоре")),
            "sortformer" => Some(single(f, Task::Diarize, "sortformer", "Кто когда говорит (до 4 голосов)")),
            "omnivoice" => Some(single(f, Task::Tts, "omnivoice", "Многоязычный синтез речи, голос по описанию")),
            "vibevoice" => Some(single(f, Task::Tts, "vibevoice", "Синтез речи и диалогов")),
            "voxcpm2" => Some(single(f, Task::Tts, "voxcpm2", "Синтез речи")),
            "arktts" => Some(single(f, Task::Tts, "audio8", "Синтез речи на 23 языках, клон голоса по образцу")),
            "seed_vc_v2" => Some(single(f, Task::Tts, "seedvc", "Переозвучка готовой речи голосом с образца без обучения: тембр, а с «манерой» — и акцент с интонацией. Вход — запись (source_audio), не текст")),
            "seed_vc_v1" => Some(single(f, Task::Tts, "seedvc_v1", "Переозвучка готовой речи голосом с образца (только тембр; ритм и интонация источника). Вход — запись (source_audio), не текст")),
            "fish_omni" => Some(single(f, Task::Tts, "drama3", "Выразительная речь на 83 языках (и русском): клон голоса по образцу, до 16 говорящих <|speaker:N|>, события в скобках ([laughs], [sighs])")),
            "supertonic" => Some(single(f, Task::Tts, "supertonic", "Быстрый синтез речи на 31 языке, 10 готовых голосов")),
            "silero-tts" => Some(single(f, Task::Tts, "silero", if n.contains("cis") || n.contains("turkic") || n.contains("caucasian") { "Silero: голоса языков СНГ (казахский, татарский, украинский …), быстро и на процессоре" } else { "Silero: русская речь, 5 голосов, ударения и омографы сами, быстро и на процессоре" })),
            "f5-tts" => Some(single(f, Task::Tts, "f5", "Русская речь (и английская) голосом с образца: F5-TTS, ударение — «+» перед гласной")),
            "leokani" => Some(single(f, Task::Tts, "leokani", "Крошечный синтез английской речи (7M), два голоса — и на процессоре")),
            "flux.1" => Some(single(f, Task::Image, "flux", "Генерация картинок")),
            "flux.2" => Some(single(f, Task::Image, "flux2", "Генерация и правка картинок")),
            "sdxl" => Some(single(f, Task::Image, "sdxl", "Генерация картинок")),
            "qwen-image-2.1" => Some(single(f, Task::Image, "qwen_image21", "Генерация картинок с текстом")),
            "qwen-image-edit" => Some(single(f, Task::Image, "qwen_image", "Правка картинок по описанию")),
            "ideogram-4.6" | "ideogram46pipeline" => {
                let mut p = single(f, Task::Image, "ideogram", "Точная правка картинок по образцам (меняет только сказанное) и картинка по тексту");
                p.components.extend(ideogram_mp.iter().map(|x| ("magic_prompt".to_string(), x.clone())));
                Some(p)
            }
            "ltx-2.3" => {
                let mut p = single(f, Task::Video, "ltx23", "Видео со звуком по тексту и картинке");
                p.components.extend(ltx_encoder.iter().map(|x| ("text_encoder".to_string(), x.clone())));
                p.components.extend(ltx_upscaler.iter().map(|x| ("upscaler".to_string(), x.clone())));
                if !n.contains("distilled") {
                    p.components.extend(ltx_distill_lora.iter().map(|x| ("distilled_lora".to_string(), x.clone())));
                }
                p.components.extend(ltx_ic.iter().cloned());
                Some(p)
            }
            "ltx-2.5" => {
                let mut p = single(f, Task::Video, "ltx23", "Видео со звуком по тексту и картинке (LTX-2.5)");
                p.components.extend(ltx25_encoder.iter().map(|x| ("text_encoder".to_string(), x.clone())));
                p.components.extend(ltx_upscaler.iter().map(|x| ("upscaler".to_string(), x.clone())));
                // Дистилл-LoRA — только полному (dev) чекпойнту.
                p.components.extend(ltx25_parts.iter().filter(|(r, _)| r != "distilled_lora" || !n.contains("distilled")).cloned());
                Some(p)
            }
            // `syn-pack` по каталогу Diffusers пишет имя класса из `model_index.json`.
            "minimax-h3" | "minimaxh3pipeline" => {
                let mut p = single(f, Task::Video, "minimax_h3", "Видео по кадрам и образцу");
                p.components.extend(h3_encoder.iter().map(|x| ("encoder".to_string(), x.clone())));
                Some(p)
            }
            "minimax_music3" => Some(single(f, Task::Music, "minimax_music3", "Песни по тексту и описанию, до 6 минут (MiniMax Music 3)")),
            "ace_music_flash" => Some(single(f, Task::Music, "ace_music_flash", "Песни и инструментал до 10 минут, 48 кГц стерео (ACE Music V1 Flash)")),
            "acestep" => {
                let mut p = single(f, Task::Music, "acestep", "Музыка и песни по описанию и тексту");
                p.components.extend(ace_lm_big.iter().map(|x| ("lm".to_string(), x.clone())));
                p.components.extend(ace_lm_small.iter().map(|x| ("lm_small".to_string(), x.clone())));
                p.components.extend(ace_vae.iter().map(|x| ("vae".to_string(), x.clone())));
                Some(p)
            }
            "yue2" => {
                let mut p = single(f, Task::Music, "yue2", "Песни с вокалом по тексту");
                p.components.extend(yue_vae.iter().map(|x| ("vae".to_string(), x.clone())));
                Some(p)
            }
            _ => None,
        };
        match plan {
            Some(p) => out.models.push(p),
            None => out.skipped.push(Skipped {
                path: f.path.clone(),
                reason: if f.arch.is_empty() { "архитектура не определена".into() } else { format!("служба не знает архитектуру «{}»", f.arch) },
            }),
        }
    }
    for f in files.iter().filter(|f| is_component(f)) {
        if !out.models.iter().any(|m| m.components.iter().any(|(_, p)| *p == f.path)) {
            out.skipped.push(Skipped { path: f.path.clone(), reason: "часть модели, основного файла нет".into() });
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f(stem: &str, arch: &str) -> File {
        File { path: PathBuf::from(format!("/m/{stem}.syn")), stem: stem.into(), arch: arch.into() }
    }

    #[test]
    fn groups_components() {
        let files = vec![
            f("ltx-2.3-22b-dev", "ltx-2.3"),
            f("ltx-2.3-22b-distilled-1.1", "ltx-2.3"),
            f("ltx-2.3-22b-distilled-lora-384-1.1", "ltx-2.3"),
            f("ltx-2.3-spatial-upscaler-x2-1.1", "ltx-2.3"),
            f("ltx-gemma-3-12b-qat", "gemma3"),
            f("acestep_v15_xl_turbo", "acestep"),
            f("acestep_5hz_lm_4b", "qwen3"),
            f("acestep_vae", "ace-step-vae"),
            f("bge-reranker-v2-m3", "xlm-roberta"),
            f("gemma-4-26b-a4b-it", "gemma4"),
            f("hy4-flash", "hy_v4_flash"),
        ];
        let p = plan_parsed(&files);
        let ids: Vec<&str> = p.models.iter().map(|m| m.id.as_str()).collect();
        // Реранкер — своя модель (Task::Rerank), а не пропуск.
        assert_eq!(ids, ["ltx-2-3-22b-dev", "ltx-2-3-22b-distilled-1-1", "acestep-v15-xl-turbo", "bge-reranker-v2-m3", "gemma-4-26b-a4b-it", "hy4-flash"]);
        let dev = &p.models[0];
        assert!(dev.components.iter().any(|(r, _)| r == "text_encoder"));
        assert!(dev.components.iter().any(|(r, _)| r == "distilled_lora"));
        assert!(!p.models[1].components.iter().any(|(r, _)| r == "distilled_lora"));
        assert_eq!(p.models[2].components.len(), 3);
        assert!(p.skipped.is_empty(), "{:?}", p.skipped);
    }

    #[test]
    fn groups_ltx25() {
        let files = vec![
            f("ltx-2.3-spatial-upscaler-x2-1.1", "ltx-2.3"),
            f("ltx-gemma-3-12b-qat", "gemma3"),
            f("ltx-2.3-22b-distilled-1.1", "ltx-2.3"),
            f("ltx-2.5-22b-distilled", "ltx-2.5"),
            f("ltx-gemma-4-12b-2.5", "gemma4_unified_text"),
            f("ltx-2.5-prompt-enhancer", "gemma4"),
            f("ltx-2.5-video-vae-diffusion", "ltx-2.5"),
            f("ltx-2.5-duration-head", "ltx-2.5"),
            f("ltx-2.5-temporal-upscaler-x2-1.0", "ltx-2.5"),
            f("ltx-2.5-22b-ic-lora-pixel-spatial-upscaler-x2-1.0", "ltx-2.5"),
            f("ltx-2.5-22b-dev", "ltx-2.5"),
            f("ltx-2.5-22b-distilled-lora-450", "ltx-2.5"),
            f("ltx-2.5-22b-ic-lora-ingredients-0.9", "ltx-2.5"),
        ];
        let p = plan_parsed(&files);
        let m = p.models.iter().find(|m| m.id == "ltx-2-5-22b-distilled").expect("ltx-2.5");
        let enc = m.components.iter().find(|(r, _)| r == "text_encoder").map(|(_, p)| p.clone());
        assert_eq!(enc, Some(PathBuf::from("/m/ltx-gemma-4-12b-2.5.syn")));
        assert!(m.components.iter().any(|(r, _)| r == "upscaler"));
        for role in ["duration_head", "temporal_upscaler", "detail_lora", "diff_vae"] {
            assert!(m.components.iter().any(|(r, _)| r == role), "{role}");
        }
        assert_eq!(p.models.iter().filter(|m| m.id.starts_with("ltx-2-5")).count(), 3);
        let dev = p.models.iter().find(|m| m.id == "ltx-2-5-22b-dev").expect("ltx-2.5 dev");
        assert!(dev.components.iter().any(|(r, _)| r == "distilled_lora"));
        assert!(!m.components.iter().any(|(r, _)| r == "distilled_lora"), "distilled не берёт дистилл-LoRA");
        for x in [m, dev] {
            assert!(x.components.iter().any(|(r, _)| r == "ic_lora_ingredients"));
        }
        assert!(p.models.iter().any(|m| m.id == "ltx-2-5-prompt-enhancer"));
        let m23 = p.models.iter().find(|m| m.id == "ltx-2-3-22b-distilled-1-1").unwrap();
        assert!(m23.components.iter().any(|(_, p)| p.ends_with("ltx-gemma-3-12b-qat.syn")));
        assert!(p.skipped.is_empty(), "{:?}", p.skipped);
    }
}
