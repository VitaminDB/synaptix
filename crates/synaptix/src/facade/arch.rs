//! Единая детекция архитектуры моделей (заменяет дубли в CLI/адаптерах).
//! Первичный источник — `config.json` `model_type` (HF-каталог или `.syn`-бандл);
//! fallback — `BundleMeta.arch` из бандла, если config.json отсутствует.

use std::path::Path;

use synaptix_bundle::Bundle;
use synaptix_io::WeightLoader as _;


/// Читает файл из HF-каталога, `.syn`-бандла или `.gguf` (у GGUF файлы
/// `config.json`/`tokenizer.json`/… синтезирует маппер).
pub fn read_model_file(model: &Path, name: &str) -> Option<Vec<u8>> {
    synaptix_io::weights::read_model_file(model, name)
}

/// `model_type` из config.json. None, если файла/поля нет.
pub fn model_type(path: &Path) -> Option<String> {
    let bytes = read_model_file(path, "config.json")?;
    let v: serde_json::Value = serde_json::from_slice(&bytes).ok()?;
    v.get("model_type")
        .and_then(|x| x.as_str())
        .map(str::to_string)
}

/// Квант-форматы весов файла модели: `(формат, число тензоров)` по
/// убыванию числа; пусто у плотного бандла и HF-каталога. Для панели
/// моделей и предупреждения о двойном кванте при перекодировке.
pub fn bundle_quant_formats(path: &Path) -> Vec<(String, usize)> {
    if path.is_dir() || !synaptix_io::weights::is_model_file(path) {
        return Vec::new();
    }
    let Ok(l) = synaptix_io::SynBundleLoader::open(path) else { return Vec::new() };
    let mut counts: std::collections::BTreeMap<String, usize> = std::collections::BTreeMap::new();
    for name in l.names() {
        if name.ends_with(".qpacked") || name.ends_with(".qscales") {
            continue;
        }
        if let Some(kind) = l.quant_kind(name) {
            *counts.entry(synaptix_bundle::quant_layout::format_key(kind)).or_default() += 1;
        }
    }
    let mut v: Vec<(String, usize)> = counts.into_iter().collect();
    v.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    v
}

/// В бандле есть квант-веса с общим множителем (`quant_globals.json`,
/// заводской ModelOpt NVFP4).
pub fn bundle_has_quant_globals(path: &Path) -> bool {
    if path.is_dir() || !synaptix_io::weights::is_model_file(path) || synaptix_io::weights::is_gguf_model(path) {
        return false;
    }
    Bundle::open(path).is_ok_and(|b| !synaptix_bundle::quant_layout::read_globals(&b).is_empty())
}

/// `arch` из метаданных `.syn`-бандла (fallback). None для HF-каталога/пустого.
fn bundle_arch(path: &Path) -> Option<String> {
    if path.is_dir() || synaptix_io::weights::is_gguf_model(path) {
        return None;
    }
    let b = Bundle::open(path).ok()?;
    let a = b.meta().arch.clone();
    if a.is_empty() {
        None
    } else {
        Some(a)
    }
}

/// Универсальный ключ архитектуры: config.json `model_type`, иначе
/// `BundleMeta.arch`. Используется детекторами всех подсистем.
pub fn arch_key(path: &Path) -> Option<String> {
    model_type(path)
        .filter(|s| !s.is_empty())
        .or_else(|| bundle_arch(path))
}

pub fn config_max_seq(path: &Path) -> Option<usize> {
    let bytes = read_model_file(path, "config.json")?;
    let v: serde_json::Value = serde_json::from_slice(&bytes).ok()?;
    // Окно позиций: `max_position_embeddings`, а у моделей без него (Inkling-2:
    // позиции через относительный bias) — `model_max_length`.
    let field = |v: &serde_json::Value| {
        v.get("max_position_embeddings")
            .or_else(|| v.get("model_max_length"))
            .and_then(|x| x.as_u64())
            .map(|x| x as usize)
    };
    let v = v.get("text_config").filter(|t| field(t).is_some()).unwrap_or(&v);
    let max = field(v)?;
    // Тип `rope_scaling`, который движок не применяет, — ёмкость по исходному
    // контексту (см. `synaptix_llm_common::rope_scaling::resolve`).
    let cap = v
        .get("rope_scaling")
        .filter(|rs| {
            let kind = rs
                .get("rope_type")
                .or_else(|| rs.get("type"))
                .and_then(|t| t.as_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            !matches!(kind.as_str(), "" | "default" | "linear" | "llama3" | "yarn")
        })
        .and_then(|rs| rs.get("original_max_position_embeddings"))
        .and_then(|x| x.as_u64())
        .map(|x| x as usize);
    Some(cap.map_or(max, |c| c.min(max)))
}

/// LLM-архитектура — определяет, какой pipeline грузить.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LlmArch {
    Qwen3,
    Hybrid,
    Llama,
    Lfm3,
    Gemma3,
    Gemma4,
    MuseGlimmer,
    Qwen4Exp,
    Inkling2,
    Hy4Flash,
    GptOss,
    /// Mistral 5 (Nano): GDP + MQA без RoPE, широкий остаток, латентный MoE MXFP4.
    Mistral5,
    Ling32,
}

/// `qwen3_next`/`qwen3_5`/`qwen3_6`/`qwen3_5_moe`/`minicpmv4_7` → гибрид
/// (GatedDeltaNet + full-attn, плотный MLP или Qwen-MoE);
/// `qwen4_exp` → Qwen4Exp (GatedDeltaNet + QSA + MoE + PLE); `inkling2_loop` →
/// Inkling2 (зацикленный трансформер с MoE, свой пайплайн); `llama` → Llama;
/// `gemma`/`gemma3` → Gemma3; `gemma4` → Gemma4 (MoE + широкие global-слои);
/// остальное → Qwen3 (dense/MoE).
pub fn detect_llm_arch(path: &Path) -> Result<LlmArch, String> {
    let key = arch_key(path)
        .ok_or_else(|| format!("config.json/arch не найдены в {}", path.display()))?;
    Ok(match key.as_str() {
        // WeMM-Video (Tencent): тот же Qwen3.5-MoE с башней Qwen3-VL; аудио-
        // энкодер (Whisper + Q-Former) в бандле, движком пока не исполняется.
        // MiniCPM-V 4.7: текст — Qwen3.5-гибрид (`text_config.model_type`
        // `qwen3_5_text` / `qwen3_5_moe_text`), башня зрения своя.
        "qwen3_next" | "qwen3_5" | "qwen3_6" | "qwen3_5_moe" | "minicpmv4_7" | "wemm_qwen3_5_moe" | "moss_audio" | "musicflamingo" | "qwen3_omni_moe" | "qwen3_vl" => LlmArch::Hybrid,
        "llama" => LlmArch::Llama,
        "lfm3" => LlmArch::Lfm3,
        "gemma" | "gemma3" | "gemma3_text" => LlmArch::Gemma3,
        "gemma4" | "gemma4_text" => LlmArch::Gemma4,
        "muse_glimmer" | "muse_glimmer_text" => LlmArch::MuseGlimmer,
        "qwen4_exp" | "qwen4_exp_text" | "qwen4_moe" | "qwen4_moe_text" => LlmArch::Qwen4Exp,
        "inkling2_loop" | "inkling2_loop_text" | "inkling2" => LlmArch::Inkling2,
        "hy_v4_flash" | "hy_v4_flash_text" => LlmArch::Hy4Flash,
        "gpt_oss" => LlmArch::GptOss,
        "mistral5" => LlmArch::Mistral5,
        "bailing_moe_v3_vl" | "bailing_hybrid" | "bailing_moe_v3" => LlmArch::Ling32,
        _ if has_moe_experts(path) => {
            return Err(format!(
                "{key}: MoE-вариант этой архитектуры движок пока не исполняет (плотный Qwen3-путь не знает экспертов)"
            ))
        }
        _ => LlmArch::Qwen3,
    })
}

/// Плотный путь Qwen3 молча загрузил бы MoE-модель (`qwen3_moe`, `qwen2_moe`,
/// `mixtral`…) без экспертов и упал бы на весах или выдал мусор.
pub fn has_moe_experts(path: &Path) -> bool {
    let Some(bytes) = read_model_file(path, "config.json") else {
        return false;
    };
    let Ok(v) = serde_json::from_slice::<serde_json::Value>(&bytes) else {
        return false;
    };
    let v = v.get("text_config").unwrap_or(&v);
    ["num_experts", "num_local_experts", "n_routed_experts"]
        .iter()
        .any(|k| v.get(*k).and_then(|x| x.as_u64()).is_some_and(|n| n > 0))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model_dir(tag: &str, config: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("synaptix-arch-{tag}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), config).unwrap();
        dir
    }

    #[test]
    fn moe_config_on_dense_path_is_refused() {
        let moe = model_dir("moe", r#"{"model_type": "qwen3_moe", "num_experts": 128}"#);
        assert!(detect_llm_arch(&moe).unwrap_err().contains("qwen3_moe"));
        let dense = model_dir("dense", r#"{"model_type": "qwen3", "num_experts": 0}"#);
        assert_eq!(detect_llm_arch(&dense).unwrap(), LlmArch::Qwen3);
        let _ = std::fs::remove_dir_all(moe);
        let _ = std::fs::remove_dir_all(dense);
    }

    #[test]
    fn unknown_rope_scaling_caps_max_seq() {
        let d = model_dir(
            "rope",
            r#"{"max_position_embeddings": 131072,
                "rope_scaling": {"type": "longrope", "original_max_position_embeddings": 4096}}"#,
        );
        assert_eq!(config_max_seq(&d), Some(4096));
        let y = model_dir(
            "yarn",
            r#"{"max_position_embeddings": 131072,
                "rope_scaling": {"rope_type": "yarn", "original_max_position_embeddings": 32768}}"#,
        );
        assert_eq!(config_max_seq(&y), Some(131072));
        let _ = std::fs::remove_dir_all(d);
        let _ = std::fs::remove_dir_all(y);
    }

    #[test]
    fn model_max_length_in_text_config() {
        // Inkling-2: окно — `text_config.model_max_length`; `max_position_embeddings`
        // есть только у MTP-драфтера и окном основной модели не считается.
        let d = model_dir(
            "inkling",
            r#"{"model_type": "inkling2_loop",
                "text_config": {"model_max_length": 1048576, "hidden_size": 2304},
                "mtp_config": {"max_position_embeddings": 4096}}"#,
        );
        assert_eq!(config_max_seq(&d), Some(1048576));
        let _ = std::fs::remove_dir_all(d);
    }
}

/// Принимает ли языковая модель картинки — без загрузки, по `config.json` и
/// бандлу; правила те же, что у [`crate::facade::llm::Llm::supports_media`]:
/// Gemma4 и Hy4-flash — `image_token_id` и `vision_config`; Qwen-гибрид и Qwen4Exp —
/// `image_token_id` и башня в бандле; Muse Glimmer и Inkling-2 — `vision_config`;
/// Mistral 5 — `vision_encoder`.
/// Для каталога службы: найти модель со зрением, не поднимая все подряд.
pub fn config_supports_media(path: &Path) -> bool {
    let Some(bytes) = read_model_file(path, "config.json") else { return false };
    let Ok(v) = serde_json::from_slice::<serde_json::Value>(&bytes) else { return false };
    let image_token = v.get("image_token_id").is_some_and(|x| x.as_u64().is_some());
    let vision_config = v.get("vision_config").is_some_and(|x| !x.is_null());
    match detect_llm_arch(path) {
        Ok(LlmArch::Gemma4) => image_token && vision_config,
        Ok(LlmArch::MuseGlimmer | LlmArch::Inkling2) => vision_config,
        Ok(LlmArch::Hy4Flash) => image_token && vision_config,
        Ok(LlmArch::Hybrid) => image_token && bundle_has_vision_hybrid(path),
        Ok(LlmArch::Qwen4Exp) => image_token && bundle_has_vision_qwen4(path),
        Ok(LlmArch::Ling32) => image_token && bundle_has_vision_ling32(path),
        // Mistral 5: config.json — это params.json с башней в `vision_encoder`.
        Ok(LlmArch::Mistral5) => v.get("vision_encoder").is_some_and(|x| x.is_object()),
        _ => false,
    }
}

#[cfg(feature = "engine")]
fn bundle_has_vision_ling32(path: &Path) -> bool {
    synaptix_llm_ling32::Ling32Pipeline::bundle_has_vision(path)
}
#[cfg(not(feature = "engine"))]
fn bundle_has_vision_ling32(_path: &Path) -> bool {
    false
}

#[cfg(feature = "engine")]
fn bundle_has_vision_hybrid(path: &Path) -> bool {
    synaptix_llm_qwen3_next_hybrid::pipeline::HybridPipeline::bundle_has_vision(path)
}
#[cfg(not(feature = "engine"))]
fn bundle_has_vision_hybrid(_path: &Path) -> bool {
    false
}
#[cfg(feature = "engine")]
fn bundle_has_vision_qwen4(path: &Path) -> bool {
    synaptix_llm_qwen4_exp::pipeline::Qwen4ExpPipeline::bundle_has_vision(path)
}
#[cfg(not(feature = "engine"))]
fn bundle_has_vision_qwen4(_path: &Path) -> bool {
    false
}

#[cfg(test)]
mod media_tests {
    /// На реальных бандлах библиотеки (если они есть): у Gemma-4 E4B и Hy4-flash
    /// зрение есть, у Qwen3-1.7B — нет.
    #[test]
    fn media_from_config() {
        let lib = std::path::Path::new(concat!(env!("HOME"), "/Storage/Нейросети/Модели/llm"));
        let gemma = lib.join("gemma-4-e4b-it.syn");
        if gemma.exists() {
            assert!(super::config_supports_media(&gemma));
        }
        let hy4 = lib.join("hy4-flash.syn");
        if hy4.exists() {
            assert!(super::config_supports_media(&hy4));
        }
        let qwen3 = lib.join("qwen3-1.7b.syn");
        if qwen3.exists() {
            assert!(!super::config_supports_media(&qwen3));
        }
    }
}
