//! Улучшатель промпта Ideogram 4.6 («magic prompt», `lora_magic_prompt.py`):
//! Qwen3-VL-8B с LoRA `magic_prompt_lora`, вмёрженной в отдельный бандл
//! (`synaptix quantize <Qwen3-VL-8B> … --lora <magic_prompt_lora>`), пишет
//! из простого промпта структурированное JSON-описание.
//!
//! Вызовы как при обучении:
//! - картинка по тексту — два: промпт → бриф (`text_to_image_brief`), бриф →
//!   описание (`text_to_image_caption`); ход пользователя
//!   `Aspect ratio: {ar}\nPrompt: {text}`;
//! - правка — один (`image_to_image`): сначала картинки-референсы (длинная
//!   сторона ≤ 1024), затем соотношения их сторон и сам запрос.
//!
//! Сэмплинг — из `generation_config.json` адаптера: t 0,7, top-k 20,
//! top-p 0,8. Системные подсказки — из `system_prompts.json` (лежит в бандле
//! Ideogram, `magic_prompt_lora/`).

use std::path::{Path, PathBuf};

use synaptix_core::{device::Device, dtype::DType, tensor::Tensor};
use synaptix_llm_common::generate::{GenerationConfig, StreamSink};
use synaptix_llm_qwen3_next_hybrid::pipeline::{HybridPipeline, MediaInput};

use crate::caption;
use crate::{IdeogramError, Result};

/// Файл системных подсказок в бандле Ideogram.
pub const SYSTEM_PROMPTS: &str = "magic_prompt_lora/system_prompts.json";
const MAX_NEW_TOKENS: usize = 4096;
/// Обучение ужимало референсы до этой длинной стороны.
const REFERENCE_MAX_SIDE: usize = 1024;
const EOS: [u32; 2] = [151645, 151643];

/// Три системные подсказки, на которых училась LoRA.
#[derive(Debug, Clone)]
pub struct SystemPrompts {
    pub brief: String,
    pub caption: String,
    pub edit: String,
}

impl SystemPrompts {
    pub fn from_json(bytes: &[u8]) -> Result<Self> {
        let v: serde_json::Value =
            serde_json::from_slice(bytes).map_err(|e| IdeogramError::Config(format!("system_prompts.json: {e}")))?;
        let get = |k: &str| -> Result<String> {
            v.get(k)
                .and_then(|x| x.get("text"))
                .and_then(|x| x.as_str())
                .map(str::to_string)
                .ok_or_else(|| IdeogramError::Config(format!("system_prompts.json: нет {k}")))
        };
        Ok(Self { brief: get("text_to_image_brief")?, caption: get("text_to_image_caption")?, edit: get("image_to_image")? })
    }
}

/// Результат: описание для модели и бриф, из которого оно написано (у
/// правки брифа нет).
#[derive(Debug, Clone)]
pub struct Expansion {
    pub caption: String,
    pub brief: Option<String>,
}

pub struct MagicPrompt {
    pipe: HybridPipeline,
    prompts: SystemPrompts,
    image_pad: u32,
}

/// Сток токенов: копит id, обрывает на EOS.
struct Collect(Vec<u32>);

impl StreamSink for Collect {
    fn on_token(&mut self, id: u32) -> bool {
        self.0.push(id);
        !EOS.contains(&id)
    }
}

impl MagicPrompt {
    /// Бандл улучшателя рядом с бандлом Ideogram: `<имя>-magic-prompt.syn`
    /// в том же каталоге (у каталога HF — внутри него).
    pub fn locate(model: &Path) -> Option<PathBuf> {
        let cand = if model.is_dir() {
            model.join("magic-prompt.syn")
        } else {
            let stem = model.file_stem()?.to_str()?;
            let base = stem.trim_end_matches("-dev");
            model.with_file_name(format!("{base}-magic-prompt.syn"))
        };
        cand.is_file().then_some(cand)
    }

    pub fn open(path: &Path, prompts: SystemPrompts, device: Device) -> Result<Self> {
        let t0 = std::time::Instant::now();
        let mut pipe = HybridPipeline::load(path, device, DType::BF16).map_err(|e| IdeogramError::Load(format!("улучшатель: {e}")))?;
        pipe.load_vision(path, DType::BF16).map_err(|e| IdeogramError::Load(format!("улучшатель, зрение: {e}")))?;
        let image_pad = pipe
            .config
            .image_token_id
            .ok_or_else(|| IdeogramError::Config("улучшатель: в config.json нет image_token_id".into()))?;
        eprintln!("[ideogram] улучшатель промпта загружен за {:.1} с", t0.elapsed().as_secs_f64());
        Ok(Self { pipe, prompts, image_pad })
    }

    /// Один вызов: системная подсказка, картинки, текст пользователя.
    fn generate(&self, system: &str, images: &[Tensor], user: &str, seed: u64) -> Result<String> {
        let mut text = format!("<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n");
        let mut embeds = Vec::new();
        let mut grids = Vec::new();
        let mut slots: Vec<Vec<Tensor>> = Vec::new();
        let dir = std::env::temp_dir().join(format!("ideogram-magic-{}", std::process::id()));
        std::fs::create_dir_all(&dir).map_err(|e| IdeogramError::Load(format!("{}: {e}", dir.display())))?;
        for (i, img) in images.iter().enumerate() {
            let d = img.dims();
            let (h, w) = (d[1], d[2]);
            let s = (REFERENCE_MAX_SIDE as f64 / h.max(w) as f64).min(1.0);
            let (nw, nh) = (((w as f64 * s).round() as usize).max(1), ((h as f64 * s).round() as usize).max(1));
            let small = crate::snapback::resize_bicubic(img, nw, nh)?;
            let p = dir.join(format!("ref{i}.png"));
            synaptix_io::image::png::save_image(&small, &p).map_err(|e| IdeogramError::Load(format!("{}: {e}", p.display())))?;
            let (f, g, ds) =
                self.pipe.encode_image_deepstack(&p, Some(16384)).map_err(|e| IdeogramError::Load(format!("улучшатель, картинка: {e}")))?;
            let _ = std::fs::remove_file(&p);
            text.push_str("<|vision_start|>");
            text.push_str(&"<|image_pad|>".repeat(f.dims()[0]));
            text.push_str("<|vision_end|>");
            embeds.push(f);
            grids.push(g);
            if !ds.is_empty() {
                if slots.is_empty() {
                    slots = vec![Vec::new(); ds.len()];
                }
                for (k, t) in ds.into_iter().enumerate() {
                    slots[k].push(t);
                }
            }
        }
        let _ = std::fs::remove_dir(&dir);
        text.push_str(user);
        text.push_str("<|im_end|>\n<|im_start|>assistant\n");
        let ids = self.pipe.encode(&text).map_err(|e| IdeogramError::Tokenizer(e.to_string()))?;
        let mut inputs = Vec::new();
        if !embeds.is_empty() {
            let r: Vec<&Tensor> = embeds.iter().collect();
            let mut deepstack = Vec::with_capacity(slots.len());
            for s in &slots {
                let r: Vec<&Tensor> = s.iter().collect();
                deepstack.push(Tensor::cat(&r, 0)?);
            }
            inputs.push(MediaInput { pad: self.image_pad, embeds: Tensor::cat(&r, 0)?, grids, layouts: Vec::new(), deepstack });
        }
        let cfg = GenerationConfig {
            max_new_tokens: MAX_NEW_TOKENS,
            temperature: 0.7,
            top_k: 20,
            top_p: 0.8,
            seed,
            eos_token_ids: EOS.to_vec(),
            ..Default::default()
        };
        let mut sink = Collect(Vec::new());
        self.pipe
            .generate_with_media(&ids, &inputs, cfg, &mut sink)
            .map_err(|e| IdeogramError::Load(format!("улучшатель: {e}")))?;
        let out = sink.0;
        if out.len() >= MAX_NEW_TOKENS && !out.last().is_some_and(|t| EOS.contains(t)) {
            return Err(IdeogramError::Config(format!("улучшатель упёрся в {MAX_NEW_TOKENS} токенов — ответ оборван")));
        }
        let body: Vec<u32> = out.into_iter().filter(|t| !EOS.contains(t)).collect();
        self.pipe.decode(&body).map_err(|e| IdeogramError::Tokenizer(e.to_string()))
    }

    /// Развернуть промпт. `aspect` — соотношение сторон выхода (`W:H`) для
    /// картинки по тексту; `references` — исходные картинки правки `[3, H,
    /// W]` в [0, 1] (первая — та, что правится).
    pub fn expand(&self, prompt: &str, aspect: &str, references: &[Tensor], seed: u64) -> Result<Expansion> {
        let t0 = std::time::Instant::now();
        let out = if references.is_empty() {
            let brief_resp = self.generate(&self.prompts.brief, &[], &format!("Aspect ratio: {aspect}\nPrompt: {prompt}"), seed)?;
            let brief = caption::brief(&brief_resp).map_err(IdeogramError::Config)?;
            let resp = self.generate(&self.prompts.caption, &[], &format!("Aspect ratio: {aspect}\nPrompt: {brief}"), seed)?;
            Expansion { caption: caption::text_to_image_caption(&resp).map_err(IdeogramError::Config)?, brief: Some(brief) }
        } else {
            let lines: Vec<String> = references
                .iter()
                .enumerate()
                .map(|(i, r)| format!("  image {}: {}", i + 1, caption::lowest_terms_aspect(r.dims()[2], r.dims()[1])))
                .collect();
            let user = format!("REFERENCE IMAGE ASPECT RATIOS:\n{}\n\nUSER PROMPT:\n{prompt}", lines.join("\n"));
            let resp = self.generate(&self.prompts.edit, references, &user, seed)?;
            Expansion { caption: caption::instruction_caption(&resp).map_err(IdeogramError::Config)?, brief: None }
        };
        // В журнал — что ушло в DiT: по нему видно, откуда на картинке лишняя
        // или искажённая надпись (улучшатель иногда добавляет свои элементы).
        eprintln!("[ideogram] промпт развёрнут за {:.1} с (зерно {seed}, референсов {})", t0.elapsed().as_secs_f64(), references.len());
        eprintln!("[ideogram] исходный промпт: {prompt}");
        if let Some(b) = &out.brief {
            eprintln!("[ideogram] бриф: {}", b.replace('\n', " ⏎ "));
        }
        eprintln!("[ideogram] описание: {}", out.caption);
        Ok(out)
    }
}
