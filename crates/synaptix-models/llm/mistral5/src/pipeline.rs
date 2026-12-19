//! Генерация Mistral 5: токенизатор, сессия, префилл чанками, декод.
//!
//! Рекуррентное состояние GDP назад не откатывается: префикс из кэша берётся,
//! только если новый промпт продолжает уже прогнанные токены; иначе ход
//! считается с нуля.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use synaptix_core::device::Device;
use synaptix_core::grad::no_grad;
use synaptix_core::tensor::Tensor;
use synaptix_llm_common::expert_mirror as em;
use synaptix_llm_common::generate::{eos_set, GenerationConfig, GenerationStats, StreamSink, TokenSampler, INTERRUPTED};
use synaptix_llm_common::moe::ExpertCache;
use synaptix_llm_common::ModelError;
use synaptix_tokenizer::hf::HfTokenizer;
use synaptix_tokenizer::Tokenizer;

use crate::config::Mistral5Config;
use crate::loader::{LoadError, Mistral5Weights};
use crate::model::{Mistral5Model, ModelCache};

#[derive(Debug, thiserror::Error)]
pub enum PipelineError {
    #[error("load: {0}")]
    Load(String),
    #[error("tokenize: {0}")]
    Tokenize(String),
    #[error("model: {0}")]
    Model(#[from] ModelError),
}

/// Чанк префилла.
pub const PREFILL_CHUNK: usize = 2048;
/// Запас VRAM под KV и активации хода.
const VRAM_RESERVE: usize = 3 << 30;
/// Потолок кэша экспертов на префилле при zero-copy.
const ZC_PREFILL_CACHE: usize = 5 << 29;
/// Остаток кэша экспертов на декоде при zero-copy.
const ZC_DECODE_CACHE: usize = 256 << 20;
/// Запас VRAM при раздаче слотов zero-copy.
const ZC_HEADROOM: usize = 1536 << 20;

pub struct Mistral5Pipeline {
    zc: synaptix_llm_common::ZeroCopyMirror,
    pub model: Mistral5Model,
    pub tokenizer: HfTokenizer,
    pub chat_template: Option<String>,
    pub config: Mistral5Config,
    pub path: PathBuf,
    max_seq: usize,
}

impl synaptix_llm_common::MoeZeroCopyModel for Mistral5Pipeline {
    fn zc_mirror(&self) -> &synaptix_llm_common::ZeroCopyMirror {
        &self.zc
    }
}

pub struct Mistral5Session {
    pub cache: ModelCache,
    resume_at: Option<usize>,
    parked: bool,
}

impl Mistral5Session {
    pub fn set_resume_at(&mut self, at: Option<usize>) {
        self.resume_at = at;
    }
    pub fn resume_at(&self) -> Option<usize> {
        self.resume_at
    }
    /// Забыть прогнанные токены: следующий ход считается с нуля.
    pub fn invalidate(&mut self) {
        self.cache.ids.clear();
    }
    pub fn is_parked(&self) -> bool {
        self.parked
    }
    /// Увести состояние в RAM (освободить карту под вложенную генерацию).
    pub fn park_to_host(&mut self) -> Result<usize, PipelineError> {
        if self.parked {
            return Ok(0);
        }
        let n = self.cache.device_bytes();
        self.cache.move_to(Device::Cpu)?;
        self.parked = true;
        Ok(n)
    }
    /// Вернуть состояние на карту.
    pub fn unpark_to(&mut self, device: Device) -> Result<usize, PipelineError> {
        if !self.parked {
            return Ok(0);
        }
        self.cache.move_to(device)?;
        self.parked = false;
        Ok(self.cache.device_bytes())
    }
    pub fn ctx_tokens(&self) -> usize {
        self.cache.max_seq
    }
    pub fn cached_tokens(&self) -> usize {
        self.cache.seq_len()
    }
    pub fn device_bytes(&self) -> usize {
        if self.parked { 0 } else { self.cache.device_bytes() }
    }
    /// Сколько токенов `prompt_ids` можно взять из кэша: весь кэш, если
    /// промпт его продолжает (и остаётся хотя бы один новый токен), иначе 0.
    pub fn reusable(&self, prompt_ids: &[u32]) -> usize {
        let ids = &self.cache.ids;
        if ids.len() < prompt_ids.len() && prompt_ids[..ids.len()] == ids[..] { ids.len() } else { 0 }
    }
}

fn expert_cache(device: Device) -> Option<Arc<ExpertCache>> {
    let Device::Cuda(ord) = device else { return None };
    let bytes = synaptix_core::device::cuda::mem_info(ord).map(|(_, total)| total).unwrap_or(8 << 30);
    Some(ExpertCache::new(device, bytes))
}

impl Mistral5Pipeline {
    pub fn load(path: impl AsRef<Path>, device: Device, max_seq: Option<usize>) -> Result<Self, PipelineError> {
        let path = path.as_ref().to_path_buf();
        let le = |e: LoadError| PipelineError::Load(e.to_string());
        let w = Mistral5Weights::open(&path).map_err(le)?;
        let tokenizer = HfTokenizer::from_bytes(&w.tokenizer_json).map_err(|e| PipelineError::Load(format!("tokenizer.json: {e}")))?;
        let cache = expert_cache(device);
        let stacks = Arc::new(w.expert_stacks());
        let first_moe = w.config.blocks.iter().position(|b| b.ffn == crate::config::Ffn::Moe).unwrap_or(0);
        let lazy = cache.is_some() && em::has_lazy_stacks(&*stacks, first_moe);
        let n_moe = w.config.blocks.iter().filter(|b| b.ffn == crate::config::Ffn::Moe).count();
        let zc_capable = lazy && em::experts_zc_capable(&*stacks);
        let (zc, source) = if lazy {
            let (z, src) = synaptix_llm_common::ZeroCopyMirror::open_arc(stacks, device, "mistral5", n_moe, w.config.moe.experts, 16, zc_capable, zc_capable);
            (z, Some(src))
        } else {
            (synaptix_llm_common::ZeroCopyMirror::empty(device, "mistral5"), None)
        };
        let t0 = Instant::now();
        let guard = synaptix_core::device::cuda::WeightsAllocGuard::for_device(device);
        let mut model = no_grad(|| Mistral5Model::build(&w, device, cache, source, PREFILL_CHUNK))?;
        drop(guard);
        if let Some(pool) = zc.pool() {
            pool.set_reset_slots_on_reclaim(true);
            model.attach_zc(&pool);
            if let Some(cache) = model.expert_cache() {
                cache.set_ceiling(ZC_PREFILL_CACHE);
            }
        }
        zc.resume();
        if zc.pool().is_none() {
            if let Some(c) = model.expert_cache() {
                c.fit_to_vram(VRAM_RESERVE);
            }
        }
        eprintln!(
            "[mistral5] модель поднята за {:.1} с; эксперты {}{}",
            t0.elapsed().as_secs_f64(),
            if lazy { "из бандла (кэш на карте)" } else { "на карте" },
            if zc.pool().is_some() { ", декод MoE zero-copy" } else { "" }
        );
        let max_seq = max_seq.unwrap_or(32768).min(w.config.max_positions);
        Ok(Self { zc, model, tokenizer, chat_template: w.chat_template.clone(), config: w.config.clone(), path, max_seq })
    }

    pub fn placement_probe(&self) -> Option<synaptix_llm_common::placement::PlacementProbe> {
        self.zc.placement()
    }

    pub fn mirror_progress(&self) -> Option<(usize, usize)> {
        self.zc.progress()
    }

    /// Раздать слоты zero-copy (на первом декоде): свободная VRAM за вычетом запаса.
    pub fn size_zc_pool(&self) {
        let Some(pool) = self.zc.pool() else { return };
        if pool.slots_per_layer() != 0 {
            return;
        }
        let Device::Cuda(ord) = self.model.device else { return };
        if let Some(cache) = self.model.expert_cache() {
            cache.set_capacity(ZC_DECODE_CACHE.min(cache.ceiling_bytes()));
        }
        let _ = synaptix_core::memory::cuda_pool::hard_trim_all_pools_device(ord);
        let Ok((free, _)) = synaptix_core::device::cuda::mem_info(ord) else { return };
        let c = &self.config;
        let layers = self.model.n_moe().max(1);
        let fallback = (2 * c.moe.latent * c.moe.expert_hidden) * 17 / 32;
        let per_expert = self.zc.progress().map(|(_, total)| total / (layers * c.moe.experts).max(1)).filter(|&b| b > 0).unwrap_or(fallback);
        let slots = (free.saturating_sub(ZC_HEADROOM + (768 << 20)) / layers / per_expert.max(1)).min(c.moe.experts);
        pool.set_slots_per_layer(slots);
        eprintln!("[mistral5] zero-copy: слотов {slots} на слой ({:.1} ГБ)", (slots * layers * per_expert) as f64 / (1u64 << 30) as f64);
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>, PipelineError> {
        Ok(self.tokenizer.encode(text, false).map_err(|e| PipelineError::Tokenize(e.to_string()))?.ids)
    }

    pub fn decode(&self, ids: &[u32]) -> Result<String, PipelineError> {
        self.tokenizer.decode(ids, false).map_err(|e| PipelineError::Tokenize(e.to_string()))
    }

    pub fn eos_ids(&self) -> Vec<u32> {
        vec![2]
    }

    pub fn max_seq(&self) -> usize {
        self.max_seq
    }

    pub fn kv_bytes_per_token(&self) -> usize {
        self.model.kv_bytes_per_token()
    }

    pub fn release_device_caches(&self) {
        if let Some(pool) = self.zc.pool() {
            pool.release_all();
        }
        if let Some(cache) = self.model.expert_cache() {
            cache.clear();
        }
        if let Device::Cuda(ord) = self.model.device {
            let _ = synaptix_core::device::cuda::synchronize_all(ord);
            let _ = synaptix_core::device::cuda::trim_activations_pool(ord);
        }
    }

    pub fn new_session(&self, ctx: usize) -> Result<Mistral5Session, PipelineError> {
        Ok(Mistral5Session { cache: self.model.make_cache(ctx.max(2))?, resume_at: None, parked: false })
    }

    /// Увеличить ёмкость сессии (KV переносится, состояние GDP сохраняется).
    pub fn grow_session(&self, s: &mut Mistral5Session, ctx: usize) -> Result<(), PipelineError> {
        if ctx > s.cache.max_seq {
            self.model.grow_cache(&mut s.cache, ctx)?;
        }
        Ok(())
    }

    /// Префилл промпта (с продолжением кэша): логиты последней позиции `[1, V]`
    /// F32 и сколько токенов взято из кэша.
    pub fn prefill(&self, s: &mut Mistral5Session, prompt_ids: &[u32], sink: &mut dyn StreamSink) -> Result<(Tensor, usize), PipelineError> {
        if prompt_ids.is_empty() {
            return Err(PipelineError::Tokenize("пустой промпт".into()));
        }
        let reuse = s.reusable(prompt_ids);
        if reuse == 0 && s.cache.seq_len() > 0 {
            self.model.reset_cache(&mut s.cache)?;
        }
        if let Some(pool) = self.zc.pool().filter(|_| prompt_ids.len() - reuse > 1024) {
            pool.release_all();
            if let Some(cache) = self.model.expert_cache() {
                cache.set_capacity(ZC_PREFILL_CACHE.min(cache.ceiling_bytes()));
            }
        }
        let mut hidden = None;
        let mut at = reuse;
        while at < prompt_ids.len() {
            if sink.interrupted() {
                self.model.reset_cache(&mut s.cache)?;
                return Err(PipelineError::Model(ModelError::Forward(INTERRUPTED.into())));
            }
            let end = (at + PREFILL_CHUNK).min(prompt_ids.len());
            let h = no_grad(|| self.model.forward(&prompt_ids[at..end], &mut s.cache, Some(1)));
            let h = match h {
                Ok(h) => h,
                Err(e) => {
                    self.model.reset_cache(&mut s.cache)?;
                    return Err(e.into());
                }
            };
            if end == prompt_ids.len() {
                hidden = Some(h);
            }
            at = end;
        }
        let logits = no_grad(|| self.model.logits(hidden.as_ref().expect("последний чанк")))?;
        Ok((logits, reuse))
    }

    pub fn generate_cached_streaming(&self, s: &mut Mistral5Session, prompt_ids: &[u32], cfg: &GenerationConfig, sink: &mut dyn StreamSink) -> Result<(Vec<u32>, GenerationStats, usize), PipelineError> {
        if s.parked {
            s.unpark_to(self.model.device)?;
        }
        let need = prompt_ids.len() + cfg.max_new_tokens + 1;
        if need > s.cache.max_seq {
            self.grow_session(s, need.min(self.max_seq.max(need)))?;
        }
        let eos = eos_set(cfg);
        let mut sampler = TokenSampler::new(cfg, prompt_ids);
        let t0 = Instant::now();
        let (logits, reuse) = self.prefill(s, prompt_ids, sink)?;
        let prefill_ms = t0.elapsed().as_millis();
        let mut out = Vec::with_capacity(cfg.max_new_tokens);
        if cfg.max_new_tokens == 0 {
            return Ok((out, GenerationStats { prompt_tokens: prompt_ids.len(), new_tokens: 0, prefill_ms, decode_ms: 0 }, reuse));
        }
        self.size_zc_pool();
        let t1 = Instant::now();
        let mut tok = sampler.sample(&logits)?;
        loop {
            out.push(tok);
            if !sink.on_token(tok) || eos.contains(&tok) || out.len() >= cfg.max_new_tokens || s.cache.seq_len() + 1 >= s.cache.max_seq {
                break;
            }
            let h = no_grad(|| self.model.forward(&[tok], &mut s.cache, Some(1)))?;
            let l = no_grad(|| self.model.logits(&h))?;
            tok = sampler.sample(&l)?;
        }
        let st = GenerationStats { prompt_tokens: prompt_ids.len(), new_tokens: out.len(), prefill_ms, decode_ms: t1.elapsed().as_millis() };
        Ok((out, st, reuse))
    }

    pub fn generate_streaming(&self, prompt_ids: &[u32], cfg: &GenerationConfig, sink: &mut dyn StreamSink) -> Result<(Vec<u32>, GenerationStats), PipelineError> {
        let mut s = self.new_session(prompt_ids.len() + cfg.max_new_tokens + 1)?;
        let (out, st, _) = self.generate_cached_streaming(&mut s, prompt_ids, cfg, sink)?;
        Ok((out, st))
    }
}
