//! Высокоуровневый пайплайн Ling-3.2-Air: загрузка `.syn`, зеркало NVFP4-экспертов в RAM,
//! чанкованный префилл и декод через CUDA-граф.

use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use synaptix_core::device::Device;
use synaptix_core::dtype::DType;
use synaptix_core::grad::no_grad;
use synaptix_core::tensor::Tensor;
use synaptix_llm_common::expert_mirror as em;
use synaptix_llm_common::generate::{
    eos_set, GenerationConfig, GenerationStats, StreamSink, TokenSampler, INTERRUPTED,
};
use synaptix_llm_common::kv_head::{KvHeadBundle, KvHeadPipeline, KvHeadSession};
use synaptix_llm_common::moe::ExpertSource;
use synaptix_llm_common::moe_zc::ZcPool;
use synaptix_llm_common::placement::PlacementProbe;
use synaptix_llm_common::ModelError;
use synaptix_tokenizer::hf::HfTokenizer;
use synaptix_tokenizer::Tokenizer;

use crate::config::Ling32Config;
use crate::loader::{Ling32Weights, LoadError};
use crate::model::{KdaSnapshot, Ling32Model, ModelCache};
use crate::vision::{
    collect_chunk_splice, compute_mrope_positions, slice_pos3, Ling32MediaInput, Ling32VideoInfo,
    Ling32Vision,
};

const PREFILL_CHUNK: usize = 8192;
const VRAM_RESERVE_BYTES: usize = 3200 << 20;

#[derive(Debug, thiserror::Error)]
pub enum PipelineError {
    #[error("load: {0}")]
    Load(String),
    #[error("tokenize: {0}")]
    Tokenize(String),
    #[error("model: {0}")]
    Model(#[from] ModelError),
}

pub struct Ling32Session {
    pub cache: ModelCache,
    snap: Option<KdaSnapshot>,
    resume_at: Option<usize>,
    parked: bool,
    device: Device,
}

impl Ling32Session {
    pub fn ctx_tokens(&self) -> usize {
        self.cache.max_seq
    }
    pub fn cached_tokens(&self) -> usize {
        self.cache.seq_len()
    }
    pub fn set_resume_at(&mut self, at: Option<usize>) {
        self.resume_at = at;
    }
    pub fn resume_at(&self) -> Option<usize> {
        self.resume_at
    }
    pub fn invalidate(&mut self) {
        let _ = self.cache.reset();
        self.snap = None;
    }
    pub fn device_bytes(&self) -> usize {
        if self.parked { 0 } else { self.cache.device_bytes() }
    }
    pub fn park_to_host(&mut self) -> Result<usize, PipelineError> {
        if self.parked {
            return Ok(0);
        }
        let n = self.cache.device_bytes();
        self.device = self.cache.move_to(Device::Cpu)?;
        self.parked = true;
        Ok(n)
    }
    pub fn unpark_to(&mut self, device: Device) -> Result<usize, PipelineError> {
        if !self.parked {
            return Ok(0);
        }
        self.cache.move_to(device)?;
        self.parked = false;
        Ok(self.cache.device_bytes())
    }
    pub fn is_parked(&self) -> bool {
        self.parked
    }
    /// Сколько префиксных токенов `prompt_ids` можно переиспользовать:
    /// 1) полное совпадение всего кэша;
    /// 2) совпадение со снимком KDA на конце прошлого префилла (откат до снимка без перепрефилла всего контекста).
    pub fn reusable(&self, prompt_ids: &[u32]) -> usize {
        let ids = &self.cache.ids;
        if !ids.is_empty() && prompt_ids.len() > ids.len() && &prompt_ids[..ids.len()] == ids.as_slice() {
            return ids.len();
        }
        if let Some(cp) = &self.snap {
            if cp.len > 0
                && cp.len <= ids.len()
                && prompt_ids.len() > cp.len
                && &prompt_ids[..cp.len] == &ids[..cp.len]
            {
                return cp.len;
            }
        }
        0
    }
}

impl KvHeadSession for Ling32Session {
    fn export_kv_head(&self) -> Result<Option<KvHeadBundle>, ModelError> {
        self.cache.export_kv_head(self.snap.as_ref())
    }
}

pub struct Ling32Pipeline {
    pub model: Ling32Model,
    pub tokenizer: HfTokenizer,
    pub chat_template: Option<String>,
    pub max_seq: usize,
    placement: Option<PlacementProbe>,
    vision: Option<Ling32Vision>,
}

impl Ling32Pipeline {
    pub fn load(path: impl AsRef<Path>, device: Device, max_seq_override: Option<usize>) -> Result<Self, PipelineError> {
        let w = Ling32Weights::open(path).map_err(|e: LoadError| PipelineError::Load(e.to_string()))?;
        let max_seq = max_seq_override
            .unwrap_or(w.config.text.max_position_embeddings)
            .min(w.config.text.max_position_embeddings);

        let tokenizer = HfTokenizer::from_bytes(&w.tokenizer_json)
            .map_err(|e| PipelineError::Tokenize(e.to_string()))?;
        let chat_template = w.chat_template.clone();

        // Закреплённое зеркало NVFP4-экспертов в RAM (~63.3 ГБ) для zero-copy декода
        let stacks = Arc::new(w.stacks());
        let ranges = em::mirror_ranges_natural(&*stacks, device);
        let experts_bytes: u64 = ranges.iter().map(|r| r.bytes.len() as u64).sum();
        let (host_mirror, mirror_budget) = if device.is_cuda() {
            match em::host_mirror(&ranges, "ling32") {
                Some((g, b)) => (Some(g), Some(b as u64)),
                None => (None, None),
            }
        } else {
            (None, None)
        };
        let expert_source: Arc<dyn ExpertSource> = Arc::new(em::BundleExperts::new(stacks.clone()));

        let n_moe = w.config.text.num_hidden_layers.saturating_sub(w.config.text.first_k_dense_replace);
        let zc_pool = host_mirror.is_some().then(|| {
            let pool = ZcPool::new(device);
            pool.set_min_slots(8);
            pool
        });

        let placement = (n_moe > 0 && w.config.text.num_experts > 0).then(|| {
            PlacementProbe::for_zc(
                n_moe,
                w.config.text.num_experts,
                experts_bytes,
                zc_pool.clone(),
                mirror_budget,
            )
        });

        // Сначала загружаем плотные веса, чтобы измерить точную свободную VRAM без гаданий
        let model = Ling32Model::load(&w, device, max_seq, 0, expert_source, zc_pool.clone(), host_mirror)?;

        if let Some(pool) = &zc_pool {
            let free = match device {
                Device::Cuda(ord) => synaptix_core::device::cuda::mem_info(ord)
                    .map(|(f, _)| f)
                    .unwrap_or(0),
                _ => 0,
            };
            let kv_est: usize = 7 * max_seq * (w.config.text.kv_lora_rank + w.config.text.qk_rope_head_dim) * 2;
            let avail = free.saturating_sub(kv_est + VRAM_RESERVE_BYTES);
            let inter = w.config.text.moe_intermediate_size;
            let h = w.config.text.hidden_size;
            let slot_bytes = synaptix_core::quant::matrix_blob_bytes(synaptix_core::dtype::DType::NVFP4, 2 * inter, h)
                .and_then(|(a, b)| {
                    synaptix_core::quant::matrix_blob_bytes(synaptix_core::dtype::DType::NVFP4, h, inter)
                        .map(|(c, d)| a + b + c + d)
                })
                .unwrap_or(3_317_760);
            let per_layer = (avail / (n_moe.max(1) * slot_bytes)).clamp(16, w.config.text.num_experts);
            eprintln!(
                "[ling32] VRAM-слотов на MoE-слой: {per_layer}/{} (свободно после плотных весов {:.1} ГБ, слот {:.2} МБ)",
                w.config.text.num_experts,
                free as f64 / 1e9,
                slot_bytes as f64 / (1024.0 * 1024.0),
            );
            pool.set_slots_per_layer(per_layer);
        }

        if let Some(m) = model.host_mirror() {
            m.resume();
        }
        Ok(Self { model, tokenizer, chat_template, max_seq, placement, vision: None })
    }

    /// Есть ли в `.syn`-бандле веса vision-башни (`model.visual.*`).
    pub fn bundle_has_vision(path: impl AsRef<Path>) -> bool {
        synaptix_vlm_qwen3::bundle_has_vision(path)
    }

    pub fn has_vision(&self) -> bool {
        self.vision.is_some()
    }

    pub fn load_vision(&mut self, path: impl AsRef<Path>, dtype: DType) -> Result<bool, PipelineError> {
        if self.vision.is_some() {
            return Ok(true);
        }
        if !Self::bundle_has_vision(path.as_ref()) {
            return Ok(false);
        }
        let v = Ling32Vision::load_from_bundle(path, self.model.device, dtype)?;
        self.vision = Some(v);
        Ok(true)
    }

    pub fn release_vision(&mut self) {
        self.vision = None;
    }

    pub fn image_limits(&self, max_tokens: Option<usize>) -> Result<synaptix_vlm_qwen3::PreprocessLimits, PipelineError> {
        let v = self
            .vision
            .as_ref()
            .ok_or_else(|| PipelineError::Load("vision-башня Ling-3.2-Air не загружена".into()))?;
        Ok(v.image_limits(max_tokens))
    }

    pub fn encode_image(
        &self,
        path: impl AsRef<Path>,
        limits: synaptix_vlm_qwen3::PreprocessLimits,
    ) -> Result<(Tensor, (usize, usize)), PipelineError> {
        let v = self
            .vision
            .as_ref()
            .ok_or_else(|| PipelineError::Load("vision-башня Ling-3.2-Air не загружена".into()))?;
        Ok(v.encode_image(path, limits)?)
    }

    pub fn encode_video_with_info(
        &self,
        path: impl AsRef<Path>,
    ) -> Result<(Tensor, Ling32VideoInfo), PipelineError> {
        self.encode_video_limited(path, synaptix_vlm_qwen3::VideoLimits::default())
    }

    pub fn encode_video_limited(
        &self,
        path: impl AsRef<Path>,
        limits: synaptix_vlm_qwen3::VideoLimits,
    ) -> Result<(Tensor, Ling32VideoInfo), PipelineError> {
        let v = self
            .vision
            .as_ref()
            .ok_or_else(|| PipelineError::Load("vision-башня Ling-3.2-Air не загружена".into()))?;
        Ok(v.encode_video_limited(path, limits)?)
    }

    pub fn placement_probe(&self) -> Option<PlacementProbe> {
        self.placement.clone()
    }

    pub fn config(&self) -> &Ling32Config {
        &self.model.config
    }

    pub fn new_cache(&self) -> Result<ModelCache, PipelineError> {
        Ok(ModelCache::new(&self.model.config, self.max_seq, self.model.device)?)
    }

    pub fn kv_bytes_per_token(&self) -> usize {
        let n_mla = (0..self.model.config.text.num_hidden_layers)
            .filter(|&l| self.model.config.is_mla(l))
            .count();
        n_mla * (self.model.config.text.kv_lora_rank + self.model.config.text.qk_rope_head_dim) * 2
    }

    pub fn new_session(&self, max_seq: usize) -> Result<Ling32Session, PipelineError> {
        let cap = max_seq.min(self.max_seq).max(16);
        let cache = ModelCache::new(&self.model.config, cap, self.model.device)?;
        Ok(Ling32Session { cache, snap: None, resume_at: None, parked: false, device: self.model.device })
    }

    pub fn grow_session(&self, s: &mut Ling32Session, new_max: usize) -> Result<(), PipelineError> {
        let cap = new_max.min(self.max_seq).max(s.cache.max_seq);
        if cap <= s.cache.max_seq {
            return Ok(());
        }
        if s.parked {
            s.unpark_to(self.model.device)?;
        }
        s.cache.grow(cap)?;
        Ok(())
    }

    pub fn generate_cached_streaming(
        &self,
        session: &mut Ling32Session,
        prompt_ids: &[u32],
        cfg: &GenerationConfig,
        sink: &mut dyn StreamSink,
    ) -> Result<(Vec<u32>, GenerationStats, usize), PipelineError> {
        if session.parked {
            session.unpark_to(self.model.device)?;
        }
        if let Some(g) = self.model.host_mirror() {
            em::host_mirror_top_up(g, "ling32");
        }
        let need = prompt_ids.len() + cfg.max_new_tokens + 1;
        if need > session.cache.max_seq {
            self.grow_session(session, need)?;
        }
        let reuse = session.reusable(prompt_ids);
        if reuse == 0 {
            session.cache.reset()?;
            session.snap = None;
        } else if reuse < session.cache.seq_len() {
            if let Some(cp) = session.snap.as_ref() {
                session.cache.restore_kda_snapshot(cp)?;
            } else {
                session.cache.reset()?;
            }
        }
        // Точка сохранения снимка KDA: граница `resume_at` от движка (до `<role>ASSISTANT</role><think>`)
        // либо с запасом 16 токенов до конца промпта, чтобы переформатирование хвоста чата не ломало кэш.
        let snap_at = session
            .resume_at
            .filter(|&a| a > 0 && a <= prompt_ids.len())
            .unwrap_or_else(|| prompt_ids.len().saturating_sub(16));

        let t_start = Instant::now();
        let mut last_logits = None;
        let mut off = reuse;
        while off < prompt_ids.len() {
            if sink.interrupted() {
                return Err(PipelineError::Model(ModelError::Forward(INTERRUPTED.into())));
            }
            let mut end = (off + PREFILL_CHUNK).min(prompt_ids.len());
            if snap_at > off && end > snap_at {
                end = snap_at;
            }
            let lg = no_grad(|| self.model.forward(&prompt_ids[off..end], &mut session.cache))?;
            last_logits = Some(lg);
            off = end;
            if off == snap_at && snap_at > 0 {
                session.snap = Some(session.cache.save_kda_snapshot()?);
            }
        }
        let t_prefill = t_start.elapsed();

        let Some(mut logits) = last_logits else {
            return Ok((
                Vec::new(),
                GenerationStats {
                    prompt_tokens: prompt_ids.len(),
                    new_tokens: 0,
                    prefill_ms: t_prefill.as_millis(),
                    decode_ms: 0,
                },
                reuse,
            ));
        };

        let mut eos = eos_set(cfg);
        for &id in &self.model.config.eos_ids {
            eos.insert(id);
        }
        let mut sampler = TokenSampler::new(cfg, prompt_ids);
        let mut generated = Vec::new();
        let v = self.model.config.text.vocab_size;
        let t_dec = Instant::now();

        for step in 0..cfg.max_new_tokens {
            if sink.interrupted() {
                break;
            }
            let l1d = logits.reshape(vec![v]).map_err(|e| ModelError::Forward(e.to_string()))?;
            let tok = sampler.sample(&l1d)?;
            generated.push(tok);
            if !sink.on_token(tok) {
                break;
            }
            if eos.contains(&tok) {
                break;
            }
            if step + 1 < cfg.max_new_tokens && session.cache.seq_len() < session.cache.max_seq {
                logits = no_grad(|| self.model.forward(&[tok], &mut session.cache))?;
            }
        }
        let t_decode = t_dec.elapsed();
        Ok((
            generated.clone(),
            GenerationStats {
                prompt_tokens: prompt_ids.len(),
                new_tokens: generated.len(),
                prefill_ms: t_prefill.as_millis(),
                decode_ms: t_decode.as_millis(),
            },
            reuse,
        ))
    }

    pub fn generate_streaming(
        &self,
        prompt_ids: &[u32],
        cfg: &GenerationConfig,
        sink: &mut dyn StreamSink,
    ) -> Result<(Vec<u32>, GenerationStats), PipelineError> {
        let need = (prompt_ids.len() + cfg.max_new_tokens + 1).min(self.max_seq);
        let mut session = self.new_session(need)?;
        let (toks, stats, _) = self.generate_cached_streaming(&mut session, prompt_ids, cfg, sink)?;
        Ok((toks, stats))
    }

    /// Мультимодальная генерация с префикс-кэшем сессии (картинки и/или видео).
    /// Префилл идёт с 3D M-RoPE (`get_rope_index`) и вставкой визуальных эмбеддингов,
    /// декод — тем же быстрым графовым путём со сдвигом `mrope_delta`.
    pub fn generate_cached_media_streaming(
        &self,
        session: &mut Ling32Session,
        prompt_ids: &[u32],
        media: &[Ling32MediaInput],
        cfg: &GenerationConfig,
        sink: &mut dyn StreamSink,
    ) -> Result<(Vec<u32>, GenerationStats, usize), PipelineError> {
        if media.is_empty() {
            return self.generate_cached_streaming(session, prompt_ids, cfg, sink);
        }
        if session.parked {
            session.unpark_to(self.model.device)?;
        }
        if let Some(g) = self.model.host_mirror() {
            em::host_mirror_top_up(g, "ling32");
        }
        let need = prompt_ids.len() + cfg.max_new_tokens + 1;
        if need > session.cache.max_seq {
            self.grow_session(session, need)?;
        }
        // На мультимодальном ходе начинаем с чистого состояния кэша, чтобы
        // гарантировать точное совпадение 3D M-RoPE и визуальных вставок.
        session.cache.reset()?;
        session.snap = None;

        let (pos3_full, mrope_delta) =
            compute_mrope_positions(prompt_ids, media, &self.model.config)?;
        session.cache.mrope_delta = mrope_delta;

        let snap_at = session
            .resume_at
            .filter(|&a| a > 0 && a <= prompt_ids.len())
            .unwrap_or_else(|| prompt_ids.len().saturating_sub(16));

        let t_start = Instant::now();
        let mut last_logits = None;
        let mut cursors = vec![0usize; media.len()];
        let mut off = 0usize;
        while off < prompt_ids.len() {
            if sink.interrupted() {
                return Err(PipelineError::Model(ModelError::Forward(INTERRUPTED.into())));
            }
            let mut end = (off + PREFILL_CHUNK).min(prompt_ids.len());
            if snap_at > off && end > snap_at {
                end = snap_at;
            }
            let chunk_ids = &prompt_ids[off..end];
            let chunk_pos3 = slice_pos3(&pos3_full, prompt_ids.len(), off, end);
            let splice = collect_chunk_splice(chunk_ids, media, &mut cursors, self.model.device)?;
            let splice_ref = splice.as_ref().map(|(v, i)| (v, i));
            let lg = no_grad(|| {
                self.model
                    .forward_media(chunk_ids, &chunk_pos3, splice_ref, &mut session.cache)
            })?;
            last_logits = Some(lg);
            off = end;
            if off == snap_at && snap_at > 0 {
                session.snap = Some(session.cache.save_kda_snapshot()?);
            }
        }
        let t_prefill = t_start.elapsed();

        let Some(mut logits) = last_logits else {
            return Ok((
                Vec::new(),
                GenerationStats {
                    prompt_tokens: prompt_ids.len(),
                    new_tokens: 0,
                    prefill_ms: t_prefill.as_millis(),
                    decode_ms: 0,
                },
                0,
            ));
        };

        let mut eos = eos_set(cfg);
        for &id in &self.model.config.eos_ids {
            eos.insert(id);
        }
        let mut sampler = TokenSampler::new(cfg, prompt_ids);
        let mut generated = Vec::new();
        let v = self.model.config.text.vocab_size;
        let t_dec = Instant::now();

        for step in 0..cfg.max_new_tokens {
            if sink.interrupted() {
                break;
            }
            let l1d = logits.reshape(vec![v]).map_err(|e| ModelError::Forward(e.to_string()))?;
            let tok = sampler.sample(&l1d)?;
            generated.push(tok);
            if !sink.on_token(tok) {
                break;
            }
            if eos.contains(&tok) {
                break;
            }
            if step + 1 < cfg.max_new_tokens && session.cache.seq_len() < session.cache.max_seq {
                logits = no_grad(|| self.model.forward(&[tok], &mut session.cache))?;
            }
        }
        let t_decode = t_dec.elapsed();
        Ok((
            generated.clone(),
            GenerationStats {
                prompt_tokens: prompt_ids.len(),
                new_tokens: generated.len(),
                prefill_ms: t_prefill.as_millis(),
                decode_ms: t_decode.as_millis(),
            },
            0,
        ))
    }

    pub fn generate_media_streaming(
        &self,
        prompt_ids: &[u32],
        media: &[Ling32MediaInput],
        cfg: &GenerationConfig,
        sink: &mut dyn StreamSink,
    ) -> Result<(Vec<u32>, GenerationStats), PipelineError> {
        let need = (prompt_ids.len() + cfg.max_new_tokens + 1).min(self.max_seq);
        let mut session = self.new_session(need)?;
        let (toks, stats, _) =
            self.generate_cached_media_streaming(&mut session, prompt_ids, media, cfg, sink)?;
        Ok((toks, stats))
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>, PipelineError> {
        self.tokenizer
            .encode(text, false)
            .map(|e| e.ids)
            .map_err(|e| PipelineError::Tokenize(e.to_string()))
    }

    pub fn decode(&self, ids: &[u32]) -> Result<String, PipelineError> {
        self.tokenizer
            .decode(ids, false)
            .map_err(|e| PipelineError::Tokenize(e.to_string()))
    }

    /// Форматирование простого диалога в формате Bailing V3 (`<role>SYSTEM</role>...`).
    pub fn format_prompt(&self, system: Option<&str>, user: &str, enable_thinking: bool) -> String {
        let mut s = String::new();
        s.push_str("<role>SYSTEM</role>");
        if let Some(sys) = system {
            s.push_str(sys);
            if !sys.ends_with('\n') {
                s.push('\n');
            }
        }
        s.push_str(if enable_thinking { "detailed thinking on" } else { "detailed thinking off" });
        s.push_str("<|role_end|><role>HUMAN</role>");
        s.push_str(user);
        s.push_str("<|role_end|><role>ASSISTANT</role>\n<think>");
        if !enable_thinking {
            s.push_str("</think>");
        }
        s
    }

    pub fn prefill(&self, ids: &[u32], cache: &mut ModelCache) -> Result<synaptix_core::tensor::Tensor, PipelineError> {
        let mut last = None;
        for chunk in ids.chunks(PREFILL_CHUNK) {
            last = Some(self.model.forward(chunk, cache)?);
        }
        last.ok_or_else(|| PipelineError::Model(ModelError::Forward("пустой промпт".into())))
    }

    pub fn step(&self, tok: u32, cache: &mut ModelCache) -> Result<synaptix_core::tensor::Tensor, PipelineError> {
        Ok(self.model.forward(&[tok], cache)?)
    }

    pub fn generate(
        &self,
        ids: &[u32],
        cache: &mut ModelCache,
        cfg: &GenerationConfig,
        mut on_token: impl FnMut(u32, &str),
    ) -> Result<Vec<u32>, PipelineError> {
        let mut sampler = TokenSampler::new(cfg, ids);
        let mut logits = self.prefill(ids, cache)?;
        let mut generated = Vec::new();
        let eos = &self.model.config.eos_ids;
        let v = self.model.config.text.vocab_size;

        for _ in 0..cfg.max_new_tokens {
            let l1d = logits.reshape(vec![v]).map_err(|e| PipelineError::Model(ModelError::Forward(e.to_string())))?;
            let next = sampler.sample(&l1d)?;
            generated.push(next);
            let piece = self.tokenizer.decode(&[next], false).unwrap_or_default();
            on_token(next, &piece);
            if eos.contains(&next) {
                break;
            }
            if cache.seq_len() >= cache.max_seq {
                break;
            }
            logits = self.step(next, cache)?;
        }
        Ok(generated)
    }
}

impl KvHeadPipeline for Ling32Pipeline {
    type Session = Ling32Session;

    fn import_kv_head(&self, head: &KvHeadBundle, max_seq: usize) -> Result<Option<Self::Session>, ModelError> {
        if head.arch != "ling32" {
            return Ok(None);
        }
        let cap = max_seq.max(head.ids.len() + 2).min(self.max_seq).max(16);
        let mut cache = ModelCache::new(&self.model.config, cap, self.model.device)?;
        let snap = cache.import_kv_head(head)?;
        Ok(Some(Ling32Session {
            cache,
            snap: Some(snap),
            resume_at: None,
            parked: false,
            device: self.model.device,
        }))
    }
}
