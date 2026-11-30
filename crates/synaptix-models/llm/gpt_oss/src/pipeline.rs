//! Пайплайн и сессия GPT-OSS: токенизатор, префиксный кэш, zero-copy MoE из
//! закреплённой RAM с автоподбором VRAM-слотов, парковка KV на хост.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use synaptix_core::device::Device;
use synaptix_core::grad::no_grad;
use synaptix_llm_common::ablit::AblitDirs;
use synaptix_llm_common::expert_mirror as em;
use synaptix_llm_common::generate::{eos_set, GenerationConfig, GenerationStats, StreamSink, TokenSampler, INTERRUPTED};
use synaptix_llm_common::kv_head::{KvHeadBundle, KvHeadPipeline, KvHeadSession};
use synaptix_llm_common::moe::ExpertSource;
use synaptix_llm_common::moe_zc::ZcPool;
use synaptix_llm_common::ModelError;
use synaptix_tokenizer::hf::HfTokenizer;

use crate::config::GptOssConfig;
use crate::loader::{GptOssWeights, LoadError};
use crate::model::{GptOssModel, ModelCache};

const PREFILL_CHUNK: usize = 8192;
const VRAM_RESERVE_BYTES: usize = 3 << 30;

#[derive(Debug, thiserror::Error)]
pub enum PipelineError {
    #[error("load: {0}")]
    Load(String),
    #[error("tokenize: {0}")]
    Tokenize(String),
    #[error("model: {0}")]
    Model(#[from] ModelError),
}

pub struct GptOssPipeline {
    /// Закреплённое зеркало экспертов в RAM (первое поле: роняется раньше модели).
    _mirror: Option<synaptix_core::device::cuda::OffloadPinCacheGuard>,
    pub model: GptOssModel,
    pub tokenizer: HfTokenizer,
    pub chat_template: Option<String>,
    pub config: GptOssConfig,
    pub path: PathBuf,
    zc_pool: Option<Arc<ZcPool>>,
    max_seq: usize,
    placement: Option<synaptix_llm_common::placement::PlacementProbe>,
}

pub struct GptOssSession {
    pub cache: ModelCache,
    resume_at: Option<usize>,
    parked: bool,
    device: Device,
}

impl GptOssSession {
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
        self.cache.truncate(0);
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
    pub fn reusable(&self, prompt_ids: &[u32]) -> usize {
        let ids = &self.cache.ids;
        let n = ids.iter().zip(prompt_ids).take_while(|(a, b)| a == b).count();
        let n = n.min(prompt_ids.len().saturating_sub(1));
        if ids.len() - n > PREFILL_CHUNK { 0 } else { n }
    }
}

impl KvHeadSession for GptOssSession {
    fn export_kv_head(&self) -> Result<Option<KvHeadBundle>, ModelError> {
        self.cache.export_kv_head(self.resume_at)
    }
}

impl KvHeadPipeline for GptOssPipeline {
    type Session = GptOssSession;

    fn import_kv_head(&self, head: &KvHeadBundle, max_seq: usize) -> Result<Option<Self::Session>, ModelError> {
        if head.arch != "gpt_oss" {
            return Ok(None);
        }
        let cap = max_seq.max(head.ids.len() + 2).min(self.max_seq).max(16);
        let mut cache = ModelCache::new(&self.config, cap, PREFILL_CHUNK, self.model.device)?;
        cache.import_kv_head(head)?;
        Ok(Some(GptOssSession {
            cache,
            resume_at: None,
            parked: false,
            device: self.model.device,
        }))
    }
}

impl GptOssPipeline {
    pub fn load(path: impl AsRef<Path>, device: Device, max_seq: Option<usize>) -> Result<Self, PipelineError> {
        let path = path.as_ref().to_path_buf();
        let w = GptOssWeights::open(&path).map_err(|e: LoadError| PipelineError::Load(e.to_string()))?;
        let tokenizer = HfTokenizer::from_bytes(&w.tokenizer_json)
            .map_err(|e| PipelineError::Tokenize(e.to_string()))?;
        let cfg = w.config.clone();
        let max_seq = max_seq.unwrap_or(32768).min(cfg.max_position_embeddings);

        let stacks = w.stacks();
        let ranges = em::mirror_ranges_natural(&stacks, device);
        let experts_bytes: u64 = ranges.iter().map(|r| r.bytes.len() as u64).sum();
        let (mirror, mirror_budget) = if matches!(device, Device::Cuda(_)) {
            match em::host_mirror(&ranges, "gpt_oss") {
                Some((g, b)) => (Some(g), Some(b as u64)),
                None => (None, None),
            }
        } else {
            (None, None)
        };
        let source: Arc<dyn ExpertSource> = Arc::new(em::BundleExperts::new(Arc::new(stacks)));

        let zc_pool = if matches!(device, Device::Cuda(_)) && mirror.is_some() {
            let p = ZcPool::new(device);
            p.set_min_slots(8);
            Some(p)
        } else {
            None
        };

        let placement = (cfg.num_hidden_layers > 0 && cfg.num_local_experts > 0).then(|| {
            synaptix_llm_common::placement::PlacementProbe::for_zc(
                cfg.num_hidden_layers,
                cfg.num_local_experts,
                experts_bytes,
                zc_pool.clone(),
                mirror_budget,
            )
        });

        let model = GptOssModel::load(&w, device, max_seq, source, zc_pool.clone())?;
        if let Some(m) = &mirror {
            m.resume();
        }
        let pipe = Self {
            _mirror: mirror,
            model,
            tokenizer,
            chat_template: w.chat_template,
            config: cfg,
            path,
            zc_pool,
            max_seq,
            placement,
        };
        pipe.fit_zc_slots();
        Ok(pipe)
    }

    pub fn placement_probe(&self) -> Option<synaptix_llm_common::placement::PlacementProbe> {
        self.placement.clone()
    }

    /// Автоподбор числа VRAM-слотов zero-copy на слой по свободной памяти GPU.
    fn fit_zc_slots(&self) {
        let (Some(pool), Device::Cuda(ord)) = (&self.zc_pool, self.model.device) else {
            return;
        };
        let Ok((free, _)) = synaptix_core::device::cuda::mem_info(ord) else {
            return;
        };
        let avail = free.saturating_sub(VRAM_RESERVE_BYTES);
        // Размер 1 эксперта в MXFP4: (2*I + H) * (H/32) * 17 байт ≈ 13.22 МБ
        let expert_bytes = (2 * self.config.intermediate_size + self.config.hidden_size)
            * (self.config.hidden_size / 32)
            * 17;
        let per_layer_budget = avail / self.config.num_hidden_layers.max(1);
        let slots = (per_layer_budget / expert_bytes.max(1)).min(self.config.num_local_experts);
        if slots >= 8 {
            pool.set_slots_per_layer(slots);
        }
    }

    pub fn set_ablit(&self, dirs: Option<Arc<AblitDirs>>) {
        self.model.set_ablit(dirs);
    }

    pub fn kv_bytes_per_token(&self) -> usize {
        // 18 full-attention слоёв × 2 (K+V) × 8 KV × 64 × 2 байта
        let full_layers = (0..self.config.num_hidden_layers)
            .filter(|&l| !self.config.is_sliding(l))
            .count();
        full_layers * 2 * self.config.num_key_value_heads * self.config.head_dim * 2
    }

    pub fn new_session(&self, max_seq: usize) -> Result<GptOssSession, PipelineError> {
        let cap = max_seq.min(self.max_seq).max(16);
        let cache = ModelCache::new(&self.config, cap, PREFILL_CHUNK, self.model.device)?;
        Ok(GptOssSession {
            cache,
            resume_at: None,
            parked: false,
            device: self.model.device,
        })
    }

    pub fn grow_session(&self, s: &mut GptOssSession, new_max: usize) -> Result<(), PipelineError> {
        let cap = new_max.min(self.max_seq).max(s.cache.max_seq);
        if cap <= s.cache.max_seq {
            return Ok(());
        }
        s.cache = ModelCache::new(&self.config, cap, PREFILL_CHUNK, self.model.device)?;
        s.parked = false;
        Ok(())
    }

    pub fn generate_cached_streaming(
        &self,
        session: &mut GptOssSession,
        prompt_ids: &[u32],
        cfg: &GenerationConfig,
        sink: &mut dyn StreamSink,
    ) -> Result<(Vec<u32>, GenerationStats, usize), PipelineError> {
        if session.parked {
            session.unpark_to(self.model.device)?;
        }
        let need = prompt_ids.len() + cfg.max_new_tokens + 1;
        if need > session.cache.max_seq {
            self.grow_session(session, need)?;
        }
        let reuse = session.reusable(prompt_ids);
        let (toks, stats) = self.generate_with_session_streaming(session, prompt_ids, cfg, sink)?;
        Ok((toks, stats, reuse))
    }

    pub fn generate_streaming(
        &self,
        prompt_ids: &[u32],
        cfg: &GenerationConfig,
        sink: &mut dyn StreamSink,
    ) -> Result<(Vec<u32>, GenerationStats), PipelineError> {
        let need = (prompt_ids.len() + cfg.max_new_tokens + 1).min(self.max_seq);
        let mut session = self.new_session(need)?;
        self.generate_with_session_streaming(&mut session, prompt_ids, cfg, sink)
    }

    pub fn generate_with_session_streaming(
        &self,
        session: &mut GptOssSession,
        prompt_ids: &[u32],
        cfg: &GenerationConfig,
        sink: &mut dyn StreamSink,
    ) -> Result<(Vec<u32>, GenerationStats), PipelineError> {
        let t_start = Instant::now();
        let reuse = session.reusable(prompt_ids);
        let mut p0 = reuse;
        let to_prefill = &prompt_ids[reuse..];

        let mut last_logits = None;
        for chunk in to_prefill.chunks(PREFILL_CHUNK) {
            if sink.interrupted() {
                return Err(PipelineError::Model(ModelError::Forward(INTERRUPTED.into())));
            }
            let logits = no_grad(|| self.model.forward(chunk, p0, &mut session.cache, false))?;
            p0 += chunk.len();
            last_logits = Some(logits);
        }
        let t_prefill = t_start.elapsed();
        self.fit_zc_slots();

        let Some(mut logits) = last_logits else {
            return Ok((Vec::new(), GenerationStats {
                prompt_tokens: prompt_ids.len(),
                new_tokens: 0,
                prefill_ms: t_prefill.as_millis(),
                decode_ms: 0,
            }));
        };

        let mut eos = eos_set(cfg);
        for id in self.config.eos_ids() {
            eos.insert(id);
        }
        let mut sampler = TokenSampler::new(cfg, prompt_ids);
        let mut generated = Vec::new();
        let t_dec = Instant::now();

        for step in 0..cfg.max_new_tokens {
            if sink.interrupted() {
                break;
            }
            let logits_1d = logits.reshape(vec![self.config.vocab_size])
                .map_err(|e| ModelError::Forward(e.to_string()))?;
            let tok = sampler.sample(&logits_1d)?;
            generated.push(tok);
            if !sink.on_token(tok) {
                break;
            }
            if eos.contains(&tok) {
                break;
            }
            if step + 1 < cfg.max_new_tokens && p0 < session.cache.max_seq {
                logits = no_grad(|| self.model.forward(&[tok], p0, &mut session.cache, false))?;
                p0 += 1;
            }
        }
        let t_decode = t_dec.elapsed();

        let new_tokens = generated.len();
        Ok((generated, GenerationStats {
            prompt_tokens: prompt_ids.len(),
            new_tokens,
            prefill_ms: t_prefill.as_millis(),
            decode_ms: t_decode.as_millis(),
        }))
    }
}
