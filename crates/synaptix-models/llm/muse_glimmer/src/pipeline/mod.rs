mod dflash;
mod lookup;
mod media;

use std::path::Path;

use synaptix_core::device::Device;
use synaptix_core::dtype::DType;
use synaptix_core::precision::PrecisionConfig;
use synaptix_llm_common::model::DecoderModel;
use synaptix_llm_common::ModelError;
use synaptix_tokenizer::hf::HfTokenizer;
use synaptix_tokenizer::Tokenizer;

use crate::config::MuseConfig;
use crate::dflash::{self as dflash_mod, DFlashConfig, DFlashModule};
use crate::loader::MuseWeights;
use crate::vision::VisionTower;

pub use synaptix_llm_common::generate::{GenerationConfig, GenerationStats, StreamSink};

pub fn set_offload_mode_for_tests() {
    synaptix_llm_common::model::set_offload_mode(synaptix_llm_common::model::OffloadMode::Offload);
}

pub struct MusePipeline {
    pub model: DecoderModel,
    pub vision: Option<VisionTower>,
    pub dflash: Option<DFlashModule>,
    pub tokenizer: HfTokenizer,
    pub config: MuseConfig,
    pub add_bos: bool,
}

pub struct VideoPromptInfo {
    pub groups: usize,
    pub tokens_per_group: usize,
    pub timestamps: Vec<f32>,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct LookupStats {
    pub steps: usize,
    pub drafted: usize,
    pub accepted: usize,
}

impl LookupStats {
    pub fn acceptance(&self) -> f32 {
        if self.drafted == 0 {
            0.0
        } else {
            self.accepted as f32 / self.drafted as f32
        }
    }
}

impl VideoPromptInfo {
    pub fn prompt_block(&self) -> String {
        let mut s = String::from("<|vid_start|>");
        for g in 0..self.groups {
            let ts = self.timestamps.get(g).copied().unwrap_or(0.0);
            s.push_str(&format!("Time: {ts:.1}s"));
            s.push_str(&"<|video|>".repeat(self.tokens_per_group));
            if g + 1 < self.groups {
                s.push_str("<|vid_frame_separator|>");
            } else {
                s.push_str("<|vid_end|>");
            }
        }
        s
    }
}

impl MusePipeline {
    pub fn load(path: impl AsRef<Path>, device: Device, dtype: DType) -> Result<Self, PipelineError> {
        let _weights = synaptix_core::device::cuda::WeightsAllocGuard::for_device(device);
        Self::load_with_precision(path, device, PrecisionConfig::dense(dtype), None)
    }

    pub fn load_with_precision(
        path: impl AsRef<Path>,
        device: Device,
        precision: PrecisionConfig,
        max_seq: Option<usize>,
    ) -> Result<Self, PipelineError> {
        let _weights = synaptix_core::device::cuda::WeightsAllocGuard::for_device(device);
        let weights = MuseWeights::load(path, device, precision.compute)
            .map_err(|e| PipelineError::Load(e.to_string()))?;
        let config = weights.config.clone();
        let tokenizer = HfTokenizer::from_bytes(&weights.tokenizer_json)
            .map_err(|e| PipelineError::Load(format!("tokenizer: {e}")))?;
        let cap = max_seq.unwrap_or(config.max_position_embeddings);
        let dcfg = config.to_decoder_config();
        let model = DecoderModel::build_auto(
            &dcfg,
            &weights,
            device,
            precision.compute,
            precision.attn_w,
            precision.mlp_w,
            precision.lm_head,
            precision.embed,
            cap,
        )
        .map_err(|e| PipelineError::Model(e.to_string()))?
        .with_kv_cache_dtype(precision.kv);
        Ok(Self { model, vision: None, dflash: None, tokenizer, config, add_bos: false })
    }

    pub fn load_dflash(
        &mut self,
        path: impl AsRef<Path>,
        precision: PrecisionConfig,
    ) -> Result<bool, PipelineError> {
        let path = path.as_ref();
        let weights = dflash_mod::BundleDFlashWeights::open(path, self.model.device)
            .map_err(|e| PipelineError::Load(e.to_string()))?;
        if !dflash_mod::present(&weights) {
            return Ok(false);
        }
        let cfg_bytes = synaptix_bundle::Bundle::open(path)
            .and_then(|b| b.read_file("dflash_config.json").map(|c| c.into_owned()))
            .map_err(|e| PipelineError::Load(format!("dflash_config.json: {e}")))?;
        let dcfg = DFlashConfig::from_hf_bytes(&cfg_bytes)
            .map_err(|e| PipelineError::Load(e.to_string()))?;
        if dcfg.hidden_size != self.config.hidden_size {
            return Err(PipelineError::Load(format!(
                "dflash hidden {} != target hidden {}",
                dcfg.hidden_size, self.config.hidden_size
            )));
        }
        if let Some(&max_tap) = dcfg.target_layer_ids.iter().max() {
            if max_tap >= self.config.num_hidden_layers {
                return Err(PipelineError::Load(format!(
                    "dflash target_layer_ids содержит слой {max_tap} ≥ {} слоёв target'а",
                    self.config.num_hidden_layers
                )));
            }
        }
        let dw = if precision.attn_w.is_quantized() {
            DType::MXFP8
        } else {
            precision.attn_w
        };
        let module = DFlashModule::build_with_rope(
            dcfg,
            &weights,
            self.model.device,
            precision.compute,
            dw,
            dw,
            self.model.rope_local().cloned(),
        )
        .map_err(|e| PipelineError::Load(format!("dflash: {e}")))?;
        self.dflash = Some(module);
        Ok(true)
    }

    pub fn encode(&self, prompt: &str) -> Result<Vec<u32>, PipelineError> {
        let enc = self
            .tokenizer
            .encode(prompt, false)
            .map_err(|e| PipelineError::Tokenize(e.to_string()))?;
        Ok(enc.ids.clone())
    }

    pub fn decode(&self, ids: &[u32]) -> Result<String, PipelineError> {
        self.tokenizer
            .decode(ids, true)
            .map_err(|e| PipelineError::Tokenize(e.to_string()))
    }

    pub fn maybe_prepend_bos(&self, prompt_ids: &[u32]) -> Vec<u32> {
        match self.config.bos_token_id {
            Some(bos) if self.add_bos && prompt_ids.first() != Some(&bos) => {
                let mut v = Vec::with_capacity(prompt_ids.len() + 1);
                v.push(bos);
                v.extend_from_slice(prompt_ids);
                v
            }
            _ => prompt_ids.to_vec(),
        }
    }

    pub(super) fn prepare_cfg(&self, mut cfg: GenerationConfig) -> GenerationConfig {
        if cfg.eos_token_id.is_none() && cfg.eos_token_ids.is_empty() {
            cfg.eos_token_ids = self.config.eos_token_ids.clone();
        }
        let cap = synaptix_llm_common::model::RING_SLACK;
        cfg.prefill_batch = match cfg.prefill_batch {
            0 => 1024,
            n => n.min(cap),
        };
        cfg
    }

    pub fn generate(
        &self,
        prompt_ids: &[u32],
        gen_cfg: GenerationConfig,
    ) -> Result<(Vec<u32>, GenerationStats), PipelineError> {
        if prompt_ids.is_empty() {
            return Err(PipelineError::Tokenize("empty prompt".into()));
        }
        let prompt = self.maybe_prepend_bos(prompt_ids);
        let cfg = self.prepare_cfg(gen_cfg);
        synaptix_llm_common::generate::generate(&self.model, &prompt, &cfg)
            .map_err(PipelineError::from)
    }

    pub fn generate_streaming(
        &self,
        prompt_ids: &[u32],
        gen_cfg: GenerationConfig,
        sink: &mut dyn StreamSink,
    ) -> Result<(Vec<u32>, GenerationStats), PipelineError> {
        if prompt_ids.is_empty() {
            return Err(PipelineError::Tokenize("empty prompt".into()));
        }
        let prompt = self.maybe_prepend_bos(prompt_ids);
        let cfg = self.prepare_cfg(gen_cfg);
        synaptix_llm_common::generate::generate_streaming(&self.model, &prompt, &cfg, sink)
            .map_err(PipelineError::from)
    }

    pub fn generate_streaming_resume(
        &self,
        kv: &mut synaptix_llm_common::KvCache,
        prompt_ids: &[u32],
        gen_cfg: GenerationConfig,
        sink: &mut dyn StreamSink,
    ) -> Result<(Vec<u32>, GenerationStats), PipelineError> {
        if prompt_ids.is_empty() {
            return Err(PipelineError::Tokenize("empty prompt".into()));
        }
        let cfg = self.prepare_cfg(gen_cfg);
        synaptix_llm_common::generate::generate_streaming_resume(
            &self.model,
            kv,
            prompt_ids,
            &cfg,
            sink,
        )
        .map_err(PipelineError::from)
    }

    pub fn generate_text(
        &self,
        prompt: &str,
        gen_cfg: GenerationConfig,
    ) -> Result<(String, GenerationStats), PipelineError> {
        let ids = self.encode(prompt)?;
        let (new_ids, stats) = self.generate(&ids, gen_cfg)?;
        let text = self.decode(&new_ids)?;
        Ok((text, stats))
    }

    pub fn graph_decode_supported(&self) -> bool {
        self.model.graph_decode_supported()
    }

    pub fn generate_with_graph_streaming(
        &self,
        prompt_ids: &[u32],
        gen_cfg: GenerationConfig,
        sink: &mut dyn StreamSink,
    ) -> Result<(Vec<u32>, GenerationStats), PipelineError> {
        let prompt = self.maybe_prepend_bos(prompt_ids);
        let kv_max = gen_cfg.max_seq.unwrap_or(prompt.len() + gen_cfg.max_new_tokens);
        let mut kv = self
            .model
            .make_kv_cache(1, kv_max)
            .map_err(|e| PipelineError::Forward(e.to_string()))?;
        self.generate_with_graph_resume(&mut kv, &prompt, gen_cfg, sink)
    }

    pub fn generate_with_graph_resume(
        &self,
        kv: &mut synaptix_llm_common::KvCache,
        prompt_ids: &[u32],
        gen_cfg: GenerationConfig,
        sink: &mut dyn StreamSink,
    ) -> Result<(Vec<u32>, GenerationStats), PipelineError> {
        if prompt_ids.is_empty() {
            return Err(PipelineError::Tokenize("empty prompt".into()));
        }
        let cfg = self.prepare_cfg(gen_cfg);
        synaptix_llm_common::generate::generate_graph_streaming_resume(
            &self.model,
            kv,
            prompt_ids,
            &cfg,
            sink,
        )
        .map_err(|e| PipelineError::Forward(e.to_string()))
    }
}

#[derive(Debug, thiserror::Error)]
pub enum PipelineError {
    #[error("load: {0}")]
    Load(String),
    #[error("model: {0}")]
    Model(String),
    #[error("tokenize: {0}")]
    Tokenize(String),
    #[error("forward: {0}")]
    Forward(String),
}

impl From<ModelError> for PipelineError {
    fn from(e: ModelError) -> Self {
        Self::Model(e.to_string())
    }
}
