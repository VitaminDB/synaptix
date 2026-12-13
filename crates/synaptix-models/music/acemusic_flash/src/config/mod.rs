use serde::Deserialize;

use crate::{FlashError, R};

pub const FRAME_RATE: usize = 25;
pub const SAMPLE_RATE: u32 = 48_000;
pub const SAMPLES_PER_FRAME: usize = 1920;
pub const LATENT_CHANNELS: usize = 128;
pub const CONTEXT_FRAMES: usize = 256;
pub const HOP_FRAMES: usize = 512;
pub const WINDOW_FRAMES: usize = CONTEXT_FRAMES + HOP_FRAMES;
pub const MUSIC_TOKEN_VOCAB: usize = 32_768;
pub const MAX_DURATION_SECONDS: f64 = 600.0;
pub const MIN_AUTO_DURATION_SECONDS: f64 = 30.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FlowSampler {
    Ab3,
    Euler,
}

#[derive(Debug, Clone, Copy)]
pub struct SamplingStage {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub penalty: f32,
    pub window: usize,
}

#[derive(Debug, Clone)]
pub struct StageSampling {
    pub plan: SamplingStage,
    pub abc: SamplingStage,
    pub music: SamplingStage,
}

impl Default for StageSampling {
    fn default() -> Self {
        Self {
            plan: SamplingStage {
                temperature: 1.0,
                top_k: 30,
                top_p: 0.9,
                penalty: 1.0,
                window: 0,
            },
            abc: SamplingStage {
                temperature: 0.7,
                top_k: 30,
                top_p: 0.9,
                penalty: 1.005,
                window: 100,
            },
            music: SamplingStage {
                temperature: 1.0,
                top_k: 100,
                top_p: 0.95,
                penalty: 1.2,
                window: 50,
            },
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct RopeParams {
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f64,
    #[serde(default = "default_partial_rotary")]
    pub partial_rotary_factor: f64,
}

fn default_rope_theta() -> f64 {
    10_000_000.0
}

fn default_partial_rotary() -> f64 {
    0.25
}

impl Default for RopeParams {
    fn default() -> Self {
        Self {
            rope_theta: default_rope_theta(),
            partial_rotary_factor: default_partial_rotary(),
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct Qwen35TowerConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    #[serde(default = "default_lin_heads")]
    pub linear_num_key_heads: usize,
    #[serde(default = "default_lin_heads")]
    pub linear_num_value_heads: usize,
    #[serde(default = "default_lin_dim")]
    pub linear_key_head_dim: usize,
    #[serde(default = "default_lin_dim")]
    pub linear_value_head_dim: usize,
    #[serde(default = "default_conv_k")]
    pub linear_conv_kernel_dim: usize,
    #[serde(default = "default_eps")]
    pub rms_norm_eps: f32,
    #[serde(default)]
    pub layer_types: Vec<String>,
    #[serde(default = "default_full_interval")]
    pub full_attention_interval: usize,
    #[serde(default)]
    pub rope_parameters: RopeParams,
    #[serde(default)]
    pub vocab_size: usize,
    #[serde(default)]
    pub eos_token_id: Option<u32>,
}

fn default_lin_heads() -> usize {
    16
}

fn default_lin_dim() -> usize {
    128
}

fn default_conv_k() -> usize {
    4
}

fn default_eps() -> f32 {
    1e-6
}

fn default_full_interval() -> usize {
    4
}

impl Qwen35TowerConfig {
    pub fn is_full_attention(&self, layer_idx: usize) -> bool {
        if let Some(t) = self.layer_types.get(layer_idx) {
            t == "full_attention"
        } else {
            let interval = self.full_attention_interval.max(1);
            (layer_idx + 1) % interval == 0
        }
    }

    pub fn rotary_dim(&self) -> usize {
        ((self.head_dim as f64) * self.rope_parameters.partial_rotary_factor).round() as usize
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct LoopConfig {
    #[serde(default = "default_layout")]
    pub layout: [usize; 3],
    #[serde(default = "default_depth")]
    pub depth: usize,
    #[serde(default)]
    pub injection: String,
    #[serde(default)]
    pub ortho_eps: Option<f32>,
}

fn default_layout() -> [usize; 3] {
    [8, 8, 8]
}

fn default_depth() -> usize {
    2
}

impl LoopConfig {
    pub fn ortho_epsilon(&self) -> Option<f32> {
        if self.injection == "orthoinj" {
            self.ortho_eps.filter(|&e| e.is_finite() && e > 0.0)
        } else {
            None
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct DitSamplerConfig {
    #[serde(default = "default_shift")]
    pub shift: f32,
}

fn default_shift() -> f32 {
    1.0
}

impl Default for DitSamplerConfig {
    fn default() -> Self {
        Self { shift: 1.0 }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct DitConfig {
    #[serde(default = "default_patch")]
    pub patch_size: usize,
    pub tower: Qwen35TowerConfig,
    pub text_tower: Qwen35TowerConfig,
    #[serde(default)]
    pub sampler: DitSamplerConfig,
}

fn default_patch() -> usize {
    1
}

#[derive(Debug, Clone, Deserialize)]
pub struct DecoderConfig {
    #[serde(default = "default_width")]
    pub width: usize,
    #[serde(default = "default_latent_ch")]
    pub latent_channels: usize,
    #[serde(default = "default_fft")]
    pub fft_size: usize,
    #[serde(default = "default_hop")]
    pub hop_size: usize,
    #[serde(default = "default_spl")]
    pub samples_per_latent: usize,
    #[serde(default = "default_chunk_frames")]
    pub chunk_frames: usize,
    #[serde(default = "default_chunk_overlap")]
    pub chunk_overlap: usize,
}

fn default_width() -> usize {
    128
}

fn default_latent_ch() -> usize {
    128
}

fn default_fft() -> usize {
    4096
}

fn default_hop() -> usize {
    480
}

fn default_spl() -> usize {
    1920
}

fn default_chunk_frames() -> usize {
    128
}

fn default_chunk_overlap() -> usize {
    32
}

#[derive(Debug, Clone, Deserialize)]
pub struct DrafterConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    #[serde(default = "default_eps")]
    pub rms_norm_eps: f32,
    #[serde(default = "default_block_size")]
    pub block_size: usize,
    #[serde(default = "default_mask_token")]
    pub mask_token_id: u32,
    #[serde(default)]
    pub rope_parameters: RopeParams,
    #[serde(default)]
    pub target_layer_ids: Vec<usize>,
    #[serde(default)]
    pub target_layer_ids_by_depth: std::collections::HashMap<String, Vec<usize>>,
}

fn default_block_size() -> usize {
    8
}

fn default_mask_token() -> u32 {
    248077
}

impl DrafterConfig {
    pub fn taps_for_depth(&self, depth: usize) -> Vec<usize> {
        if let Some(t) = self.target_layer_ids_by_depth.get(&depth.to_string()) {
            if !t.is_empty() {
                return t.clone();
            }
        }
        if !self.target_layer_ids.is_empty() {
            return self.target_layer_ids.clone();
        }
        match depth {
            1 => vec![1, 6, 15, 18, 21],
            3 => vec![1, 6, 31, 34, 37],
            _ => vec![1, 6, 23, 26, 29],
        }
    }
}

#[derive(Debug, Clone)]
pub struct FlashConfig {
    pub lm: Qwen35TowerConfig,
    pub loop_cfg: LoopConfig,
    pub drafter: Option<DrafterConfig>,
    pub dit: DitConfig,
    pub decoder: DecoderConfig,
}

impl FlashConfig {
    pub fn parse(
        lm_json: &[u8],
        loop_json: &[u8],
        drafter_json: Option<&[u8]>,
        dit_json: &[u8],
        dec_json: &[u8],
    ) -> R<Self> {
        let lm_root: serde_json::Value =
            serde_json::from_slice(lm_json).map_err(|e| FlashError::Load(format!("lm config: {e}")))?;
        let lm_text = lm_root.get("text_config").unwrap_or(&lm_root);
        let lm: Qwen35TowerConfig =
            serde_json::from_value(lm_text.clone()).map_err(|e| FlashError::Load(format!("lm text_config: {e}")))?;
        let loop_cfg: LoopConfig =
            serde_json::from_slice(loop_json).map_err(|e| FlashError::Load(format!("loop config: {e}")))?;
        let drafter = match drafter_json {
            Some(bytes) => Some(
                serde_json::from_slice(bytes)
                    .map_err(|e| FlashError::Load(format!("drafter config: {e}")))?,
            ),
            None => None,
        };
        let dit: DitConfig =
            serde_json::from_slice(dit_json).map_err(|e| FlashError::Load(format!("dit config: {e}")))?;
        let decoder: DecoderConfig =
            serde_json::from_slice(dec_json).map_err(|e| FlashError::Load(format!("decoder config: {e}")))?;
        Ok(Self { lm, loop_cfg, drafter, dit, decoder })
    }
}
