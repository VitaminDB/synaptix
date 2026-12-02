//! `config.json` Unlimited-SVG (`deepseek_vl_v2` / DeepSeek-OCR): языковая
//! часть — DeepSeek-V2 без MLA (обычное MHA с RoPE), MoE со вторым слоя.
//! Геометрия DeepEncoder в конфиге описана неполно и в коде эталона зашита
//! константами — здесь так же.

use serde::Deserialize;
use synaptix_llm_common::config::{
    Activation, DecoderConfig, DecoderExt, LayerKind, MoeFfnSpec, NormGain, RopeSpec,
};

#[derive(Debug, Clone, Deserialize)]
pub struct LanguageConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub moe_intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    #[serde(default)]
    pub n_routed_experts: Option<usize>,
    #[serde(default)]
    pub n_shared_experts: Option<usize>,
    pub num_experts_per_tok: usize,
    #[serde(default)]
    pub first_k_dense_replace: usize,
    #[serde(default = "one")]
    pub moe_layer_freq: usize,
    #[serde(default)]
    pub norm_topk_prob: bool,
    #[serde(default = "one_f")]
    pub routed_scaling_factor: f32,
    #[serde(default = "softmax")]
    pub scoring_func: String,
    #[serde(default = "greedy")]
    pub topk_method: String,
    #[serde(default)]
    pub use_mla: bool,
    #[serde(default = "theta")]
    pub rope_theta: f32,
    #[serde(default = "eps")]
    pub rms_norm_eps: f32,
    #[serde(default = "max_pos")]
    pub max_position_embeddings: usize,
    #[serde(default)]
    pub bos_token_id: Option<u32>,
    #[serde(default)]
    pub eos_token_id: Option<u32>,
    #[serde(default)]
    pub tie_word_embeddings: bool,
}

fn one() -> usize {
    1
}
fn one_f() -> f32 {
    1.0
}
fn softmax() -> String {
    "softmax".into()
}
fn greedy() -> String {
    "greedy".into()
}
fn theta() -> f32 {
    10000.0
}
fn eps() -> f32 {
    1e-6
}
fn max_pos() -> usize {
    32768
}

#[derive(Debug, Clone, Deserialize)]
struct RawConfig {
    language_config: LanguageConfig,
}

#[derive(Debug, Clone)]
pub struct UsvgConfig {
    pub language: LanguageConfig,
}

/// Константы DeepEncoder (как в `deepencoder.py`).
pub mod enc {
    /// Сторона входа: модель обучена на глобальном виде 2048×2048 без нарезки.
    pub const IMAGE_SIZE: usize = 2048;
    pub const SAM_PATCH: usize = 16;
    pub const SAM_DIM: usize = 768;
    pub const SAM_HEADS: usize = 12;
    pub const SAM_LAYERS: usize = 12;
    pub const SAM_WINDOW: usize = 14;
    pub const SAM_GLOBAL: [usize; 4] = [2, 5, 8, 11];
    pub const SAM_NECK: usize = 256;
    pub const SAM_EPS: f32 = 1e-6;
    pub const CLIP_DIM: usize = 1024;
    pub const CLIP_HEADS: usize = 16;
    pub const CLIP_LAYERS: usize = 24;
    pub const CLIP_EPS: f32 = 1e-5;
    /// Токенов картинки на строку сетки (после двух свёрток stride 2): 2048/16/4.
    pub const GRID: usize = 32;
    pub const IMAGE_TOKEN_ID: u32 = 128815;
    pub const BOS_ID: u32 = 0;
    pub const EOS_ID: u32 = 1;
    /// Цвет полей при вписывании в квадрат: `int(0.5·255)`.
    pub const PAD_GRAY: u8 = 127;
}

impl UsvgConfig {
    pub fn from_json(bytes: &[u8]) -> Result<Self, String> {
        let raw: RawConfig = serde_json::from_slice(bytes).map_err(|e| format!("config.json: {e}"))?;
        let l = &raw.language_config;
        if l.use_mla {
            return Err("config.json: MLA-вариант DeepSeek-V2 не поддержан".into());
        }
        if l.scoring_func != "softmax" || l.topk_method != "greedy" {
            return Err(format!("config.json: роутер {}/{} не поддержан", l.scoring_func, l.topk_method));
        }
        if (l.routed_scaling_factor - 1.0).abs() > f32::EPSILON && l.norm_topk_prob {
            return Err("config.json: routed_scaling_factor с norm_topk_prob не поддержан".into());
        }
        if (l.routed_scaling_factor - 1.0).abs() > f32::EPSILON {
            return Err("config.json: routed_scaling_factor ≠ 1 не поддержан".into());
        }
        Ok(Self { language: raw.language_config })
    }

    pub fn head_dim(&self) -> usize {
        self.language.hidden_size / self.language.num_attention_heads
    }

    /// Описание декодера для общего движка LLM.
    pub fn decoder_config(&self) -> DecoderConfig {
        let l = &self.language;
        let hd = self.head_dim();
        let experts = l.n_routed_experts.unwrap_or(0);
        let moe = (experts > 0).then(|| MoeFfnSpec {
            num_experts: experts,
            num_experts_per_tok: l.num_experts_per_tok,
            moe_intermediate_size: l.moe_intermediate_size,
            shared_expert_intermediate_size: l.moe_intermediate_size * l.n_shared_experts.unwrap_or(0),
            norm_topk_prob: l.norm_topk_prob,
            // Плотный MLP — на первых `first_k_dense_replace` слоях и там,
            // где `idx % moe_layer_freq != 0`.
            mlp_only_layers: (0..l.num_hidden_layers)
                .filter(|&i| i < l.first_k_dense_replace || i % l.moe_layer_freq.max(1) != 0)
                .collect(),
            decoder_sparse_step: 1,
            shared_ungated: true,
        });
        DecoderConfig {
            vocab_size: l.vocab_size,
            hidden_size: l.hidden_size,
            intermediate_size: l.intermediate_size,
            num_hidden_layers: l.num_hidden_layers,
            num_attention_heads: l.num_attention_heads,
            num_key_value_heads: l.num_key_value_heads,
            head_dim: hd,
            max_position_embeddings: l.max_position_embeddings,
            rms_norm_eps: l.rms_norm_eps,
            norm_gain: NormGain::Plain,
            activation: Activation::Silu,
            sandwich_norms: false,
            post_norm_eps: None,
            qk_norm: false,
            attn_output_gate: false,
            attn_scale: 1.0 / (hd as f32).sqrt(),
            embed_scale: None,
            embed_rms_norm: false,
            logit_scale: None,
            logit_softcap: None,
            rope_global: RopeSpec { theta: l.rope_theta, rotary_dim: hd, scaled_freqs: None, mscale: 1.0 },
            rope_local: None,
            sliding_window: None,
            sliding_window_pattern: 0,
            layer_kinds: vec![LayerKind::Full; l.num_hidden_layers],
            linear: None,
            tie_word_embeddings: l.tie_word_embeddings,
            bos_token_id: Some(l.bos_token_id.unwrap_or(enc::BOS_ID)),
            eos_token_ids: vec![l.eos_token_id.unwrap_or(enc::EOS_ID)],
            ext: moe.map(|m| DecoderExt { moe_ffn: Some(m), ..Default::default() }),
        }
    }
}
