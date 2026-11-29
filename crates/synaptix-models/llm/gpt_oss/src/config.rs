use serde::Deserialize;
use synaptix_llm_common::rope_scaling::RopeScaling;

#[derive(Debug, Clone, Deserialize)]
pub struct GptOssConfig {
    #[serde(default)]
    pub model_type: String,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    #[serde(default = "d64")]
    pub head_dim: usize,
    #[serde(default = "d131072")]
    pub max_position_embeddings: usize,
    #[serde(default = "d_eps")]
    pub rms_norm_eps: f32,
    #[serde(default = "d_theta")]
    pub rope_theta: f64,
    #[serde(default)]
    pub rope_scaling: Option<RopeScaling>,
    #[serde(default = "d_true")]
    pub attention_bias: bool,
    #[serde(default = "d128")]
    pub sliding_window: usize,
    #[serde(default)]
    pub layer_types: Vec<String>,
    #[serde(default = "d128")]
    pub num_local_experts: usize,
    #[serde(default = "d4")]
    pub num_experts_per_tok: usize,
    #[serde(default = "d_limit")]
    pub swiglu_limit: f32,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    #[serde(default)]
    pub eos_token_id: Option<serde_json::Value>,
    #[serde(default)]
    pub pad_token_id: Option<u32>,
}

fn d64() -> usize { 64 }
fn d128() -> usize { 128 }
fn d4() -> usize { 4 }
fn d131072() -> usize { 131072 }
fn d_eps() -> f32 { 1e-5 }
fn d_theta() -> f64 { 150000.0 }
fn d_limit() -> f32 { 7.0 }
fn d_true() -> bool { true }

impl GptOssConfig {
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        let cfg: Self = serde_json::from_slice(bytes).map_err(|e| format!("gpt_oss config.json: {e}"))?;
        if cfg.head_dim != 64 {
            return Err(format!("gpt_oss: ожидался head_dim=64, получено {}", cfg.head_dim));
        }
        if cfg.num_attention_heads == 0 || cfg.num_key_value_heads == 0 || cfg.num_attention_heads % cfg.num_key_value_heads != 0 {
            return Err(format!("gpt_oss: неверные головы Q={} KV={}", cfg.num_attention_heads, cfg.num_key_value_heads));
        }
        Ok(cfg)
    }

    /// Является ли слой `layer` sliding-attention (иначе full-attention).
    pub fn is_sliding(&self, layer: usize) -> bool {
        if let Some(ty) = self.layer_types.get(layer) {
            ty == "sliding_attention"
        } else {
            layer % 2 == 0
        }
    }

    pub fn window_for(&self, layer: usize) -> usize {
        if self.is_sliding(layer) { self.sliding_window } else { 0 }
    }

    pub fn eos_ids(&self) -> Vec<u32> {
        let mut out = Vec::new();
        match &self.eos_token_id {
            Some(serde_json::Value::Number(n)) => {
                if let Some(u) = n.as_u64() { out.push(u as u32); }
            }
            Some(serde_json::Value::Array(a)) => {
                for v in a {
                    if let Some(u) = v.as_u64() { out.push(u as u32); }
                }
            }
            _ => {}
        }
        // Harmony stop tokens: <|return|> (200002), <|call|> (200012), <|endoftext|> (199999)
        for id in [200002u32, 200012u32, 199999u32] {
            if !out.contains(&id) {
                out.push(id);
            }
        }
        out
    }
}
