//! Конфигурация Ling-3.2-Air (`model_type = "bailing_moe_v3_vl"`, `text_config`).

use serde::Deserialize;

#[derive(Debug, Clone, Deserialize)]
pub struct Ling32TextConfig {
    pub num_hidden_layers: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    pub num_attention_heads: usize,
    #[serde(default = "default_nkv")]
    pub num_key_value_heads: usize,
    #[serde(default = "default_hd")]
    pub head_dim: usize,
    #[serde(default = "default_eps")]
    pub rms_norm_eps: f32,

    // Гибрид KDA / MLA
    #[serde(default = "default_group_size")]
    pub layer_group_size: usize,
    #[serde(default = "default_kv_lora")]
    pub kv_lora_rank: usize,
    #[serde(default)]
    pub q_lora_rank: Option<usize>,
    #[serde(default = "default_qk_nope")]
    pub qk_nope_head_dim: usize,
    #[serde(default = "default_qk_rope")]
    pub qk_rope_head_dim: usize,
    #[serde(default = "default_v_hd")]
    pub v_head_dim: usize,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f64,
    #[serde(default = "default_true")]
    pub rope_interleave: bool,
    #[serde(default = "default_mrope_section")]
    pub mrope_section: Vec<usize>,
    #[serde(default)]
    pub gated_attention_proj_granularity_type: Option<String>,

    // KDA
    #[serde(default = "default_conv_k")]
    pub short_conv_kernel_size: usize,
    #[serde(default = "default_true")]
    pub no_kda_lora: bool,
    #[serde(default)]
    pub kda_safe_gate: bool,
    #[serde(default)]
    pub kda_lower_bound: Option<f32>,

    // MoE
    #[serde(default = "default_first_k")]
    pub first_k_dense_replace: usize,
    #[serde(default = "default_num_experts")]
    pub num_experts: usize,
    #[serde(default = "default_top_k")]
    pub num_experts_per_tok: usize,
    #[serde(default = "default_n_group")]
    pub n_group: usize,
    #[serde(default = "default_topk_group")]
    pub topk_group: usize,
    #[serde(default = "default_moe_inter")]
    pub moe_intermediate_size: usize,
    #[serde(default = "default_moe_inter")]
    pub moe_shared_expert_intermediate_size: usize,
    #[serde(default = "default_shared_n")]
    pub num_shared_experts: usize,
    #[serde(default = "default_routed_scale")]
    pub routed_scaling_factor: f32,
    #[serde(default = "default_true")]
    pub norm_topk_prob: bool,
    #[serde(default)]
    pub expert_swiglu_limit_list: Vec<f32>,
    #[serde(default)]
    pub share_expert_swiglu_limit_list: Vec<f32>,

    #[serde(default)]
    pub eos_token_id: Option<serde_json::Value>,
    #[serde(default)]
    pub pad_token_id: Option<u32>,
}

fn default_nkv() -> usize { 32 }
fn default_hd() -> usize { 128 }
fn default_eps() -> f32 { 1e-6 }
fn default_group_size() -> usize { 6 }
fn default_kv_lora() -> usize { 512 }
fn default_qk_nope() -> usize { 128 }
fn default_qk_rope() -> usize { 64 }
fn default_v_hd() -> usize { 128 }
fn default_rope_theta() -> f64 { 6_000_000.0 }
fn default_true() -> bool { true }
fn default_conv_k() -> usize { 4 }
fn default_first_k() -> usize { 2 }
fn default_num_experts() -> usize { 512 }
fn default_top_k() -> usize { 8 }
fn default_n_group() -> usize { 8 }
fn default_topk_group() -> usize { 4 }
fn default_moe_inter() -> usize { 768 }
fn default_shared_n() -> usize { 1 }
fn default_routed_scale() -> f32 { 2.5 }
fn default_mrope_section() -> Vec<usize> { vec![8, 12, 12] }

#[derive(Debug, Clone, Deserialize)]
struct RootConfig {
    text_config: Ling32TextConfig,
    #[serde(default)]
    eos_token_id: Option<serde_json::Value>,
    #[serde(default)]
    image_token_id: Option<u32>,
    #[serde(default)]
    video_token_id: Option<u32>,
    #[serde(default)]
    vision_start_token_id: Option<u32>,
    #[serde(default)]
    vision_end_token_id: Option<u32>,
    #[serde(default)]
    video_start_token_id: Option<u32>,
    #[serde(default)]
    video_end_token_id: Option<u32>,
}

#[derive(Debug, Clone)]
pub struct Ling32Config {
    pub text: Ling32TextConfig,
    pub eos_ids: Vec<u32>,
    pub image_token_id: Option<u32>,
    pub video_token_id: Option<u32>,
    pub vision_start_token_id: Option<u32>,
    pub vision_end_token_id: Option<u32>,
    pub video_start_token_id: Option<u32>,
    pub video_end_token_id: Option<u32>,
}

impl Ling32Config {
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        let root: RootConfig =
            serde_json::from_slice(bytes).map_err(|e| format!("config.json: {e}"))?;
        let mut eos = Vec::new();
        for v in [&root.eos_token_id, &root.text_config.eos_token_id] {
            if let Some(val) = v {
                match val {
                    serde_json::Value::Number(n) => {
                        if let Some(id) = n.as_u64() {
                            eos.push(id as u32);
                        }
                    }
                    serde_json::Value::Array(arr) => {
                        for x in arr {
                            if let Some(id) = x.as_u64() {
                                eos.push(id as u32);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        // По generation_config.json оба конца диалога: <|endoftext|> (156892) и <|role_end|> (156895).
        for id in [156892u32, 156895u32] {
            if !eos.contains(&id) {
                eos.push(id);
            }
        }
        Ok(Self {
            text: root.text_config,
            eos_ids: eos,
            image_token_id: root.image_token_id,
            video_token_id: root.video_token_id,
            vision_start_token_id: root.vision_start_token_id,
            vision_end_token_id: root.vision_end_token_id,
            video_start_token_id: root.video_start_token_id,
            video_end_token_id: root.video_end_token_id,
        })
    }

    /// Число H+W пар в 3D M-RoPE (`mrope_section[1] + mrope_section[2]`, по умолчанию 24).
    pub fn mrope_hw_dim(&self) -> usize {
        if self.text.mrope_section.len() >= 3 {
            self.text.mrope_section[1] + self.text.mrope_section[2]
        } else {
            24
        }
    }

    /// Является ли слой `l` полным MLA-вниманием (иначе — линейный KDA).
    pub fn is_mla(&self, l: usize) -> bool {
        let g = self.text.layer_group_size;
        (l + 1) % g == 0 || l >= (self.text.num_hidden_layers / g) * g
    }

    /// Является ли слой `l` MoE-слоем (иначе — плотный MLP).
    pub fn is_moe(&self, l: usize) -> bool {
        self.text.num_experts > 0 && l >= self.text.first_k_dense_replace
    }

    /// Ограничение SwiGLU для маршрутизируемых экспертов слоя `l` (`0.0` — без ограничения).
    pub fn expert_swiglu_limit(&self, l: usize) -> f32 {
        self.text.expert_swiglu_limit_list.get(l).copied().unwrap_or(0.0)
    }

    /// Ограничение SwiGLU для общего эксперта слоя `l` (`0.0` — без ограничения).
    pub fn shared_swiglu_limit(&self, l: usize) -> f32 {
        self.text.share_expert_swiglu_limit_list.get(l).copied().unwrap_or(0.0)
    }

    pub fn qk_head_dim(&self) -> usize {
        self.text.qk_nope_head_dim + self.text.qk_rope_head_dim
    }
}
