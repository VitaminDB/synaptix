use serde::Deserialize;
use synaptix_llm_common::model::ModelError;

pub const DFLASH_COMPONENT: &str = "dflash";
pub const DFLASH_PREFIX: &str = "dflash";

#[derive(Debug, Clone, Deserialize)]
struct RopeParams {
    #[serde(default = "default_theta")]
    rope_theta: f32,
}

fn default_theta() -> f32 {
    500_000.0
}

#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
struct RawConfig {
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    rms_norm_eps: f32,
    sliding_window: usize,
    block_size: usize,
    mask_token_id: u32,
    target_layer_ids: Vec<usize>,
    max_position_embeddings: usize,
    layer_types: Vec<String>,
    rope_parameters: RopeParams,
    dflash_config: Option<RawDFlash2>,
}

#[derive(Debug, Clone, Deserialize)]
struct RawDFlash2 {
    block_size: Option<usize>,
    mask_token_id: Option<u32>,
    target_layer_ids: Option<Vec<usize>>,
    #[serde(default)]
    conv_kernel_size: usize,
    #[serde(default)]
    conv_group_size: usize,
    #[serde(default)]
    selector_rank: usize,
    #[serde(default)]
    selector_top_k: usize,
}

impl Default for RawConfig {
    fn default() -> Self {
        Self {
            hidden_size: 6656,
            intermediate_size: 19_968,
            num_hidden_layers: 5,
            num_attention_heads: 32,
            num_key_value_heads: 8,
            head_dim: 128,
            rms_norm_eps: 1.0e-5,
            sliding_window: 2048,
            block_size: 16,
            mask_token_id: 201_818,
            target_layer_ids: vec![1, 13, 25, 37, 49],
            max_position_embeddings: 131_072,
            layer_types: Vec::new(),
            rope_parameters: RopeParams { rope_theta: default_theta() },
            dflash_config: None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct DFlashConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub rms_norm_eps: f32,
    pub sliding_window: usize,
    pub block_size: usize,
    pub mask_token_id: u32,
    pub target_layer_ids: Vec<usize>,
    pub max_position_embeddings: usize,
    pub rope_theta: f32,
    pub conv_taps: usize,
    pub conv_group: usize,
    pub selector_rank: usize,
    pub selector_top_k: usize,
}

impl DFlashConfig {
    pub fn from_hf_bytes(bytes: &[u8]) -> Result<Self, ModelError> {
        let raw: RawConfig = serde_json::from_slice(bytes)
            .map_err(|e| ModelError::Load(format!("dflash config: {e}")))?;
        if !raw.layer_types.is_empty()
            && raw.layer_types.iter().any(|t| t != "sliding_attention")
        {
            return Err(ModelError::Load(
                "dflash: поддержаны только sliding_attention-слои".into(),
            ));
        }
        if raw.num_attention_heads % raw.num_key_value_heads != 0 {
            return Err(ModelError::Load("dflash: GQA heads % kv_heads != 0".into()));
        }
        let mut raw = raw;
        let v2 = raw.dflash_config.take();
        if let Some(d) = &v2 {
            if let Some(b) = d.block_size {
                raw.block_size = b;
            }
            if let Some(m) = d.mask_token_id {
                raw.mask_token_id = m;
            }
            if let Some(t) = &d.target_layer_ids {
                raw.target_layer_ids = t.clone();
            }
        }
        if raw.block_size < 2 {
            return Err(ModelError::Load("dflash: block_size < 2".into()));
        }
        let (conv_taps, conv_group, selector_rank, selector_top_k) = v2
            .map(|d| (d.conv_kernel_size, d.conv_group_size, d.selector_rank, d.selector_top_k))
            .unwrap_or_default();
        if conv_taps > 0 && (conv_group == 0 || raw.hidden_size % conv_group != 0) {
            return Err(ModelError::Load("dflash: conv_group_size не делит hidden_size".into()));
        }
        Ok(Self {
            conv_taps,
            conv_group,
            selector_rank,
            selector_top_k,
            hidden_size: raw.hidden_size,
            intermediate_size: raw.intermediate_size,
            num_hidden_layers: raw.num_hidden_layers,
            num_attention_heads: raw.num_attention_heads,
            num_key_value_heads: raw.num_key_value_heads,
            head_dim: raw.head_dim,
            rms_norm_eps: raw.rms_norm_eps,
            sliding_window: raw.sliding_window,
            block_size: raw.block_size,
            mask_token_id: raw.mask_token_id,
            target_layer_ids: raw.target_layer_ids,
            max_position_embeddings: raw.max_position_embeddings,
            rope_theta: raw.rope_parameters.rope_theta,
        })
    }

    pub fn draft_len(&self) -> usize {
        self.block_size - 1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE: &str = r#"{
        "architectures": ["MuseGlimmerAssistantModel"],
        "block_size": 16,
        "head_dim": 128,
        "hidden_size": 6656,
        "intermediate_size": 19968,
        "mask_token_id": 201818,
        "max_position_embeddings": 131072,
        "num_attention_heads": 32,
        "num_hidden_layers": 5,
        "num_key_value_heads": 8,
        "rms_norm_eps": 1e-05,
        "sliding_window": 2048,
        "layer_types": ["sliding_attention","sliding_attention","sliding_attention","sliding_attention","sliding_attention"],
        "target_layer_ids": [1, 13, 25, 37, 49],
        "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"}
    }"#;

    #[test]
    fn parses_config() {
        let c = DFlashConfig::from_hf_bytes(SAMPLE.as_bytes()).unwrap();
        assert_eq!(c.num_hidden_layers, 5);
        assert_eq!(c.num_key_value_heads, 8);
        assert_eq!(c.block_size, 16);
        assert_eq!(c.draft_len(), 15);
        assert_eq!(c.mask_token_id, 201_818);
        assert_eq!(c.target_layer_ids, vec![1, 13, 25, 37, 49]);
        assert_eq!(c.rope_theta, 500_000.0);
    }

    #[test]
    fn parses_dflash2_config() {
        let raw = r#"{"architectures": ["DFlash2DraftModel"], "model_type": "qwen3", "hidden_size": 6656,
            "intermediate_size": 19968, "num_hidden_layers": 5, "num_attention_heads": 32, "num_key_value_heads": 8,
            "head_dim": 128, "rms_norm_eps": 1e-05, "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
            "max_position_embeddings": 1048576, "sliding_window": 2048,
            "dflash_config": {"block_size": 16, "mask_token_id": 201818, "target_layer_ids": [1, 13, 25, 37, 49],
                "conv_kernel_size": 2, "conv_group_size": 16, "selector_rank": 256, "selector_top_k": 16},
            "layer_types": ["sliding_attention","sliding_attention","sliding_attention","sliding_attention","sliding_attention"]}"#;
        let c = DFlashConfig::from_hf_bytes(raw.as_bytes()).unwrap();
        assert_eq!((c.block_size, c.mask_token_id, c.draft_len()), (16, 201_818, 15));
        assert_eq!(c.target_layer_ids, vec![1, 13, 25, 37, 49]);
        assert_eq!((c.conv_taps, c.conv_group), (2, 16));
        assert_eq!((c.selector_rank, c.selector_top_k), (256, 16));
    }
}
