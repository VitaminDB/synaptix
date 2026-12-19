//! Конфигурация Mistral 5 из `params.json` (формат Mistral consolidated).
//!
//! Модель — цепочка блоков `смеситель + (необязательный) FFN`. Шаблон
//! `hybrid_layer_pattern` задаёт подслои: `M` — Gated DeltaProduct, `*` —
//! внимание MQA (без RoPE, с индексатором DSA), `-` — плотный FFN, `E` — MoE.
//! FFN принадлежит смесителю перед ним. В весах подслои пронумерованы
//! подряд (`layers.<подслой>`), в бандле — по блокам (`model.layers.<блок>`).

use serde_json::Value;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mixer {
    /// Gated DeltaNet с `num_householder` шагами дельта-правила на токен.
    Gdp,
    /// MQA по одному KV-заголовку, без RoPE; `indexer` — свой индексатор DSA.
    Attn { indexer: bool },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ffn {
    None,
    Dense,
    Moe,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Block {
    pub mixer: Mixer,
    pub ffn: Ffn,
    /// Подслой смесителя и FFN в нумерации весов.
    pub mixer_sub: usize,
    pub ffn_sub: Option<usize>,
}

#[derive(Debug, Clone)]
pub struct GdpConfig {
    pub heads: usize,
    pub key_dim: usize,
    pub value_dim: usize,
    pub conv_kernel: usize,
    pub householder: usize,
}

impl GdpConfig {
    pub fn q_dim(&self) -> usize {
        self.heads * self.key_dim
    }
    pub fn k_dim(&self) -> usize {
        self.heads * self.householder * self.key_dim
    }
    pub fn v_dim(&self) -> usize {
        self.heads * self.householder * self.value_dim
    }
    pub fn out_dim(&self) -> usize {
        self.heads * self.value_dim
    }
    pub fn conv_dim(&self) -> usize {
        self.q_dim() + self.k_dim() + self.v_dim()
    }
}

#[derive(Debug, Clone)]
pub struct MoeConfig {
    pub experts: usize,
    pub top_k: usize,
    pub routed_scale: f32,
    pub expert_hidden: usize,
    pub latent: usize,
    pub shared: usize,
    /// Поправка роутера к оценке `sigmoid` (`score`) или к логиту (`logit`).
    pub bias_on_logits: bool,
}

#[derive(Debug, Clone)]
pub struct DsaConfig {
    pub topk: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub norm_eps: f32,
}

#[derive(Debug, Clone)]
pub struct VisionConfig {
    pub hidden: usize,
    pub layers: usize,
    pub heads: usize,
    pub intermediate: usize,
    pub patch: usize,
    pub image_size: usize,
    pub merge: usize,
    pub rope_theta: f32,
    pub image_token_id: u32,
    pub image_break_token_id: u32,
    pub image_end_token_id: u32,
    pub gelu_tanh: bool,
}

#[derive(Debug, Clone)]
pub struct Mistral5Config {
    pub hidden: usize,
    pub sublayers: usize,
    pub pattern: String,
    pub blocks: Vec<Block>,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub ffn_hidden: usize,
    pub norm_eps: f32,
    pub vocab: usize,
    pub max_positions: usize,
    pub clamp: f32,
    pub streams: usize,
    pub max_forget: f32,
    pub gdp: GdpConfig,
    pub moe: MoeConfig,
    pub dsa: Option<DsaConfig>,
    pub vision: Option<VisionConfig>,
    /// Глубина драфта MTP (0 — головы нет).
    pub mtp_depth: usize,
    pub logits_f32: bool,
}

fn err(m: impl Into<String>) -> String {
    format!("mistral5 params.json: {}", m.into())
}

fn u(v: &Value, k: &str) -> Result<usize, String> {
    v.get(k).and_then(Value::as_u64).map(|x| x as usize).ok_or_else(|| err(format!("нет {k}")))
}

fn f(v: &Value, k: &str) -> Result<f32, String> {
    v.get(k).and_then(Value::as_f64).map(|x| x as f32).ok_or_else(|| err(format!("нет {k}")))
}

/// Разбор шаблона на блоки (как `parse_hybrid_layer_pattern` эталона).
pub fn parse_pattern(pattern: &str) -> Result<Vec<Block>, String> {
    let mut blocks: Vec<Block> = Vec::new();
    for (i, ch) in pattern.chars().enumerate() {
        match ch {
            'M' => blocks.push(Block { mixer: Mixer::Gdp, ffn: Ffn::None, mixer_sub: i, ffn_sub: None }),
            '*' => blocks.push(Block { mixer: Mixer::Attn { indexer: false }, ffn: Ffn::None, mixer_sub: i, ffn_sub: None }),
            '-' | 'E' => {
                let b = blocks.last_mut().filter(|b| b.ffn == Ffn::None).ok_or_else(|| err(format!("FFN «{ch}» в позиции {i} без смесителя")))?;
                b.ffn = if ch == 'E' { Ffn::Moe } else { Ffn::Dense };
                b.ffn_sub = Some(i);
            }
            o => return Err(err(format!("символ «{o}» в hybrid_layer_pattern"))),
        }
    }
    Ok(blocks)
}

impl Mistral5Config {
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        let v: Value = serde_json::from_slice(bytes).map_err(|e| err(e.to_string()))?;
        Self::from_value(&v)
    }

    pub fn from_value(v: &Value) -> Result<Self, String> {
        let pattern = v.get("hybrid_layer_pattern").and_then(Value::as_str).ok_or_else(|| err("нет hybrid_layer_pattern"))?.to_string();
        let sublayers = u(v, "n_layers")?;
        if pattern.chars().count() != sublayers {
            return Err(err(format!("шаблон на {} подслоёв, n_layers = {sublayers}", pattern.len())));
        }
        if v.get("nope").and_then(Value::as_str) != Some("nope") {
            return Err(err("ожидалось внимание без RoPE (nope = \"nope\")"));
        }
        if v.get("ffn_type").and_then(Value::as_str) != Some("squared_relu") {
            return Err(err("ожидался ffn_type = squared_relu"));
        }
        let mut blocks = parse_pattern(&pattern)?;

        let g = v.get("gdp").ok_or_else(|| err("нет gdp"))?;
        if u(g, "n_qk_heads")? != u(g, "n_v_heads")? || g.get("output_gate").and_then(Value::as_str) != Some("mamba2") {
            return Err(err("GDP: нужны n_qk_heads = n_v_heads и output_gate = mamba2"));
        }
        if g.pointer("/decay/activation").and_then(Value::as_str).is_some_and(|a| a != "softplus") || g.pointer("/decay/lower_bound").is_some_and(|x| !x.is_null()) {
            return Err(err("GDP: поддержано затухание softplus без нижней границы"));
        }
        let gdp = GdpConfig {
            heads: u(g, "n_qk_heads")?,
            key_dim: u(g, "qk_head_dim")?,
            value_dim: u(g, "v_head_dim")?,
            conv_kernel: u(g, "conv_kernel_size")?,
            householder: u(g, "num_householder")?,
        };

        let m = v.get("moe").ok_or_else(|| err("нет moe"))?;
        if m.get("renorm_strategy").and_then(Value::as_str) != Some("NORMALIZED_SIGMOID") {
            return Err(err("MoE: поддержан только NORMALIZED_SIGMOID"));
        }
        if !m.get("shortcut_moe_pos1").and_then(Value::as_bool).unwrap_or(false) || !m.get("expert_latent_rms_norm").and_then(Value::as_bool).unwrap_or(false) {
            return Err(err("MoE: ожидался shortcut MoE с нормой латента"));
        }
        let moe = MoeConfig {
            experts: u(m, "num_experts")?,
            top_k: u(m, "num_experts_per_tok")?,
            routed_scale: f(m, "routed_scale").unwrap_or(1.0),
            expert_hidden: u(m, "expert_hidden_dim")?,
            latent: u(m, "expert_latent_dim")?,
            shared: u(m, "num_shared_experts").unwrap_or(1),
            bias_on_logits: m.get("router_bias_space").and_then(Value::as_str) == Some("logit"),
        };

        let dsa = match v.get("dsa").filter(|d| d.get("topk").and_then(Value::as_u64).is_some()) {
            Some(d) => {
                if d.get("rope_head_dim").and_then(Value::as_u64).unwrap_or(0) != 0 {
                    return Err(err("DSA: индексатор с RoPE не поддержан"));
                }
                // `sharing` — по подслоям: `full` — свой индексатор, `off` — плотное.
                let sharing: Vec<&str> = d.get("sharing").and_then(Value::as_str).map(|s| s.split(',').collect()).unwrap_or_default();
                for b in &mut blocks {
                    if let Mixer::Attn { indexer } = &mut b.mixer {
                        let mode = if sharing.is_empty() { "full" } else { sharing[b.mixer_sub % sharing.len()] };
                        match mode {
                            "full" => *indexer = true,
                            "off" => {}
                            o => return Err(err(format!("DSA: режим «{o}» (общий индекс) не поддержан"))),
                        }
                    }
                }
                Some(DsaConfig { topk: u(d, "topk")?, heads: u(d, "n_heads")?, head_dim: u(d, "head_dim")?, norm_eps: f(d, "norm_eps").unwrap_or(1e-6) })
            }
            None => None,
        };

        let wr = v.pointer("/residual/wide_residual").ok_or_else(|| err("нет residual.wide_residual"))?;
        let vision = match v.get("vision_encoder").filter(|x| x.is_object()) {
            Some(ve) => Some(VisionConfig {
                hidden: u(ve, "hidden_size")?,
                layers: u(ve, "num_hidden_layers")?,
                heads: u(ve, "num_attention_heads")?,
                intermediate: u(ve, "intermediate_size")?,
                patch: u(ve, "patch_size")?,
                image_size: u(ve, "max_image_size").or_else(|_| u(ve, "image_size"))?,
                merge: u(ve, "spatial_merge_size").unwrap_or(1),
                rope_theta: f(ve, "rope_theta").unwrap_or(10000.0),
                image_token_id: u(ve, "image_token_id")? as u32,
                image_break_token_id: u(ve, "image_break_token_id")? as u32,
                image_end_token_id: u(ve, "image_end_token_id")? as u32,
                gelu_tanh: ve.get("projector_gelu_tanh_approximate").and_then(Value::as_bool).unwrap_or(false),
            }),
            None => None,
        };
        let mtp_depth = v.get("mtp").and_then(|m| m.get("depth")).and_then(Value::as_u64).unwrap_or(0) as usize;

        Ok(Self {
            hidden: u(v, "dim")?,
            sublayers,
            pattern,
            blocks,
            heads: u(v, "n_heads")?,
            kv_heads: u(v, "n_kv_heads")?,
            head_dim: u(v, "head_dim")?,
            ffn_hidden: u(v, "hidden_dim")?,
            norm_eps: f(v, "norm_eps")?,
            vocab: u(v, "vocab_size")?,
            max_positions: u(v, "max_position_embeddings").or_else(|_| u(v, "max_seq_len")).unwrap_or(131072),
            clamp: f(v, "squared_relu_tanh_clamp_scale")?,
            streams: u(wr, "num_residuals")?,
            max_forget: wr.pointer("/retention/max_forget").and_then(Value::as_f64).unwrap_or(0.0) as f32,
            gdp,
            moe,
            dsa,
            vision,
            mtp_depth,
            logits_f32: v.get("unemb_logits_in_fp32").and_then(Value::as_bool).unwrap_or(false),
        })
    }

    /// Блок, которому принадлежит подслой весов.
    pub fn block_of_sublayer(&self) -> Vec<usize> {
        let mut out = vec![usize::MAX; self.sublayers];
        for (b, blk) in self.blocks.iter().enumerate() {
            out[blk.mixer_sub] = b;
            if let Some(s) = blk.ffn_sub {
                out[s] = b;
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pattern_nano() {
        let p = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
        let b = parse_pattern(p).unwrap();
        assert_eq!(b.len(), 40);
        assert_eq!(b.iter().filter(|b| b.mixer == Mixer::Gdp).count(), 32);
        assert_eq!(b.iter().filter(|b| b.ffn == Ffn::Moe).count(), 28);
        assert_eq!(b.iter().filter(|b| b.ffn == Ffn::Dense).count(), 4);
        assert_eq!(b.iter().filter(|b| b.ffn == Ffn::None).count(), 8);
        assert_eq!(b[0], Block { mixer: Mixer::Gdp, ffn: Ffn::Dense, mixer_sub: 0, ffn_sub: Some(1) });
        assert_eq!(b[3].mixer_sub, 5);
        assert_eq!(b[3].ffn_sub, Some(6));
    }
}
