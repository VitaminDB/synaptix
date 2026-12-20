use synaptix_core::dtype::DType;
use synaptix_core::tensor::Tensor;
use synaptix_llm_common::moe::MoeFfn;
use synaptix_llm_common::WeightSource;

use crate::kern::{self, fe, R};
use crate::loader::Mistral5Weights;

use super::cache::{LayerState, ModelCache};
use super::types::{Attn, Indexer, Mtp};
use super::{f32t, lin, moe_config, Mistral5Model, ACT};

impl Mistral5Model {
    pub fn mtp_present(w: &Mistral5Weights) -> bool {
        w.config.mtp_depth > 0 && w.contains("mtp_linear.weight") && w.contains("mtp_layers.0.experts.gate_up_proj")
    }

    pub fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    pub fn load_mtp(&mut self, w: &Mistral5Weights) -> R<()> {
        let dev = self.device;
        let cfg = &self.config;
        let p = "mtp_layers.0";
        let a = format!("{p}.attention");
        let i = format!("{a}.indexer");
        let indexer = if cfg.dsa.is_some() && w.contains(&format!("{i}.wk.weight")) {
            Some(Indexer {
                q_norm_w: f32t(w, &format!("{i}.q_input_norm.weight"), dev)?,
                q_norm_b: f32t(w, &format!("{i}.q_input_norm.bias"), dev)?,
                wq_b: lin(w, &format!("{i}.wq_b.weight"), dev)?,
                wk: lin(w, &format!("{i}.wk.weight"), dev)?,
                wproj: lin(w, &format!("{i}.weights_proj.weight"), dev)?,
                k_norm_w: f32t(w, &format!("{i}.k_norm.weight"), dev)?,
                k_norm_b: f32t(w, &format!("{i}.k_norm.bias"), dev)?,
            })
        } else {
            None
        };
        let bias = w.host_f32(&format!("{p}.router_biases"))?;
        let mc = moe_config(cfg, bias, 64);
        self.mtp = Some(Mtp {
            eagle: lin(w, "mtp_linear.weight", dev)?,
            norm_e: f32t(w, "mtp_norm_e.weight", dev)?,
            norm_h: f32t(w, "mtp_norm_h.weight", dev)?,
            attn_norm: f32t(w, &format!("{p}.attention_norm.weight"), dev)?,
            attn: Attn {
                wq: lin(w, &format!("{a}.wq.weight"), dev)?,
                wk: lin(w, &format!("{a}.wk.weight"), dev)?,
                wv: lin(w, &format!("{a}.wv.weight"), dev)?,
                wo: lin(w, &format!("{a}.wo.weight"), dev)?,
                indexer,
            },
            ffn_norm: f32t(w, &format!("{p}.ffn_norm.weight"), dev)?,
            shortcut_norm: f32t(w, &format!("{p}.shortcut_moe_pre_norm.weight"), dev)?,
            moe: MoeFfn::load(w, p, mc, dev, ACT, DType::NVFP4)?,
            down: lin(w, &format!("{p}.routed_expert_down_proj.weight"), dev)?,
            lat_norm: f32t(w, &format!("{p}.routed_expert_norm.weight"), dev)?,
            up: lin(w, &format!("{p}.routed_expert_up_proj.weight"), dev)?,
            sh_w1: lin(w, &format!("{p}.shared_experts.w1.weight"), dev)?,
            sh_w2: lin(w, &format!("{p}.shared_experts.w2.weight"), dev)?,
            norm: f32t(w, "mtp_norm.weight", dev)?,
        });
        Ok(())
    }

    pub fn mtp_forward(&self, next: &[u32], h: &Tensor, p0: usize, cache: &mut ModelCache) -> R<Tensor> {
        let m = self.mtp.as_ref().ok_or_else(|| fe("слой MTP не загружен"))?;
        let c = &self.config;
        let eps = c.norm_eps;
        let t = next.len();
        if p0 + t > cache.max_seq {
            return Err(fe(format!("MTP: контекст {} > ёмкости {}", p0 + t, cache.max_seq)));
        }
        self.ensure_mtp_state(cache)?;
        let e = kern::rms(&self.embed_rows(next, None)?, Some(&m.norm_e), eps, ACT)?;
        let hh = kern::rms(h, Some(&m.norm_h), eps, ACT)?;
        let x = m.eagle.forward(&Tensor::cat(&[&e, &hh], 1).map_err(fe)?)?;
        let x = kern::to(&x, DType::F32)?;
        let pos: Vec<i32> = (p0..p0 + t).map(|p| p as i32).collect();
        let pos = Tensor::from_vec(pos, vec![t], self.device).map_err(fe)?;
        let normed = kern::rms(&x, Some(&m.attn_norm), eps, ACT)?;
        let sc = kern::rms(&x, Some(&m.shortcut_norm), eps, ACT)?;
        let n = self.blocks.len();
        let Some(LayerState::Attn { k, v, ik }) = cache.layers.get_mut(n) else {
            return Err(fe("MTP: нет KV слоя"));
        };
        let ao = self.attn(&m.attn, &normed, &pos, p0, k, v, ik.as_ref())?;
        let resid = x.add(&kern::to(&ao, DType::F32)?).map_err(fe)?;
        let hf = kern::rms(&resid, Some(&m.ffn_norm), eps, ACT)?;
        let lat = m.down.forward(&sc)?;
        let routed = m.moe.forward_routed(&lat, Some(&sc))?;
        let routed = m.up.forward(&kern::rms(&routed, Some(&m.lat_norm), eps, ACT)?)?;
        let shared = m.sh_w2.forward(&kern::relu2c(&m.sh_w1.forward(&hf)?, c.clamp, ACT)?)?;
        let (routed, shared) = (kern::to(&routed, DType::F32)?, kern::to(&shared, DType::F32)?);
        let out = resid.add(&routed).and_then(|r| r.add(&shared)).map_err(fe)?;
        kern::rms(&out, Some(&m.norm), eps, ACT)
    }

    fn ensure_mtp_state(&self, cache: &mut ModelCache) -> R<()> {
        if cache.layers.len() > self.blocks.len() {
            return Ok(());
        }
        let c = &self.config;
        let cap = cache.max_seq;
        let ik = match (&c.dsa, self.mtp.as_ref().map(|m| m.attn.indexer.is_some())) {
            (Some(d), Some(true)) => Some(kern::zeros(vec![cap, d.head_dim], DType::F32, self.device)?),
            _ => None,
        };
        cache.layers.push(LayerState::Attn {
            k: kern::zeros(vec![cap, c.head_dim], ACT, self.device)?,
            v: kern::zeros(vec![cap, c.head_dim], ACT, self.device)?,
            ik,
        });
        Ok(())
    }
}
