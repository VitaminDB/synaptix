use synaptix_core::device::Device;
use synaptix_core::tensor::Tensor;
use synaptix_llm_common::moe::MoeFfn;
use synaptix_llm_common::QLinear;

use crate::kern::{fe, R};
use crate::loader::Mistral5Weights;

pub(crate) fn sigm(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

pub struct Port {
    pub(crate) read: Tensor,
    pub(crate) coef: Option<Tensor>,
}

impl Port {
    pub(crate) fn load(w: &Mistral5Weights, prefix: &str, max_forget: f32, with_write: bool, dev: Device) -> R<Self> {
        let r: Vec<f32> = w.host_f32(&format!("{prefix}.read_logit"))?.into_iter().map(sigm).collect();
        let s = r.len();
        let read = Tensor::from_vec(r, vec![s], dev).map_err(fe)?;
        let coef = if with_write {
            let wl = w.host_f32(&format!("{prefix}.write_logit"))?;
            let rl = w.host_f32(&format!("{prefix}.retention_logit"))?;
            let mut c: Vec<f32> = wl.iter().map(|x| 2.0 * sigm(*x)).collect();
            c.extend(rl.iter().map(|x| 1.0 - max_forget * sigm(-x)));
            Some(Tensor::from_vec(c, vec![2 * s], dev).map_err(fe)?)
        } else {
            None
        };
        Ok(Self { read, coef })
    }
}

pub struct Gdp {
    pub(crate) qkvz: QLinear,
    pub(crate) db: QLinear,
    pub(crate) conv_w: Tensor,
    pub(crate) a_log: Tensor,
    pub(crate) dt_bias: Tensor,
    pub(crate) o_norm: Tensor,
    pub(crate) o_proj: QLinear,
}

pub struct Attn {
    pub(crate) wq: QLinear,
    pub(crate) wk: QLinear,
    pub(crate) wv: QLinear,
    pub(crate) wo: QLinear,
    pub(crate) indexer: Option<Indexer>,
}

pub struct Indexer {
    pub(crate) q_norm_w: Tensor,
    pub(crate) q_norm_b: Tensor,
    pub(crate) wq_b: QLinear,
    pub(crate) wk: QLinear,
    pub(crate) wproj: QLinear,
    pub(crate) k_norm_w: Tensor,
    pub(crate) k_norm_b: Tensor,
}

pub enum MixerW {
    Gdp(Gdp),
    Attn(Attn),
}

pub enum FfnW {
    None,
    Dense { w1: QLinear, w2: QLinear },
    Moe {
        moe: MoeFfn,
        shortcut: Port,
        shortcut_norm: Tensor,
        down: QLinear,
        lat_norm: Tensor,
        up: QLinear,
        sh_w1: QLinear,
        sh_w2: QLinear,
    },
}

pub struct Block {
    pub(crate) in_norm: Tensor,
    pub(crate) attn_port: Port,
    pub(crate) mixer: MixerW,
    pub(crate) ffn_norm: Option<Tensor>,
    pub(crate) ffn_port: Option<Port>,
    pub(crate) ffn: FfnW,
}

pub struct Media<'a> {
    pub feats: &'a [f32],
    pub inject: &'a [(usize, usize)],
}

pub struct SpecCapture {
    pub(crate) p0: usize,
    pub(crate) t: usize,
    pub(crate) layers: Vec<(usize, Tensor, Tensor)>,
}

pub struct Mtp {
    pub(crate) eagle: QLinear,
    pub(crate) norm_e: Tensor,
    pub(crate) norm_h: Tensor,
    pub(crate) attn_norm: Tensor,
    pub(crate) attn: Attn,
    pub(crate) ffn_norm: Tensor,
    pub(crate) shortcut_norm: Tensor,
    pub(crate) moe: MoeFfn,
    pub(crate) down: QLinear,
    pub(crate) lat_norm: Tensor,
    pub(crate) up: QLinear,
    pub(crate) sh_w1: QLinear,
    pub(crate) sh_w2: QLinear,
    pub(crate) norm: Tensor,
}
