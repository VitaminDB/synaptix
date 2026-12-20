pub mod cache;
pub mod decode_graph;
pub mod mtp;
pub mod types;

use std::path::PathBuf;
use std::sync::Arc;

use synaptix_core::device::Device;
use synaptix_core::dtype::DType;
use synaptix_core::tensor::Tensor;
use synaptix_llm_common::config::Activation;
use synaptix_llm_common::moe::{ExpertCache, ExpertSource, MoeConfig, MoeExt, MoeFfn};
use synaptix_llm_common::{ModelError, QLinear, WeightSource};

use crate::config::{Ffn, Mistral5Config, Mixer};
use crate::kern::{self, fe, R};
use crate::loader::Mistral5Weights;

pub use cache::{GdpSnapshot, LayerState, ModelCache};
pub use types::{Attn, Block, FfnW, Gdp, Indexer, Media, MixerW, Mtp, Port, SpecCapture};

pub(crate) const ACT: DType = DType::BF16;
const CHUNKED_SCAN_FROM: usize = 256;

#[derive(Clone, Debug)]
pub struct Mistral5ModelOptions {
    pub quant_gdp_mxfp8: bool,
    pub quant_lm_head_mxfp8: bool,
    pub dump_dir: Option<PathBuf>,
    pub topk_override: Option<usize>,
}

impl Default for Mistral5ModelOptions {
    fn default() -> Self {
        Self {
            quant_gdp_mxfp8: false,
            quant_lm_head_mxfp8: true,
            dump_dir: None,
            topk_override: None,
        }
    }
}

pub(crate) fn lin(w: &dyn WeightSource, key: &str, dev: Device) -> R<QLinear> {
    if let Some(q) = w.quant(key, dev) {
        return Ok(QLinear::Quant(q?));
    }
    QLinear::build(w.tensor(key, dev, ACT)?, ACT, ACT)
}

fn lin_dense_or_mxfp8(w: &dyn WeightSource, key: &str, dev: Device, mxfp8: bool) -> R<QLinear> {
    if let Some(q) = w.quant(key, dev) {
        return Ok(QLinear::Quant(q?));
    }
    let t = w.tensor(key, dev, ACT)?;
    let qdt = if mxfp8 { DType::MXFP8 } else { ACT };
    QLinear::build(t, qdt, ACT)
}

fn lin_cat_or_mxfp8(w: &dyn WeightSource, keys: &[String], dev: Device, mxfp8: bool) -> R<QLinear> {
    let parts: Vec<Tensor> = keys.iter().map(|k| w.tensor(k, dev, ACT)).collect::<R<_>>()?;
    let refs: Vec<&Tensor> = parts.iter().collect();
    let t = kern::contig(&Tensor::cat(&refs, 0).map_err(fe)?)?;
    drop(parts);
    let qdt = if mxfp8 { DType::MXFP8 } else { ACT };
    QLinear::build(t, qdt, ACT)
}

pub(crate) fn f32t(w: &dyn WeightSource, key: &str, dev: Device) -> R<Tensor> {
    kern::contig(&w.tensor(key, dev, DType::F32)?)
}

pub(crate) fn moe_config(cfg: &Mistral5Config, bias: Vec<f32>, chunk: usize) -> MoeConfig {
    let m = &cfg.moe;
    MoeConfig {
        hidden_size: m.latent,
        moe_intermediate_size: m.expert_hidden,
        num_experts: m.experts,
        num_experts_per_tok: m.top_k,
        shared_intermediate_size: 0,
        norm_topk_prob: true,
        chunk,
        skip_below: 0.0,
        router_key: None,
        per_expert_scale: None,
        activation: Activation::Relu2Clamp(cfg.clamp.round() as u32),
        ext: MoeExt {
            sigmoid_scoring: true,
            select_bias: Some(bias),
            routed_scale: m.routed_scale,
            shared_ungated: true,
            router_hidden: Some(cfg.hidden),
        },
    }
}

pub struct Mistral5Model {
    pub config: Mistral5Config,
    pub device: Device,
    pub(crate) embed: Vec<u16>,
    pub(crate) blocks: Vec<Block>,
    pub(crate) readout: Tensor,
    pub(crate) norm: Tensor,
    pub(crate) lm_head: QLinear,
    pub(crate) expert_cache: Option<Arc<ExpertCache>>,
    pub(crate) mtp: Option<Mtp>,
    pub(crate) opts: Mistral5ModelOptions,
    pub(crate) decode_graph: decode_graph::DecodeGraphCell,
}

impl Mistral5Model {
    pub fn build(
        w: &Mistral5Weights,
        device: Device,
        expert_cache: Option<Arc<ExpertCache>>,
        expert_source: Option<Arc<dyn ExpertSource>>,
        chunk: usize,
    ) -> R<Self> {
        Self::build_with_options(w, device, expert_cache, expert_source, chunk, Mistral5ModelOptions::default())
    }

    pub fn build_with_options(
        w: &Mistral5Weights,
        device: Device,
        expert_cache: Option<Arc<ExpertCache>>,
        expert_source: Option<Arc<dyn ExpertSource>>,
        chunk: usize,
        opts: Mistral5ModelOptions,
    ) -> R<Self> {
        let cfg = w.config.clone();
        if cfg.moe.bias_on_logits {
            return Err(ModelError::Load("mistral5: поправка роутера к логиту не поддержана".into()));
        }
        if (cfg.clamp - cfg.clamp.round()).abs() > 1e-6 {
            return Err(ModelError::Load(format!("mistral5: зажим relu² {} не целый", cfg.clamp)));
        }
        if cfg.gdp.key_dim != 128 || cfg.gdp.value_dim != 64 {
            return Err(ModelError::Load("mistral5: ядро GDP рассчитано на головы 128/64".into()));
        }
        let dev = device;
        let mut blocks = Vec::with_capacity(cfg.blocks.len());
        for (b, blk) in cfg.blocks.iter().enumerate() {
            let p = format!("model.layers.{b}");
            let a = format!("{p}.self_attn");
            let mixer = match blk.mixer {
                Mixer::Gdp => MixerW::Gdp(Gdp {
                    qkvz: lin_cat_or_mxfp8(
                        w,
                        &["wq", "wk", "wv", "wo_gate"].map(|n| format!("{a}.{n}.weight")),
                        dev,
                        opts.quant_gdp_mxfp8,
                    )?,
                    db: lin_cat_or_mxfp8(
                        w,
                        &["w_decay", "w_beta"].map(|n| format!("{a}.{n}.weight")),
                        dev,
                        false,
                    )?,
                    conv_w: {
                        let parts: Vec<Tensor> = ["q_conv1d", "k_conv1d", "v_conv1d"].iter().map(|n| f32t(w, &format!("{a}.{n}.weight"), dev)).collect::<R<_>>()?;
                        let refs: Vec<&Tensor> = parts.iter().collect();
                        kern::contig(&Tensor::cat(&refs, 0).map_err(fe)?)?
                    },
                    a_log: f32t(w, &format!("{a}.A_log"), dev)?,
                    dt_bias: f32t(w, &format!("{a}.dt_bias"), dev)?,
                    o_norm: f32t(w, &format!("{a}.o_norm.weight"), dev)?,
                    o_proj: lin_dense_or_mxfp8(w, &format!("{a}.o_proj.weight"), dev, opts.quant_gdp_mxfp8)?,
                }),
                Mixer::Attn { indexer } => MixerW::Attn(Attn {
                    wq: lin(w, &format!("{a}.wq.weight"), dev)?,
                    wk: lin(w, &format!("{a}.wk.weight"), dev)?,
                    wv: lin(w, &format!("{a}.wv.weight"), dev)?,
                    wo: lin(w, &format!("{a}.o_proj.weight"), dev)?,
                    indexer: if indexer && cfg.dsa.is_some() {
                        let i = format!("{a}.indexer");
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
                    },
                }),
            };
            let m = format!("{p}.mlp");
            let ffn = match blk.ffn {
                Ffn::None => FfnW::None,
                Ffn::Dense => FfnW::Dense {
                    w1: lin(w, &format!("{m}.w1.weight"), dev)?,
                    w2: lin(w, &format!("{m}.w2.weight"), dev)?,
                },
                Ffn::Moe => {
                    let bias = w.host_f32(&format!("{m}.router_biases"))?;
                    let mc = moe_config(&cfg, bias, chunk);
                    let moe = match (&expert_cache, &expert_source) {
                        (Some(c), Some(s)) => MoeFfn::load_lazy(w, &m, mc, dev, ACT, DType::NVFP4, c.clone(), b, s.clone())?,
                        (Some(c), None) => MoeFfn::load_offloaded(w, &m, mc, dev, ACT, DType::NVFP4, c.clone(), b)?,
                        (None, _) => MoeFfn::load(w, &m, mc, dev, ACT, DType::NVFP4)?,
                    };
                    FfnW::Moe {
                        moe,
                        shortcut: Port::load(w, &format!("{m}.shortcut_wide_residual"), cfg.max_forget, false, dev)?,
                        shortcut_norm: f32t(w, &format!("{m}.shortcut_norm.weight"), dev)?,
                        down: lin(w, &format!("{m}.routed_expert_down_proj.weight"), dev)?,
                        lat_norm: f32t(w, &format!("{m}.routed_expert_norm.weight"), dev)?,
                        up: lin(w, &format!("{m}.routed_expert_up_proj.weight"), dev)?,
                        sh_w1: lin(w, &format!("{m}.shared_experts.w1.weight"), dev)?,
                        sh_w2: lin(w, &format!("{m}.shared_experts.w2.weight"), dev)?,
                    }
                }
            };
            let has_ffn = blk.ffn != Ffn::None;
            blocks.push(Block {
                in_norm: f32t(w, &format!("{p}.input_layernorm.weight"), dev)?,
                attn_port: Port::load(w, &format!("{p}.attention_wide_residual"), cfg.max_forget, true, dev)?,
                mixer,
                ffn_norm: if has_ffn { Some(f32t(w, &format!("{p}.post_attention_layernorm.weight"), dev)?) } else { None },
                ffn_port: if has_ffn { Some(Port::load(w, &format!("{p}.ffn_wide_residual"), cfg.max_forget, true, dev)?) } else { None },
                ffn,
            });
        }
        let readout: Vec<f32> = w.host_f32("model.wide_residual_readout.read_logit")?.into_iter().map(types::sigm).collect();
        let s = readout.len();
        let lm_head = lin_dense_or_mxfp8(w, "lm_head.weight", dev, opts.quant_lm_head_mxfp8)?;
        if let Device::Cuda(ord) = dev {
            if opts.quant_gdp_mxfp8 || opts.quant_lm_head_mxfp8 {
                let _ = synaptix_core::memory::cuda_pool::hard_trim_all_pools_device(ord);
            }
        }
        Ok(Self {
            embed: load_embed(w, &cfg)?,
            readout: Tensor::from_vec(readout, vec![s], dev).map_err(fe)?,
            norm: f32t(w, "model.norm.weight", dev)?,
            lm_head,
            blocks,
            config: cfg,
            device,
            expert_cache,
            mtp: None,
            opts,
            decode_graph: decode_graph::DecodeGraphCell::new(),
        })
    }

    pub fn attach_zc(&mut self, pool: &Arc<synaptix_llm_common::moe_zc::ZcPool>) {
        for b in &mut self.blocks {
            if let FfnW::Moe { moe, .. } = &mut b.ffn {
                moe.attach_zc(pool.clone());
            }
        }
    }

    pub fn expert_cache(&self) -> Option<&Arc<ExpertCache>> {
        self.expert_cache.as_ref()
    }

    pub fn n_moe(&self) -> usize {
        self.config.blocks.iter().filter(|b| b.ffn == Ffn::Moe).count()
    }

    pub fn make_cache(&self, max_seq: usize) -> R<ModelCache> {
        let c = &self.config;
        let cap = max_seq.max(1);
        let mut layers = Vec::with_capacity(c.blocks.len());
        for blk in &c.blocks {
            layers.push(match blk.mixer {
                Mixer::Gdp => LayerState::Gdp {
                    conv: kern::zeros(vec![c.gdp.conv_kernel - 1, c.gdp.conv_dim()], DType::F32, self.device)?,
                    ssm: kern::zeros(vec![c.gdp.heads, c.gdp.key_dim, c.gdp.value_dim], DType::F32, self.device)?,
                },
                Mixer::Attn { indexer } => LayerState::Attn {
                    k: kern::zeros(vec![cap, c.head_dim], ACT, self.device)?,
                    v: kern::zeros(vec![cap, c.head_dim], ACT, self.device)?,
                    ik: match (&c.dsa, indexer) {
                        (Some(d), true) => Some(kern::zeros(vec![cap, d.head_dim], DType::F32, self.device)?),
                        _ => None,
                    },
                },
            });
        }
        Ok(ModelCache { layers, ids: Vec::new(), max_seq: cap })
    }

    pub fn grow_cache(&self, cache: &mut ModelCache, max_seq: usize) -> R<()> {
        let n = cache.ids.len();
        for l in &mut cache.layers {
            if let LayerState::Attn { k, v, ik } = l {
                for t in [Some(k), Some(v), ik.as_mut()].into_iter().flatten() {
                    let fresh = kern::zeros(vec![max_seq, t.dims()[1]], t.dtype(), self.device)?;
                    if n > 0 {
                        let rows = kern::contig(&t.narrow(0, 0, n).map_err(fe)?)?;
                        let pos = Tensor::from_vec((0..n as i32).collect::<Vec<_>>(), vec![n], self.device).map_err(fe)?;
                        kern::cache_put(&rows, &fresh, &pos)?;
                    }
                    *t = fresh;
                }
            }
        }
        cache.max_seq = max_seq;
        Ok(())
    }

    pub fn reset_cache(&self, cache: &mut ModelCache) -> R<()> {
        for l in &mut cache.layers {
            if let LayerState::Gdp { conv, ssm } = l {
                *conv = kern::zeros(conv.dims().to_vec(), DType::F32, self.device)?;
                *ssm = kern::zeros(ssm.dims().to_vec(), DType::F32, self.device)?;
            }
        }
        cache.ids.clear();
        Ok(())
    }

    pub fn kv_bytes_per_token(&self) -> usize {
        let kv_per_layer = 2 * self.config.head_dim * ACT.bytes_for_numel(1);
        let ik_per_layer = self.config.dsa.as_ref().map_or(0, |d| d.head_dim * DType::F32.bytes_for_numel(1));
        self.config
            .blocks
            .iter()
            .map(|b| match b.mixer {
                Mixer::Attn { indexer } => kv_per_layer + if indexer { ik_per_layer } else { 0 },
                Mixer::Gdp => 0,
            })
            .sum()
    }

    pub(crate) fn embed_rows(&self, ids: &[u32], media: Option<&Media>) -> R<Tensor> {
        let h = self.config.hidden;
        let mut v = vec![0f32; ids.len() * h];
        for (i, id) in ids.iter().enumerate() {
            let r = (*id as usize).min(self.config.vocab - 1);
            for (o, b) in v[i * h..(i + 1) * h].iter_mut().zip(&self.embed[r * h..(r + 1) * h]) {
                *o = f32::from_bits((*b as u32) << 16);
            }
        }
        if let Some(m) = media {
            for &(pos, row) in m.inject {
                let src = m.feats.get(row * h..(row + 1) * h).ok_or_else(|| fe(format!("признаков картинки меньше {}", row + 1)))?;
                v[pos * h..(pos + 1) * h].copy_from_slice(src);
            }
        }
        Tensor::from_vec(v, vec![ids.len(), h], self.device).map_err(fe)
    }

    pub fn forward(&self, ids: &[u32], cache: &mut ModelCache, rows: Option<usize>) -> R<Tensor> {
        self.forward_media(ids, cache, rows, None)
    }

    pub fn forward_media(&self, ids: &[u32], cache: &mut ModelCache, rows: Option<usize>, media: Option<&Media>) -> R<Tensor> {
        let p0 = cache.ids.len();
        let t = ids.len();
        if p0 + t > cache.max_seq {
            return Err(fe(format!("контекст {} > ёмкости {}", p0 + t, cache.max_seq)));
        }
        let out = self.forward_inner(ids, p0, cache, rows, media, None)?;
        cache.ids.extend_from_slice(ids);
        Ok(out)
    }

    pub fn forward_spec(&self, ids: &[u32], cache: &mut ModelCache) -> R<(Tensor, SpecCapture)> {
        let p0 = cache.ids.len();
        if p0 + ids.len() > cache.max_seq {
            return Err(fe(format!("контекст {} > ёмкости {}", p0 + ids.len(), cache.max_seq)));
        }
        let mut cap = Vec::new();
        let out = self.forward_inner(ids, p0, cache, None, None, Some(&mut cap))?;
        cache.ids.extend_from_slice(ids);
        Ok((out, SpecCapture { p0, t: ids.len(), layers: cap }))
    }

    pub fn spec_commit(&self, cache: &mut ModelCache, cap: SpecCapture, keep: usize) -> R<()> {
        if keep == 0 || keep > cap.t {
            return Err(fe(format!("спекуляция: оставить {keep} из {}", cap.t)));
        }
        if keep < cap.t {
            for (bi, pc, ps) in cap.layers {
                let Some(LayerState::Gdp { conv, ssm }) = cache.layers.get_mut(bi) else {
                    return Err(fe(format!("спекуляция: слой {bi} не GDP")));
                };
                let (cd, sd) = (conv.dims().to_vec(), ssm.dims().to_vec());
                *conv = kern::contig(&pc.narrow(0, keep - 1, 1).map_err(fe)?)?.reshape(cd).map_err(fe)?;
                *ssm = kern::contig(&ps.narrow(0, keep - 1, 1).map_err(fe)?)?.reshape(sd).map_err(fe)?;
            }
        }
        cache.ids.truncate(cap.p0 + keep);
        Ok(())
    }

    fn forward_inner(
        &self,
        ids: &[u32],
        p0: usize,
        cache: &mut ModelCache,
        rows: Option<usize>,
        media: Option<&Media>,
        mut cap: Option<&mut Vec<(usize, Tensor, Tensor)>>,
    ) -> R<Tensor> {
        let c = &self.config;
        let t = ids.len();
        let dev = self.device;
        let eps = c.norm_eps;
        let pos: Vec<i32> = (p0..p0 + t).map(|p| p as i32).collect();
        let pos = Tensor::from_vec(pos, vec![t], dev).map_err(fe)?;
        let x = kern::wide_init(&self.embed_rows(ids, media)?, c.streams)?;
        let n_blocks = self.blocks.len();
        let (mut cur_h, mut cur_sc) = if let Some(b0) = self.blocks.first() {
            match &b0.ffn {
                FfnW::Moe { shortcut, shortcut_norm, .. } => {
                    let (h, sc) = kern::wide_read2(&x, &b0.attn_port.read, Some(&b0.in_norm), &shortcut.read, Some(shortcut_norm), eps, ACT)?;
                    (h, Some(sc))
                }
                _ => (kern::wide_read(&x, &b0.attn_port.read, Some(&b0.in_norm), eps, ACT)?, None),
            }
        } else {
            return kern::wide_read(&x, &self.readout, Some(&self.norm), eps, ACT);
        };
        let mut final_h: Option<Tensor> = None;
        for (bi, (blk, st)) in self.blocks.iter().zip(cache.layers.iter_mut()).enumerate() {
            let y = match (&blk.mixer, st) {
                (MixerW::Gdp(g), LayerState::Gdp { conv, ssm }) => self.gdp(g, &cur_h, conv, ssm, cap.as_deref_mut(), bi)?,
                (MixerW::Attn(a), LayerState::Attn { k, v, ik }) => self.attn(a, &cur_h, &pos, p0, k, v, ik.as_ref())?,
                _ => return Err(fe(format!("блок {bi}: состояние не того типа"))),
            };
            self.dump(bi, "mixer", &y);
            let attn_coef = blk.attn_port.coef.as_ref().expect("запись");
            let next_blk = self.blocks.get(bi + 1);
            if let (Some(port), Some(norm)) = (&blk.ffn_port, &blk.ffn_norm) {
                let hf = kern::wide_write_read(&x, &y, None, attn_coef, &port.read, Some(norm), eps, ACT)?;
                let coef = port.coef.as_ref().expect("запись");
                let (u1, u2) = match &blk.ffn {
                    FfnW::Dense { w1, w2 } => {
                        let a1 = w1.forward(&hf)?;
                        self.dump(bi, "ffn_in", &hf);
                        self.dump(bi, "ffn_w1", &a1);
                        let z = w2.forward(&kern::relu2c(&a1, c.clamp, ACT)?)?;
                        self.dump(bi, "ffn", &z);
                        (z, None)
                    }
                    FfnW::Moe { moe, down, lat_norm, up, sh_w1, sh_w2, .. } => {
                        let sc = cur_sc.as_ref().expect("вход роутера");
                        let lat = down.forward(sc)?;
                        let routed = moe.forward_routed(&lat, Some(sc))?;
                        let routed = up.forward(&kern::rms(&routed, Some(lat_norm), eps, ACT)?)?;
                        let shared = sh_w2.forward(&kern::relu2c(&sh_w1.forward(&hf)?, c.clamp, ACT)?)?;
                        (routed, Some(shared))
                    }
                    FfnW::None => unreachable!(),
                };
                if let Some(nb) = next_blk {
                    match &nb.ffn {
                        FfnW::Moe { shortcut, shortcut_norm, .. } => {
                            let (nh, nsc) = kern::wide_write_read2(&x, &u1, u2.as_ref(), coef, &nb.attn_port.read, Some(&nb.in_norm), &shortcut.read, Some(shortcut_norm), eps, ACT)?;
                            cur_h = nh;
                            cur_sc = Some(nsc);
                        }
                        _ => {
                            cur_h = kern::wide_write_read(&x, &u1, u2.as_ref(), coef, &nb.attn_port.read, Some(&nb.in_norm), eps, ACT)?;
                            cur_sc = None;
                        }
                    }
                } else if rows.is_none_or(|r| r >= t) {
                    final_h = Some(kern::wide_write_read(&x, &u1, u2.as_ref(), coef, &self.readout, Some(&self.norm), eps, ACT)?);
                } else {
                    kern::wide_write(&x, &u1, u2.as_ref(), coef)?;
                }
            } else if let Some(nb) = next_blk {
                match &nb.ffn {
                    FfnW::Moe { shortcut, shortcut_norm, .. } => {
                        let (nh, nsc) = kern::wide_write_read2(&x, &y, None, attn_coef, &nb.attn_port.read, Some(&nb.in_norm), &shortcut.read, Some(shortcut_norm), eps, ACT)?;
                        cur_h = nh;
                        cur_sc = Some(nsc);
                    }
                    _ => {
                        cur_h = kern::wide_write_read(&x, &y, None, attn_coef, &nb.attn_port.read, Some(&nb.in_norm), eps, ACT)?;
                        cur_sc = None;
                    }
                }
            } else if bi + 1 == n_blocks && rows.is_none_or(|r| r >= t) {
                final_h = Some(kern::wide_write_read(&x, &y, None, attn_coef, &self.readout, Some(&self.norm), eps, ACT)?);
            } else {
                kern::wide_write(&x, &y, None, attn_coef)?;
            }
            self.trace(bi, &x);
        }
        if let Some(h) = final_h {
            return Ok(h);
        }
        let x = match rows {
            Some(r) if r < t => kern::contig(&x.narrow(0, t - r, r).map_err(fe)?)?,
            _ => x,
        };
        kern::wide_read(&x, &self.readout, Some(&self.norm), eps, ACT)
    }

    pub fn logits(&self, hidden: &Tensor) -> R<Tensor> {
        if self.config.logits_f32 {
            self.lm_head.forward_f32(hidden)
        } else {
            kern::to(&self.lm_head.forward(hidden)?, DType::F32)
        }
    }

    pub(crate) fn gdp(
        &self,
        g: &Gdp,
        h: &Tensor,
        conv: &mut Tensor,
        ssm: &mut Tensor,
        cap: Option<&mut Vec<(usize, Tensor, Tensor)>>,
        bi: usize,
    ) -> R<Tensor> {
        let c = &self.config.gdp;
        let t = h.dims()[0];
        let qkvz = g.qkvz.forward(h)?;
        let db = g.db.forward(h)?;
        let cd = c.conv_dim();
        let z_off = cd;
        if t == 1 && cap.is_none() {
            let cv = kern::conv_silu_strided(&qkvz, cd, &g.conv_w, conv, c.conv_kernel, None)?;
            let o = kern::gdp_scan_gate_norm(&cv, &qkvz, z_off, &db, &g.a_log, &g.dt_bias, ssm, &g.o_norm, c.heads, c.householder, self.config.norm_eps, ACT)?;
            return g.o_proj.forward(&o);
        }
        let per = match cap {
            Some(_) => Some((
                kern::empty(vec![t, c.conv_kernel - 1, cd], DType::F32, self.device)?,
                kern::empty(vec![t, c.heads, c.key_dim, c.value_dim], DType::F32, self.device)?,
            )),
            None => None,
        };
        let cv = kern::conv_silu_strided(&qkvz, cd, &g.conv_w, conv, c.conv_kernel, per.as_ref().map(|p| &p.0))?;
        let o = if per.is_none() && t >= CHUNKED_SCAN_FROM {
            const WIN: usize = 4096;
            if t <= WIN {
                kern::gdp_scan_chunked_strided(&cv, &db, 0, &g.a_log, &g.dt_bias, ssm, c.heads, c.householder)?
            } else {
                let mut parts = Vec::with_capacity(t.div_ceil(WIN));
                for st in (0..t).step_by(WIN) {
                    let n = WIN.min(t - st);
                    let cvw = kern::contig(&cv.narrow(0, st, n).map_err(fe)?)?;
                    let dbw = kern::contig(&db.narrow(0, st, n).map_err(fe)?)?;
                    parts.push(kern::gdp_scan_chunked_strided(&cvw, &dbw, 0, &g.a_log, &g.dt_bias, ssm, c.heads, c.householder)?);
                }
                let refs: Vec<&Tensor> = parts.iter().collect();
                Tensor::cat(&refs, 0).map_err(fe)?
            }
        } else {
            kern::gdp_scan_strided(&cv, &db, 0, &g.a_log, &g.dt_bias, ssm, c.heads, c.householder, per.as_ref().map(|p| &p.1))?
        };
        if let (Some(cap), Some((pc, ps))) = (cap, per) {
            cap.push((bi, pc, ps));
        }
        let o = kern::gate_norm_strided(&o, &qkvz, z_off, &g.o_norm, c.heads, c.value_dim, self.config.norm_eps, ACT)?;
        g.o_proj.forward(&o)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn attn(
        &self,
        a: &Attn,
        h: &Tensor,
        pos: &Tensor,
        p0: usize,
        kc: &mut Tensor,
        vc: &mut Tensor,
        ik: Option<&Tensor>,
    ) -> R<Tensor> {
        let c = &self.config;
        let t = h.dims()[0];
        let (nh, hd) = (c.heads, c.head_dim);
        let q = kern::to(&a.wq.forward(h)?, ACT)?;
        let k = a.wk.forward(h)?;
        let v = a.wv.forward(h)?;
        let s = p0 + t;
        if let (Some(ix), Some(ik), Some(d)) = (&a.indexer, ik, &c.dsa) {
            let kx = kern::layernorm(&ix.wk.forward(h)?, &ix.k_norm_w, &ix.k_norm_b, d.norm_eps, DType::F32)?;
            kern::cache_put_kv(&k, kc, &v, vc, pos, Some((&kx, ik)))?;
            let topk = self.opts.topk_override.unwrap_or(d.topk);
            if s > topk {
                let qn = kern::layernorm(h, &ix.q_norm_w, &ix.q_norm_b, d.norm_eps, ACT)?;
                let qx = kern::to(&ix.wq_b.forward(&qn)?, DType::F32)?.reshape(vec![t, d.heads, d.head_dim]).map_err(fe)?;
                let wscale = 1.0 / ((d.head_dim as f32).sqrt() * (d.heads as f32).sqrt());
                let wx = kern::contig(&kern::to(&ix.wproj.forward(h)?, DType::F32)?.mul_scalar(wscale).map_err(fe)?)?;
                let scores = kern::idx_score(&kern::contig(&qx)?, &wx, ik, pos, s)?;
                let valid: Vec<u32> = (p0..p0 + t).map(|p| p as u32 + 1).collect();
                let valid = Tensor::from_vec(valid, vec![t], self.device).map_err(fe)?;
                let sel = kern::contig(&scores.topk_wide(&valid, topk).map_err(fe)?)?;
                let q3 = kern::contig(&q.reshape(vec![t, nh, hd]).map_err(fe)?)?;
                let o = kern::sparse_attn(&q3, kc, vc, &sel, 1.0 / (hd as f32).sqrt())?;
                return a.wo.forward(&o.reshape(vec![t, nh * hd]).map_err(fe)?);
            }
        } else {
            kern::cache_put_kv(&k, kc, &v, vc, pos, None)?;
        }
        if t == 1 && hd == 256 {
            let o = kern::mqa_decode(&q, kc, vc, pos, nh, 1.0 / (hd as f32).sqrt())?;
            return a.wo.forward(&o);
        }
        let q4 = kern::contig(&q.reshape(vec![1, t, nh, hd]).and_then(|q| q.transpose(1, 2)).map_err(fe)?)?;
        let k4 = kc.narrow(0, 0, s).and_then(|k| k.reshape(vec![1, 1, s, hd])).map_err(fe)?;
        let v4 = vc.narrow(0, 0, s).and_then(|v| v.reshape(vec![1, 1, s, hd])).map_err(fe)?;
        let o = q4.flash_attention(&k4, &v4, 1.0 / (hd as f32).sqrt(), true).map_err(fe)?;
        let o = kern::contig(&o.transpose(1, 2).map_err(fe)?)?.reshape(vec![t, nh * hd]).map_err(fe)?;
        a.wo.forward(&o)
    }

    fn trace(&self, b: usize, x: &Tensor) {
        let Some(dir) = &self.opts.dump_dir else { return };
        if let Ok(v) = x.flatten_all().and_then(|t| t.to_vec1::<f32>()) {
            let bytes: Vec<u8> = v.iter().flat_map(|f| f.to_le_bytes()).collect();
            let _ = std::fs::write(dir.join(format!("block{b:02}.f32")), bytes);
        }
    }

    fn dump(&self, b: usize, name: &str, x: &Tensor) {
        let Some(dir) = &self.opts.dump_dir else { return };
        if let Ok(v) = x.to_dtype(DType::F32).and_then(|t| t.flatten_all()).and_then(|t| t.to_vec1::<f32>()) {
            let bytes: Vec<u8> = v.iter().flat_map(|f| f.to_le_bytes()).collect();
            let _ = std::fs::write(dir.join(format!("b{b:02}_{name}.f32")), bytes);
        }
    }
}

fn load_embed(w: &Mistral5Weights, cfg: &Mistral5Config) -> R<Vec<u16>> {
    let key = "model.embed_tokens.weight";
    let t = w.tensor(key, Device::Cpu, DType::F32)?;
    let v = t.flatten_all().and_then(|t| t.to_vec1::<f32>()).map_err(fe)?;
    if v.len() != cfg.vocab * cfg.hidden {
        return Err(ModelError::Load(format!("{key}: {} элементов", v.len())));
    }
    Ok(v.iter().map(|x| half::bf16::from_f32(*x).to_bits()).collect())
}
