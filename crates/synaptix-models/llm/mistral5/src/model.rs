//! Прямой проход Mistral 5 (CUDA).
//!
//! Потоки широкого остатка `[T, S, H]` — F32. Блок: чтение потоков
//! (`Σ σ(read)·x_s`, RMSNorm) → смеситель (GDP или MQA) → запись
//! (`x_s·(1 − f·σ(−ret)) + 2σ(write)·y`); у блока с FFN — второе чтение,
//! FFN (плотный relu² или латентный shortcut-MoE) и вторая запись. Вход
//! роутера MoE читается из потоков ДО записи смесителя. Проекции — BF16
//! (MXFP8 по заводской шкале у внимания и FFN), эксперты — заводской MXFP4
//! через общий [`MoeFfn`] (активация `Relu2Clamp`, без гейта).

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

const ACT: DType = DType::BF16;

fn lin(w: &dyn WeightSource, key: &str, dev: Device) -> R<QLinear> {
    if let Some(q) = w.quant(key, dev) {
        return Ok(QLinear::Quant(q?));
    }
    QLinear::build(w.tensor(key, dev, ACT)?, ACT, ACT)
}

/// Плотная BF16-проекция из нескольких матриц, склеенных по строкам.
fn lin_cat(w: &dyn WeightSource, keys: &[String], dev: Device) -> R<QLinear> {
    let parts: Vec<Tensor> = keys.iter().map(|k| w.tensor(k, dev, ACT)).collect::<R<_>>()?;
    let refs: Vec<&Tensor> = parts.iter().collect();
    let t = kern::contig(&Tensor::cat(&refs, 0).map_err(fe)?)?;
    QLinear::build(t, ACT, ACT)
}

fn f32t(w: &dyn WeightSource, key: &str, dev: Device) -> R<Tensor> {
    kern::contig(&w.tensor(key, dev, DType::F32)?)
}

fn sigm(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Коэффициенты порта остатка на карте: чтение `σ(read)` `[S]`, запись
/// `[2σ(write); 1 − f·σ(−ret)]` `[2S]`.
pub struct Port {
    read: Tensor,
    coef: Option<Tensor>,
}

impl Port {
    fn load(w: &Mistral5Weights, prefix: &str, max_forget: f32, with_write: bool, dev: Device) -> R<Self> {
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
    /// q | k | v | гейт выхода — одна BF16-проекция.
    qkvz: QLinear,
    /// Логиты затухания `[H]` и β `[H·NH]`.
    db: QLinear,
    conv_w: Tensor,
    a_log: Tensor,
    dt_bias: Tensor,
    o_norm: Tensor,
    o_proj: QLinear,
}

pub struct Attn {
    wq: QLinear,
    wk: QLinear,
    wv: QLinear,
    wo: QLinear,
    indexer: Option<Indexer>,
}

/// Индексатор DSA: `score[t, s] = Σ_h w_h·relu(q_h·k_s)`, внимание — по top-k.
pub struct Indexer {
    q_norm_w: Tensor,
    q_norm_b: Tensor,
    wq_b: QLinear,
    wk: QLinear,
    wproj: QLinear,
    k_norm_w: Tensor,
    k_norm_b: Tensor,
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
    in_norm: Tensor,
    attn_port: Port,
    mixer: MixerW,
    ffn_norm: Option<Tensor>,
    ffn_port: Option<Port>,
    ffn: FfnW,
}

/// Состояние блока в сессии.
pub enum LayerState {
    Gdp { conv: Tensor, ssm: Tensor },
    /// KV внимания и ключи индексатора `[CAP, 128]` F32 (если он есть).
    Attn { k: Tensor, v: Tensor, ik: Option<Tensor> },
}

/// Признаки картинок для куска префилла: строки `[n, H]` F32 на хосте и пары
/// (позиция в куске, строка признаков).
pub struct Media<'a> {
    pub feats: &'a [f32],
    pub inject: &'a [(usize, usize)],
}

/// Состояния GDP проверочного прогона спекуляции ([`Mistral5Model::forward_spec`]).
pub struct SpecCapture {
    p0: usize,
    t: usize,
    /// (блок, окно свёртки `[T, K-1, C]`, состояние `[T, H, DK, DV]`).
    layers: Vec<(usize, Tensor, Tensor)>,
}

/// Слой MTP — драфтер в духе EAGLE (vLLM `MistralLarge5MTP`): вход —
/// `eagle_linear([norm_e(эмб. следующего токена); norm_h(скрытое)])`, один
/// блок с ОДНИМ потоком остатка (MQA с индексатором, латентный shortcut-MoE и
/// shared-эксперт), финальная норма; голова — общая с моделью. Свой KV
/// хранится последним слоем кэша сессии.
pub struct Mtp {
    eagle: QLinear,
    norm_e: Tensor,
    norm_h: Tensor,
    attn_norm: Tensor,
    attn: Attn,
    ffn_norm: Tensor,
    shortcut_norm: Tensor,
    moe: MoeFfn,
    down: QLinear,
    lat_norm: Tensor,
    up: QLinear,
    sh_w1: QLinear,
    sh_w2: QLinear,
    norm: Tensor,
}

/// Снимок рекуррентного состояния кэша ([`ModelCache::snapshot`]).
pub struct GdpSnapshot {
    /// Длина `ids` в момент снимка.
    pub len: usize,
    layers: Vec<(usize, Tensor, Tensor)>,
}

pub struct ModelCache {
    pub layers: Vec<LayerState>,
    pub ids: Vec<u32>,
    pub max_seq: usize,
}

impl ModelCache {
    pub fn seq_len(&self) -> usize {
        self.ids.len()
    }

    /// Перенести тензоры состояния на `dev`.
    pub fn move_to(&mut self, dev: Device) -> R<()> {
        for l in &mut self.layers {
            match l {
                LayerState::Gdp { conv, ssm } => {
                    *conv = conv.to_device(dev).map_err(fe)?;
                    *ssm = ssm.to_device(dev).map_err(fe)?;
                }
                LayerState::Attn { k, v, ik } => {
                    *k = k.to_device(dev).map_err(fe)?;
                    *v = v.to_device(dev).map_err(fe)?;
                    if let Some(t) = ik {
                        *t = t.to_device(dev).map_err(fe)?;
                    }
                }
            }
        }
        Ok(())
    }

    /// Снимок рекуррентного состояния (свёртки и состояния GDP) на текущей
    /// длине — копией в RAM. KV и ключи индексатора не копируются: они
    /// дописываются по позиции, и откат к снимку — это просто укорочение `ids`.
    pub fn snapshot(&self) -> R<GdpSnapshot> {
        let mut layers = Vec::new();
        for (i, l) in self.layers.iter().enumerate() {
            if let LayerState::Gdp { conv, ssm } = l {
                layers.push((i, conv.to_device(Device::Cpu).map_err(fe)?, ssm.to_device(Device::Cpu).map_err(fe)?));
            }
        }
        Ok(GdpSnapshot { len: self.ids.len(), layers })
    }

    /// Вернуть состояние к снимку `s` (снятому с этого же кэша) и укоротить `ids`.
    pub fn restore(&mut self, s: &GdpSnapshot) -> R<()> {
        if s.len > self.ids.len() {
            return Err(fe(format!("снимок на {} токенов длиннее кэша ({})", s.len, self.ids.len())));
        }
        for (i, conv, ssm) in &s.layers {
            let Some(LayerState::Gdp { conv: c, ssm: m }) = self.layers.get_mut(*i) else {
                return Err(fe(format!("снимок: слой {i} не GDP")));
            };
            let dev = c.device();
            *c = conv.to_device(dev).map_err(fe)?;
            *m = ssm.to_device(dev).map_err(fe)?;
        }
        self.ids.truncate(s.len);
        Ok(())
    }

    pub fn device_bytes(&self) -> usize {
        let b = |t: &Tensor| t.dtype().bytes_for_numel(t.numel());
        self.layers
            .iter()
            .map(|l| match l {
                LayerState::Gdp { conv, ssm } => b(conv) + b(ssm),
                LayerState::Attn { k, v, ik } => b(k) + b(v) + ik.as_ref().map_or(0, b),
            })
            .sum()
    }
}

pub struct Mistral5Model {
    pub config: Mistral5Config,
    pub device: Device,
    /// Таблица эмбеддингов в RAM (BF16-биты строк).
    embed: Vec<u16>,
    blocks: Vec<Block>,
    readout: Tensor,
    norm: Tensor,
    lm_head: QLinear,
    expert_cache: Option<Arc<ExpertCache>>,
    mtp: Option<Mtp>,
}

fn moe_config(cfg: &Mistral5Config, bias: Vec<f32>, chunk: usize) -> MoeConfig {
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
        ext: MoeExt { sigmoid_scoring: true, select_bias: Some(bias), routed_scale: m.routed_scale, shared_ungated: true, router_hidden: Some(cfg.hidden) },
    }
}

impl Mistral5Model {
    pub fn build(w: &Mistral5Weights, device: Device, expert_cache: Option<Arc<ExpertCache>>, expert_source: Option<Arc<dyn ExpertSource>>, chunk: usize) -> R<Self> {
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
                    qkvz: lin_cat(w, &["wq", "wk", "wv", "wo_gate"].map(|n| format!("{a}.{n}.weight")), dev)?,
                    db: lin_cat(w, &["w_decay", "w_beta"].map(|n| format!("{a}.{n}.weight")), dev)?,
                    conv_w: {
                        let parts: Vec<Tensor> = ["q_conv1d", "k_conv1d", "v_conv1d"].iter().map(|n| f32t(w, &format!("{a}.{n}.weight"), dev)).collect::<R<_>>()?;
                        let refs: Vec<&Tensor> = parts.iter().collect();
                        kern::contig(&Tensor::cat(&refs, 0).map_err(fe)?)?
                    },
                    a_log: f32t(w, &format!("{a}.A_log"), dev)?,
                    dt_bias: f32t(w, &format!("{a}.dt_bias"), dev)?,
                    o_norm: f32t(w, &format!("{a}.o_norm.weight"), dev)?,
                    o_proj: lin(w, &format!("{a}.o_proj.weight"), dev)?,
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
                Ffn::Dense => FfnW::Dense { w1: lin(w, &format!("{m}.w1.weight"), dev)?, w2: lin(w, &format!("{m}.w2.weight"), dev)? },
                Ffn::Moe => {
                    let bias = w.host_f32(&format!("{m}.router_biases"))?;
                    let mc = moe_config(&cfg, bias, chunk);
                    let moe = match (&expert_cache, &expert_source) {
                        (Some(c), Some(s)) => MoeFfn::load_lazy(w, &m, mc, dev, DType::F16, DType::NVFP4, c.clone(), b, s.clone())?,
                        (Some(c), None) => MoeFfn::load_offloaded(w, &m, mc, dev, DType::F16, DType::NVFP4, c.clone(), b)?,
                        (None, _) => MoeFfn::load(w, &m, mc, dev, DType::F16, DType::NVFP4)?,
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
        let readout: Vec<f32> = w.host_f32("model.wide_residual_readout.read_logit")?.into_iter().map(sigm).collect();
        let s = readout.len();
        Ok(Self {
            embed: load_embed(w, &cfg)?,
            readout: Tensor::from_vec(readout, vec![s], dev).map_err(fe)?,
            norm: f32t(w, "model.norm.weight", dev)?,
            lm_head: lin(w, "lm_head.weight", dev)?,
            blocks,
            config: cfg,
            device,
            expert_cache,
            mtp: None,
        })
    }

    /// Есть ли слой MTP в бандле.
    pub fn mtp_present(w: &Mistral5Weights) -> bool {
        w.config.mtp_depth > 0 && w.contains("mtp_linear.weight") && w.contains("mtp_layers.0.experts.gate_up_proj")
    }

    pub fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    /// Поднять слой MTP (эксперты — целиком на карту).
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
            moe: MoeFfn::load(w, p, mc, dev, DType::F16, DType::NVFP4)?,
            down: lin(w, &format!("{p}.routed_expert_down_proj.weight"), dev)?,
            lat_norm: f32t(w, &format!("{p}.routed_expert_norm.weight"), dev)?,
            up: lin(w, &format!("{p}.routed_expert_up_proj.weight"), dev)?,
            sh_w1: lin(w, &format!("{p}.shared_experts.w1.weight"), dev)?,
            sh_w2: lin(w, &format!("{p}.shared_experts.w2.weight"), dev)?,
            norm: f32t(w, "mtp_norm.weight", dev)?,
        });
        Ok(())
    }

    /// Прогон слоя MTP по позициям `p0..p0+T`: `next` — токены, СЛЕДУЮЩИЕ за
    /// позициями, `h` — скрытое модели (или прошлого шага MTP) на этих
    /// позициях `[T, H]`. Возвращает скрытое MTP после финальной нормы `[T, H]`
    /// (логиты — общей головой). KV слоя — последний слой `cache`.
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
        let ao = self.attn(usize::MAX, &m.attn, &normed, &pos, p0, k, v, ik.as_ref())?;
        let resid = x.add(&kern::to(&ao, DType::F32)?).map_err(fe)?;
        let hf = kern::rms(&resid, Some(&m.ffn_norm), eps, ACT)?;
        let lat = kern::to(&m.down.forward(&sc)?, DType::F16)?;
        let routed = m.moe.forward_routed(&lat, Some(&sc))?;
        let routed = m.up.forward(&kern::rms(&routed, Some(&m.lat_norm), eps, ACT)?)?;
        let shared = m.sh_w2.forward(&kern::relu2c(&m.sh_w1.forward(&hf)?, c.clamp, ACT)?)?;
        let (routed, shared) = (kern::to(&routed, DType::F32)?, kern::to(&shared, DType::F32)?);
        let out = resid.add(&routed).and_then(|r| r.add(&shared)).map_err(fe)?;
        kern::rms(&out, Some(&m.norm), eps, ACT)
    }

    /// KV слоя MTP — последним слоем кэша (кэш мог быть создан до подъёма MTP).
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
        cache.layers.push(LayerState::Attn { k: kern::zeros(vec![cap, c.head_dim], ACT, self.device)?, v: kern::zeros(vec![cap, c.head_dim], ACT, self.device)?, ik });
        Ok(())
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

    /// Увеличить ёмкость KV до `max_seq`, сохранив прогнанное.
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

    /// Обнулить состояние сессии (рекуррентное состояние GDP назад не откатывается).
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

    /// Байт KV на токен (слои внимания).
    pub fn kv_bytes_per_token(&self) -> usize {
        let n = self.config.blocks.iter().filter(|b| matches!(b.mixer, Mixer::Attn { .. })).count();
        n * 2 * self.config.head_dim * ACT.bytes_for_numel(1)
    }

    fn embed_rows(&self, ids: &[u32], media: Option<&Media>) -> R<Tensor> {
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

    /// Прогнать новые токены, дописав состояние. Возвращает скрытое после
    /// финальной нормы `[rows, H]` BF16 (`rows = None` — все строки).
    pub fn forward(&self, ids: &[u32], cache: &mut ModelCache, rows: Option<usize>) -> R<Tensor> {
        self.forward_media(ids, cache, rows, None)
    }

    /// [`Self::forward`] с признаками картинок вместо эмбеддингов на позициях
    /// `[IMG]` этого куска.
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

    /// Проверочный прогон спекуляции: все строки скрытого `[T, H]` и состояния
    /// GDP после каждого токена — чтобы [`Self::spec_commit`] оставил только
    /// принятую часть.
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

    /// Оставить из проверочного прогона первые `keep` токенов: состояния GDP —
    /// после `keep`-го токена, длина кэша — `p0 + keep` (KV и ключи индексатора
    /// дальше перепишутся следующим прогоном).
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

    fn forward_inner(&self, ids: &[u32], p0: usize, cache: &mut ModelCache, rows: Option<usize>, media: Option<&Media>, mut cap: Option<&mut Vec<(usize, Tensor, Tensor)>>) -> R<Tensor> {
        let c = &self.config;
        let t = ids.len();
        let dev = self.device;
        let eps = c.norm_eps;
        let pos: Vec<i32> = (p0..p0 + t).map(|p| p as i32).collect();
        let pos = Tensor::from_vec(pos, vec![t], dev).map_err(fe)?;
        let x = kern::wide_init(&self.embed_rows(ids, media)?, c.streams)?;
        for (bi, (blk, st)) in self.blocks.iter().zip(cache.layers.iter_mut()).enumerate() {
            let h = kern::wide_read(&x, &blk.attn_port.read, Some(&blk.in_norm), eps, ACT)?;
            let shortcut = match &blk.ffn {
                FfnW::Moe { shortcut, shortcut_norm, .. } => Some(kern::wide_read(&x, &shortcut.read, Some(shortcut_norm), eps, ACT)?),
                _ => None,
            };
            let y = match (&blk.mixer, st) {
                (MixerW::Gdp(g), LayerState::Gdp { conv, ssm }) => self.gdp(g, &h, conv, ssm, cap.as_deref_mut(), bi)?,
                (MixerW::Attn(a), LayerState::Attn { k, v, ik }) => self.attn(bi, a, &h, &pos, p0, k, v, ik.as_ref())?,
                _ => return Err(fe(format!("блок {bi}: состояние не того типа"))),
            };
            kern::wide_write(&x, &y, None, blk.attn_port.coef.as_ref().expect("запись"))?;
            dump(bi, "mixer", &y);
            if let (Some(port), Some(norm)) = (&blk.ffn_port, &blk.ffn_norm) {
                let hf = kern::wide_read(&x, &port.read, Some(norm), eps, ACT)?;
                let coef = port.coef.as_ref().expect("запись");
                match &blk.ffn {
                    FfnW::Dense { w1, w2 } => {
                        let a1 = w1.forward(&hf)?;
                        dump(bi, "ffn_in", &hf);
                        dump(bi, "ffn_w1", &a1);
                        let z = w2.forward(&kern::relu2c(&a1, c.clamp, ACT)?)?;
                        dump(bi, "ffn", &z);
                        kern::wide_write(&x, &z, None, coef)?;
                    }
                    FfnW::Moe { moe, down, lat_norm, up, sh_w1, sh_w2, .. } => {
                        let sc = shortcut.as_ref().expect("вход роутера");
                        let lat = kern::to(&down.forward(sc)?, DType::F16)?;
                        let routed = moe.forward_routed(&lat, Some(sc))?;
                        let routed = up.forward(&kern::rms(&routed, Some(lat_norm), eps, ACT)?)?;
                        let shared = sh_w2.forward(&kern::relu2c(&sh_w1.forward(&hf)?, c.clamp, ACT)?)?;
                        kern::wide_write(&x, &routed, Some(&shared), coef)?;
                    }
                    FfnW::None => {}
                }
            }
            trace(bi, &x);
        }
        let x = match rows {
            Some(r) if r < t => kern::contig(&x.narrow(0, t - r, r).map_err(fe)?)?,
            _ => x,
        };
        kern::wide_read(&x, &self.readout, Some(&self.norm), eps, ACT)
    }

    pub fn logits(&self, hidden: &Tensor) -> R<Tensor> {
        kern::to(&self.lm_head.forward(hidden)?, DType::F32)
    }

    fn gdp(&self, g: &Gdp, h: &Tensor, conv: &mut Tensor, ssm: &mut Tensor, cap: Option<&mut Vec<(usize, Tensor, Tensor)>>, bi: usize) -> R<Tensor> {
        let c = &self.config.gdp;
        let t = h.dims()[0];
        let qkvz = g.qkvz.forward(h)?;
        let cd = c.conv_dim();
        let mixed = kern::contig(&qkvz.narrow(1, 0, cd).map_err(fe)?)?;
        let z = kern::contig(&qkvz.narrow(1, cd, c.out_dim()).map_err(fe)?)?;
        let db = g.db.forward(h)?;
        // Спекулятивный прогон: состояния после каждого токена — для отката.
        let per = match cap {
            Some(_) => Some((
                kern::empty(vec![t, c.conv_kernel - 1, cd], DType::F32, self.device)?,
                kern::empty(vec![t, c.heads, c.key_dim, c.value_dim], DType::F32, self.device)?,
            )),
            None => None,
        };
        let cv = kern::conv_silu(&mixed, &g.conv_w, conv, c.conv_kernel, per.as_ref().map(|p| &p.0))?;
        // Длинный кусок — чанковым сканом (тензорные ядра вместо T шагов подряд);
        // короткий и проверочный — последовательным (там нужны состояния по токенам).
        let o = if per.is_none() && t >= chunked_scan_from() {
            // Окнами по 4096 токенов: рабочие буферы чанкового скана растут с
            // длиной (подшагов втрое больше токенов).
            const WIN: usize = 4096;
            if t <= WIN {
                kern::gdp_scan_chunked(&cv, &db, &g.a_log, &g.dt_bias, ssm, c.heads, c.householder)?
            } else {
                let mut parts = Vec::with_capacity(t.div_ceil(WIN));
                for st in (0..t).step_by(WIN) {
                    let n = WIN.min(t - st);
                    let cvw = kern::contig(&cv.narrow(0, st, n).map_err(fe)?)?;
                    let dbw = kern::contig(&db.narrow(0, st, n).map_err(fe)?)?;
                    parts.push(kern::gdp_scan_chunked(&cvw, &dbw, &g.a_log, &g.dt_bias, ssm, c.heads, c.householder)?);
                }
                let refs: Vec<&Tensor> = parts.iter().collect();
                Tensor::cat(&refs, 0).map_err(fe)?
            }
        } else {
            kern::gdp_scan(&cv, &db, &g.a_log, &g.dt_bias, ssm, c.heads, c.householder, per.as_ref().map(|p| &p.1))?
        };
        if let (Some(cap), Some((pc, ps))) = (cap, per) {
            cap.push((bi, pc, ps));
        }
        let o = kern::gate_norm(&o, &z, &g.o_norm, c.heads, c.value_dim, self.config.norm_eps, ACT)?;
        g.o_proj.forward(&o)
    }

    #[allow(clippy::too_many_arguments)]
    fn attn(&self, bi: usize, a: &Attn, h: &Tensor, pos: &Tensor, p0: usize, kc: &mut Tensor, vc: &mut Tensor, ik: Option<&Tensor>) -> R<Tensor> {
        let c = &self.config;
        let t = h.dims()[0];
        let (nh, hd) = (c.heads, c.head_dim);
        let q = kern::to(&a.wq.forward(h)?, ACT)?;
        let k = a.wk.forward(h)?;
        let v = a.wv.forward(h)?;
        if let Some(b) = dump_block().filter(|b| *b == bi) {
            dump(b, "attn_h", h);
            dump(b, "attn_q", &q);
            dump(b, "attn_k", &k);
            dump(b, "attn_v", &v);
        }
        kern::cache_put(&k, kc, pos)?;
        kern::cache_put(&v, vc, pos)?;
        let s = p0 + t;
        if let (Some(ix), Some(ik), Some(d)) = (&a.indexer, ik, &c.dsa) {
            // Ключи индексатора пишутся всегда: позже они понадобятся выбору.
            let kx = kern::layernorm(&ix.wk.forward(h)?, &ix.k_norm_w, &ix.k_norm_b, d.norm_eps, DType::F32)?;
            kern::cache_put(&kx, ik, pos)?;
            let topk = topk_override().unwrap_or(d.topk);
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
        }
        let q4 = kern::contig(&q.reshape(vec![1, t, nh, hd]).and_then(|q| q.transpose(1, 2)).map_err(fe)?)?;
        let k4 = kc.narrow(0, 0, s).and_then(|k| k.reshape(vec![1, 1, s, hd])).map_err(fe)?;
        let v4 = vc.narrow(0, 0, s).and_then(|v| v.reshape(vec![1, 1, s, hd])).map_err(fe)?;
        let o = q4.flash_attention(&k4, &v4, 1.0 / (hd as f32).sqrt(), true).map_err(fe)?;
        let o = kern::contig(&o.transpose(1, 2).map_err(fe)?)?.reshape(vec![t, nh * hd]).map_err(fe)?;
        if let Some(b) = dump_block().filter(|b| *b == bi) {
            dump(b, "attn_o", &o);
        }
        a.wo.forward(&o)
    }
}

/// С какой длины куска скан GDP идёт чанковым ядром (`MISTRAL5_CHUNKED_SCAN` —
/// свой порог, `0` — всегда последовательный).
fn chunked_scan_from() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| match std::env::var("MISTRAL5_CHUNKED_SCAN").ok().and_then(|v| v.parse::<usize>().ok()) {
        Some(0) => usize::MAX,
        Some(n) => n,
        None => 256,
    })
}

/// Отладка: свой порог top-k индексатора (`MISTRAL5_TOPK`) — сверка
/// разреженного пути на коротком промпте.
fn topk_override() -> Option<usize> {
    static V: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("MISTRAL5_TOPK").ok().and_then(|v| v.parse().ok()))
}

/// Строки BF16 таблицы эмбеддингов в RAM.
fn load_embed(w: &Mistral5Weights, cfg: &Mistral5Config) -> R<Vec<u16>> {
    let key = "model.embed_tokens.weight";
    let t = w.tensor(key, Device::Cpu, DType::F32)?;
    let v = t.flatten_all().and_then(|t| t.to_vec1::<f32>()).map_err(fe)?;
    if v.len() != cfg.vocab * cfg.hidden {
        return Err(ModelError::Load(format!("{key}: {} элементов", v.len())));
    }
    Ok(v.iter().map(|x| half::bf16::from_f32(*x).to_bits()).collect())
}

/// Сверка с эталоном: `MISTRAL5_DUMP=каталог` — потоки после каждого блока
/// в `blockNN.f32` (`[T, S, H]`), как у `reference/mistral5_ref.py`.
fn trace(b: usize, x: &Tensor) {
    let Some(dir) = std::env::var_os("MISTRAL5_DUMP") else { return };
    if let Ok(v) = x.flatten_all().and_then(|t| t.to_vec1::<f32>()) {
        let bytes: Vec<u8> = v.iter().flat_map(|f| f.to_le_bytes()).collect();
        let _ = std::fs::write(std::path::Path::new(&dir).join(format!("block{b:02}.f32")), bytes);
    }
}

/// Номер блока для дампа стадий внимания (`MISTRAL5_DUMP_ATTN`).
fn dump_block() -> Option<usize> {
    std::env::var("MISTRAL5_DUMP_ATTN").ok().and_then(|v| v.parse().ok())
}

fn dump(b: usize, name: &str, x: &Tensor) {
    let Some(dir) = std::env::var_os("MISTRAL5_DUMP") else { return };
    if let Ok(v) = x.to_dtype(DType::F32).and_then(|t| t.flatten_all()).and_then(|t| t.to_vec1::<f32>()) {
        let bytes: Vec<u8> = v.iter().flat_map(|f| f.to_le_bytes()).collect();
        let _ = std::fs::write(std::path::Path::new(&dir).join(format!("b{b:02}_{name}.f32")), bytes);
    }
}
