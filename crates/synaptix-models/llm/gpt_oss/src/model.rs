//! Модель GPT-OSS (`GptOssForCausalLM`): GQA с синками и SWA/Full, YaRN RoPE,
//! MoE 128/4 в нативном MXFP4 с zero-copy декодом (`ZcLayer`), полным CUDA-графом
//! шага декода (все 36 слоёв в одном графе) и GPU-префиллом без D2H-копий.

use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};

use synaptix_core::device::Device;
use synaptix_core::dtype::DType;
use synaptix_core::quant::ggml::GgmlType;
use synaptix_core::tensor::Tensor;
use synaptix_llm_common::ablit::AblitDirs;
use synaptix_llm_common::config::Activation;
use synaptix_llm_common::kv_head::{KvHeadBundle, TensorBlob};
use synaptix_llm_common::moe::ExpertSource;
use synaptix_llm_common::moe_zc::{ZcLayer, ZcPool, ZcSlot, ZC_GENERATION};
use synaptix_llm_common::rope_scaling;
use synaptix_llm_common::ModelError;
use synaptix_ops::norm::rms_norm::rms_norm;

use crate::config::GptOssConfig;
use crate::kern::{self, fe, R};
use crate::loader::GptOssWeights;

const ACT: DType = DType::BF16;

struct Linear {
    w: Tensor,         // [out, in] BF16 (без транспонирования — используется x.linear(&w))
    b: Option<Tensor>, // [1, out] BF16
}

impl Linear {
    fn load(w: &GptOssWeights, prefix: &str, bias: bool, dev: Device) -> R<Self> {
        let weight = w.tensor(&format!("{prefix}.weight"), dev, ACT)?;
        let b = if bias {
            let t = w.tensor(&format!("{prefix}.bias"), dev, ACT)?;
            let out = t.dims()[0];
            Some(t.reshape(vec![1, out]).map_err(fe)?)
        } else {
            None
        };
        Ok(Self { w: weight, b })
    }

    fn forward(&self, x: &Tensor) -> R<Tensor> {
        let y = x.linear(&self.w).map_err(fe)?;
        match &self.b {
            Some(b) => y.broadcast_add(b).map_err(fe),
            None => Ok(y),
        }
    }
}

struct Attn {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
    sinks: Tensor, // [NH] F32
    window: usize,
}

struct MoeLayer {
    layer_idx: usize,
    router_w: Tensor,     // [E, H] F32 (через linear)
    router_b: Tensor,     // [E] F32
    gate_up_bias: Tensor, // [E, 2*I] BF16 (раскладка [gate | up])
    down_bias: Tensor,
    zc: Arc<ZcSlot>,
    counts: Mutex<Vec<f32>>,
}

struct Layer {
    input_norm: Tensor, // [H] BF16
    post_norm: Tensor,  // [H] BF16
    attn: Attn,
    moe: MoeLayer,
}

/// Обёртка `CudaGraph` для хранения в `ModelCache` (`Send + Sync`, доступ только через `&mut`).
struct GraphHandle(Arc<cudarc::driver::CudaGraph>);
unsafe impl Send for GraphHandle {}
unsafe impl Sync for GraphHandle {}

struct DecodeGraph {
    graph: GraphHandle,
    tok_buf: Tensor,    // [1] U32
    pos_buf: Tensor,    // [1] I32
    logits_buf: Tensor, // [1, V] F32
    stamp: (u64, usize, u64),
}

pub struct LayerCache {
    pub k: Tensor, // [CAP, NKV, 64] BF16
    pub v: Tensor, // [CAP, NKV, 64] BF16
    pub cap: usize,
}

const DECODE_SPLIT_K: usize = 32;

pub struct ModelCache {
    pub layers: Vec<LayerCache>,
    pub max_seq: usize,
    pub ids: Vec<u32>,
    split_m: Tensor, // [NH, DECODE_SPLIT_K] F32
    split_l: Tensor, // [NH, DECODE_SPLIT_K] F32
    split_o: Tensor, // [NH, DECODE_SPLIT_K, 64] F32
    decode_graph: Option<DecodeGraph>,
    warm_steps: u32,
    graph_failed: bool,
    pub graph_launches: u64,
}

impl ModelCache {
    pub fn new(cfg: &GptOssConfig, max_seq: usize, prefill_chunk: usize, dev: Device) -> R<Self> {
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let cap = if cfg.is_sliding(l) {
                (cfg.sliding_window + prefill_chunk).min(max_seq)
            } else {
                max_seq
            };
            let k = kern::zeros(vec![cap, cfg.num_key_value_heads, cfg.head_dim], ACT, dev)?;
            let v = kern::zeros(vec![cap, cfg.num_key_value_heads, cfg.head_dim], ACT, dev)?;
            layers.push(LayerCache { k, v, cap });
        }
        let split_m = kern::zeros(vec![cfg.num_attention_heads, DECODE_SPLIT_K], DType::F32, dev)?;
        let split_l = kern::zeros(vec![cfg.num_attention_heads, DECODE_SPLIT_K], DType::F32, dev)?;
        let split_o = kern::zeros(vec![cfg.num_attention_heads, DECODE_SPLIT_K, cfg.head_dim], DType::F32, dev)?;
        Ok(Self {
            layers,
            max_seq,
            ids: Vec::new(),
            split_m,
            split_l,
            split_o,
            decode_graph: None,
            warm_steps: 0,
            graph_failed: false,
            graph_launches: 0,
        })
    }

    pub fn seq_len(&self) -> usize {
        self.ids.len()
    }

    pub fn truncate(&mut self, len: usize) {
        self.ids.truncate(len);
    }

    pub fn export_kv_head(&self, at: Option<usize>) -> R<Option<KvHeadBundle>> {
        let len = at.filter(|&a| a > 0 && a <= self.ids.len()).unwrap_or(self.ids.len());
        if len == 0 {
            return Ok(None);
        }
        // Если скользящее окно уже перезаписало хвост после `len` — экспорт невозможен
        let extra = self.ids.len().saturating_sub(len);
        for lc in &self.layers {
            if lc.cap < self.max_seq && extra >= lc.cap {
                return Ok(None);
            }
        }
        let mut tensors = Vec::with_capacity(self.layers.len() * 2);
        for (l, lc) in self.layers.iter().enumerate() {
            let rows = len.min(lc.cap);
            let ks = lc.k.narrow(0, 0, rows).map_err(fe)?.contiguous().map_err(fe)?;
            let vs = lc.v.narrow(0, 0, rows).map_err(fe)?.contiguous().map_err(fe)?;
            tensors.push(TensorBlob::from_tensor(format!("kv.{l}.k"), &ks)?);
            tensors.push(TensorBlob::from_tensor(format!("kv.{l}.v"), &vs)?);
        }
        Ok(Some(KvHeadBundle::new("gpt_oss", self.ids[..len].to_vec(), tensors)))
    }

    pub fn import_kv_head(&mut self, head: &KvHeadBundle) -> R<()> {
        if head.arch != "gpt_oss" {
            return Err(ModelError::Forward(format!("gpt_oss import_kv_head: чужая архитектура {}", head.arch)));
        }
        let len = head.ids.len();
        if len > self.max_seq {
            return Err(ModelError::Forward(format!("gpt_oss import_kv_head: длина {len} > max_seq {}", self.max_seq)));
        }
        let dev = self.split_m.device();
        for (l, lc) in self.layers.iter_mut().enumerate() {
            let kb = head.tensor(&format!("kv.{l}.k")).ok_or_else(|| ModelError::Forward(format!("нет kv.{l}.k")))?;
            let vb = head.tensor(&format!("kv.{l}.v")).ok_or_else(|| ModelError::Forward(format!("нет kv.{l}.v")))?;
            let rows = len.min(lc.cap);
            if kb.shape.first().copied() != Some(rows) || vb.shape != kb.shape || kb.shape[1..] != lc.k.dims()[1..] {
                return Err(ModelError::Forward(format!("gpt_oss import_kv_head: форма слоя {l}")));
            }
            if rows > 0 {
                let kt = kb.to_tensor(dev)?;
                let vt = vb.to_tensor(dev)?;
                let bytes = kt.numel() * ACT.bytes_for_numel(1);
                if let Device::Cuda(ord) = dev {
                    let ds = synaptix_core::device::cuda::default_stream(ord).map_err(fe)?;
                    let (dk, _) = lc.k.cuda_region().map_err(fe)?;
                    let (sk, _) = kt.cuda_region().map_err(fe)?;
                    synaptix_core::device::cuda::dtod_into_region(&ds, dk, sk, bytes).map_err(fe)?;
                    let (dv, _) = lc.v.cuda_region().map_err(fe)?;
                    let (sv, _) = vt.cuda_region().map_err(fe)?;
                    synaptix_core::device::cuda::dtod_into_region(&ds, dv, sv, bytes).map_err(fe)?;
                } else {
                    let tail = lc.cap - rows;
                    if tail > 0 {
                        let mut psh = lc.k.dims().to_vec();
                        psh[0] = tail;
                        let pad = kern::zeros(psh, ACT, dev)?;
                        lc.k = Tensor::cat(&[&kt, &pad], 0).map_err(fe)?;
                        lc.v = Tensor::cat(&[&vt, &pad], 0).map_err(fe)?;
                    } else {
                        lc.k = kt;
                        lc.v = vt;
                    }
                }
            }
        }
        self.ids = head.ids.clone();
        self.decode_graph = None;
        self.warm_steps = 0;
        Ok(())
    }

    pub fn has_decode_graph(&self) -> bool {
        self.decode_graph.is_some()
    }

    pub fn device_bytes(&self) -> usize {
        self.layers
            .iter()
            .map(|c| (c.k.numel() + c.v.numel()) * ACT.bytes_for_numel(1))
            .sum()
    }

    pub fn move_to(&mut self, dev: Device) -> R<Device> {
        self.decode_graph = None;
        self.warm_steps = 0;
        self.graph_failed = false;
        let prev = self.layers.first().map(|c| c.k.device()).unwrap_or(Device::Cpu);
        for c in &mut self.layers {
            c.k = c.k.to_device(dev).map_err(fe)?;
            c.v = c.v.to_device(dev).map_err(fe)?;
        }
        self.split_m = self.split_m.to_device(dev).map_err(fe)?;
        self.split_l = self.split_l.to_device(dev).map_err(fe)?;
        self.split_o = self.split_o.to_device(dev).map_err(fe)?;
        Ok(prev)
    }
}

fn copy_d2d(dst: &Tensor, src: &Tensor) -> R<()> {
    let src_c = kern::contig(src)?;
    let (d, dl) = dst.cuda_region().map_err(fe)?;
    let (s, sl) = src_c.cuda_region().map_err(fe)?;
    if dl != sl {
        return Err(ModelError::Shape(format!("copy_d2d: {dl} != {sl}")));
    }
    if d == s {
        return Ok(());
    }
    let Device::Cuda(ord) = dst.device() else {
        return Err(ModelError::Forward("copy_d2d: не CUDA".into()));
    };
    let ds = synaptix_core::device::cuda::default_stream(ord).map_err(fe)?;
    synaptix_core::device::cuda::dtod_into_region(&ds, d, s, dl).map_err(fe)
}

fn upload_u32_fixed(dst: &Tensor, val: u32) -> R<()> {
    let tmp = Tensor::from_slice(&[val], &[1], dst.device()).map_err(fe)?;
    copy_d2d(dst, &tmp)
}

fn upload_i32_fixed(dst: &Tensor, val: i32) -> R<()> {
    let tmp = Tensor::from_slice(&[val], &[1], dst.device()).map_err(fe)?;
    copy_d2d(dst, &tmp)
}

pub struct GptOssModel {
    pub config: GptOssConfig,
    pub device: Device,
    embed: Tensor,     // [V, H] BF16
    layers: Vec<Layer>,
    norm: Tensor,      // [H] BF16
    lm_head: Tensor,   // [V, H] BF16
    cos_table: Tensor, // [max_pos, 32] F32
    sin_table: Tensor, // [max_pos, 32] F32
    rep_ids_1: Tensor, // [K] U32 = [0, 0, ..., 0] (для decode без аллокации)
    expert_source: Arc<dyn ExpertSource>,
    zc_pool: Option<Arc<ZcPool>>,
    ablit: Mutex<Option<Arc<AblitDirs>>>,
}

impl GptOssModel {
    pub fn load(
        w: &GptOssWeights,
        device: Device,
        max_seq: usize,
        expert_source: Arc<dyn ExpertSource>,
        zc_pool: Option<Arc<ZcPool>>,
    ) -> R<Self> {
        let cfg = w.config.clone();
        let embed = w.tensor("model.embed_tokens.weight", device, ACT)?;
        let norm = w.tensor("model.norm.weight", device, ACT)?;
        let lm_head = if cfg.tie_word_embeddings {
            embed.clone()
        } else {
            w.tensor("lm_head.weight", device, ACT)?
        };

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let p = format!("model.layers.{l}");
            let input_norm = w.tensor(&format!("{p}.input_layernorm.weight"), device, ACT)?;
            let post_norm = w.tensor(&format!("{p}.post_attention_layernorm.weight"), device, ACT)?;
            let ap = format!("{p}.self_attn");
            let attn = Attn {
                q_proj: Linear::load(w, &format!("{ap}.q_proj"), cfg.attention_bias, device)?,
                k_proj: Linear::load(w, &format!("{ap}.k_proj"), cfg.attention_bias, device)?,
                v_proj: Linear::load(w, &format!("{ap}.v_proj"), cfg.attention_bias, device)?,
                o_proj: Linear::load(w, &format!("{ap}.o_proj"), cfg.attention_bias, device)?,
                sinks: w.tensor(&format!("{ap}.sinks"), device, DType::F32)?,
                window: cfg.window_for(l),
            };
            let mp = format!("{p}.mlp");
            let router_w = w.tensor(&format!("{mp}.router.weight"), device, DType::F32)?;
            let router_b = w.tensor(&format!("{mp}.router.bias"), device, DType::F32)?;
            let gate_up_bias = w.tensor(&format!("{mp}.experts.gate_up_proj_bias"), device, ACT)?;
            let down_bias = w.tensor(&format!("{mp}.experts.down_proj_bias"), device, ACT)?;
            layers.push(Layer {
                input_norm,
                post_norm,
                attn,
                moe: MoeLayer {
                    layer_idx: l,
                    router_w,
                    router_b,
                    gate_up_bias,
                    down_bias,
                    zc: zc_pool.as_ref().map(|p| p.register_slot()).unwrap_or_else(ZcSlot::new),
                    counts: Mutex::new(vec![0.0f32; cfg.num_local_experts]),
                },
            });
        }

        // Таблицы YaRN RoPE [max_pos, head_dim/2] F32 (с учётом attention_factor).
        let rope_len = max_seq.max(1);
        let scaled = rope_scaling::resolve(
            cfg.rope_scaling.as_ref(),
            cfg.rope_theta as f32,
            cfg.head_dim,
            cfg.max_position_embeddings,
        );
        let half = cfg.head_dim / 2;
        let freqs: Vec<f32> = match scaled.freqs {
            Some(f) => f,
            None => (0..half)
                .map(|i| 1.0f32 / (cfg.rope_theta as f32).powf(2.0 * i as f32 / cfg.head_dim as f32))
                .collect(),
        };
        let af = scaled.attn_factor;
        let mut cos_v = Vec::with_capacity(rope_len * half);
        let mut sin_v = Vec::with_capacity(rope_len * half);
        for pos in 0..rope_len {
            let p = pos as f32;
            for &f in &freqs {
                let ang = p * f;
                cos_v.push(ang.cos() * af);
                sin_v.push(ang.sin() * af);
            }
        }
        let cos_table = Tensor::from_slice(&cos_v, &[rope_len, half], device).map_err(fe)?;
        let sin_table = Tensor::from_slice(&sin_v, &[rope_len, half], device).map_err(fe)?;
        let rep_ids_1 = Tensor::from_slice(&vec![0u32; cfg.num_experts_per_tok], &[cfg.num_experts_per_tok], device).map_err(fe)?;

        Ok(Self {
            config: cfg,
            device,
            embed,
            layers,
            norm,
            lm_head,
            cos_table,
            sin_table,
            rep_ids_1,
            expert_source,
            zc_pool,
            ablit: Mutex::new(None),
        })
    }

    pub fn set_ablit(&self, dirs: Option<Arc<AblitDirs>>) {
        *self.ablit.lock().unwrap_or_else(|e| e.into_inner()) = dirs;
    }

    pub fn drop_zc_layers(&self) {
        for l in &self.layers {
            l.moe.zc.release();
        }
    }

    pub fn zc_active_layers(&self) -> usize {
        self.layers
            .iter()
            .filter(|l| l.moe.zc.layer.lock().unwrap_or_else(|e| e.into_inner()).is_some())
            .count()
    }

    fn ensure_zc(&self, moe: &MoeLayer) -> R<bool> {
        let Some(pool) = &self.zc_pool else { return Ok(false) };
        let mut guard = moe.zc.layer.lock().unwrap_or_else(|e| e.into_inner());
        if guard.is_some() {
            return Ok(true);
        }
        let e_n = self.config.num_local_experts;
        let mut blobs = Vec::with_capacity(e_n);
        for e in 0..e_n {
            let Some(b) = self.expert_source.blob_addrs4(moe.layer_idx, e) else {
                return Ok(false);
            };
            blobs.push(b);
        }
        let counts = moe.counts.lock().unwrap_or_else(|e| e.into_inner());
        let has_seed = counts.iter().any(|&c| c > 0.0);
        let seed = if has_seed { Some(counts.as_slice()) } else { None };
        let built = ZcLayer::build_from_blobs(
            &blobs,
            DType::Ggml(GgmlType::Mxfp4),
            (2 * self.config.intermediate_size, self.config.hidden_size),
            (self.config.hidden_size, self.config.intermediate_size),
            pool,
            seed,
        )?;
        match built {
            Some(l) => {
                moe.zc.store_layer(&mut guard, l);
                Ok(true)
            }
            None => Ok(false),
        }
    }

    /// Прогон последовательности токенов `ids` начиная с позиции `p0`.
    /// Для `ids.len() == 1` на CUDA при готовых слоях zero-copy использует
    /// полный CUDA-граф всех 36 слоёв.
    pub fn forward(&self, ids: &[u32], p0: usize, cache: &mut ModelCache, all_logits: bool) -> R<Tensor> {
        let t = ids.len();
        if t == 0 {
            return Err(ModelError::Forward("gpt_oss: пустой вход".into()));
        }
        if p0 + t > cache.max_seq {
            return Err(ModelError::Forward(format!("gpt_oss: контекст {} > ёмкости {}", p0 + t, cache.max_seq)));
        }

        // Быстрый путь: один токен декода → полный CUDA-граф всех 36 слоёв.
        if t == 1 && !all_logits {
            if let Device::Cuda(ord) = self.device {
                if let Some(logits) = self.try_decode_graph(ord, ids[0], p0, cache)? {
                    cache.ids.truncate(p0);
                    cache.ids.push(ids[0]);
                    return Ok(logits);
                }
            }
        }

        let dev = self.device;
        let ids_t = Tensor::from_slice(ids, &[t], dev).map_err(fe)?;
        let pos_v: Vec<i32> = (p0..p0 + t).map(|p| p as i32).collect();
        let pos_t = Tensor::from_slice(&pos_v, &[t], dev).map_err(fe)?;
        let logits = self.forward_core(&ids_t, &pos_t, t, cache, all_logits)?;

        cache.ids.truncate(p0);
        cache.ids.extend_from_slice(ids);
        Ok(logits)
    }

    fn try_decode_graph(&self, ord: usize, tok_id: u32, p0: usize, cache: &mut ModelCache) -> R<Option<Tensor>> {
        if cache.graph_failed {
            return Ok(None);
        }
        // Все 36 слоёв должны быть на zero-copy, иначе внутри шага есть D2H-синхронизация.
        if self.zc_active_layers() != self.layers.len() {
            return Ok(None);
        }
        let ablit_ptr = self
            .ablit
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map(|a| Arc::as_ptr(a) as usize)
            .unwrap_or(0);
        let kv0 = cache.layers.first().and_then(|c| c.k.device_address()).unwrap_or(0);
        let stamp = (ZC_GENERATION.load(Ordering::Acquire), ablit_ptr, kv0);

        if let Some(dg) = &cache.decode_graph {
            if dg.stamp == stamp {
                upload_u32_fixed(&dg.tok_buf, tok_id)?;
                upload_i32_fixed(&dg.pos_buf, p0 as i32)?;
                dg.graph.0.launch().map_err(|e| ModelError::Forward(format!("gpt_oss graph launch: {e:?}")))?;
                cache.graph_launches += 1;
                return Ok(Some(dg.logits_buf.clone()));
            }
            cache.decode_graph = None;
            cache.warm_steps = 0;
        }

        // Один прогревочный шаг на готовых слоях zero-copy перед захватом графа.
        if cache.warm_steps < 1 {
            cache.warm_steps += 1;
            return Ok(None);
        }

        let dev = self.device;
        let tok_buf = Tensor::from_slice(&[tok_id], &[1], dev).map_err(fe)?;
        let pos_buf = Tensor::from_slice(&[p0 as i32], &[1], dev).map_err(fe)?;
        let logits_buf = kern::empty(vec![1, self.config.vocab_size], DType::F32, dev)?;

        let stream = synaptix_core::device::cuda::default_stream(ord).map_err(fe)?;
        let mut cap = synaptix_infer::graph_capture::GraphCapturer::new(0);
        let mut cap_err: Option<ModelError> = None;
        let res = cap.capture_with(&stream, |_| {
            let out = self.forward_core(&tok_buf, &pos_buf, 1, cache, false).and_then(|lg| copy_d2d(&logits_buf, &lg));
            if let Err(e) = out {
                let msg = e.to_string();
                cap_err = Some(e);
                return Err(synaptix_infer::InferError::Other(msg));
            }
            Ok(())
        });

        match (res, cap_err) {
            (Ok(g), None) => {
                // Захват не исполняет ядра — запускаем граф для текущего токена.
                g.launch().map_err(|e| ModelError::Forward(format!("gpt_oss graph launch: {e:?}")))?;
                cache.graph_launches += 1;
                cache.decode_graph = Some(DecodeGraph {
                    graph: GraphHandle(g),
                    tok_buf,
                    pos_buf,
                    logits_buf: logits_buf.clone(),
                    stamp,
                });
                Ok(Some(logits_buf))
            }
            (Err(e), _) => {
                eprintln!("[gpt_oss] захват CUDA-графа не удался ({e}) — работаю без графа");
                cache.graph_failed = true;
                Ok(None)
            }
            (_, Some(e)) => {
                eprintln!("[gpt_oss] захват CUDA-графа не удался ({e}) — работаю без графа");
                cache.graph_failed = true;
                Ok(None)
            }
        }
    }

    fn forward_core(&self, ids_t: &Tensor, pos_t: &Tensor, t: usize, cache: &ModelCache, all_logits: bool) -> R<Tensor> {
        let mut x = kern::gather_u16(&self.embed, ids_t)?; // [T, H] BF16 (graph-safe, без D2H)
        let scale = 1.0f32 / (self.config.head_dim as f32).sqrt();
        let nh = self.config.num_attention_heads;
        let nkv = self.config.num_key_value_heads;
        let hd = self.config.head_dim;
        let ablit = self.ablit.lock().unwrap_or_else(|e| e.into_inner()).clone();

        for (l, layer) in self.layers.iter().enumerate() {
            // 1. Attention block (без транспонирования весов и без лишних копий RoPE!)
            let hn = rms_norm(&x, &layer.input_norm, self.config.rms_norm_eps).map_err(fe)?;
            let q = layer.attn.q_proj.forward(&hn)?;
            let k = layer.attn.k_proj.forward(&hn)?;
            let v = layer.attn.v_proj.forward(&hn)?;

            let q_tnh = q.reshape(vec![t, nh, hd]).map_err(fe)?;
            let k_tnh = k.reshape(vec![t, nkv, hd]).map_err(fe)?;
            let v_tnh = v.reshape(vec![t, nkv, hd]).map_err(fe)?;

            kern::rope_pos(&q_tnh, &self.cos_table, &self.sin_table, pos_t)?;
            kern::rope_pos(&k_tnh, &self.cos_table, &self.sin_table, pos_t)?;

            let lc = &cache.layers[l];
            kern::kv_put(&k_tnh, &v_tnh, &lc.k, &lc.v, pos_t)?;
            let attn_out = if t == 1 && layer.attn.window == 0 && nh / nkv <= 8 {
                kern::gqa_decode_splitk(
                    &q_tnh,
                    &lc.k,
                    &lc.v,
                    &layer.attn.sinks,
                    pos_t,
                    &cache.split_m,
                    &cache.split_l,
                    &cache.split_o,
                    nh,
                    nkv,
                    scale,
                )?
            } else {
                kern::gqa_attn(&q_tnh, &lc.k, &lc.v, &layer.attn.sinks, pos_t, nh, nkv, layer.attn.window, scale)?
            };
            let attn_flat = attn_out.reshape(vec![t, nh * hd]).map_err(fe)?;
            let o = layer.attn.o_proj.forward(&attn_flat)?;
            x = x.add(&o).map_err(fe)?;

            // 2. MoE block
            let hn2 = rms_norm(&x, &layer.post_norm, self.config.rms_norm_eps).map_err(fe)?;
            let moe_out = self.forward_moe(&layer.moe, &hn2)?;
            x = x.add(&moe_out).map_err(fe)?;

            if let Some(ab) = &ablit {
                x = ab.apply(l, x, 1.0)?;
            }
            if t > 1 {
                let n_layers = self.layers.len().max(1);
                synaptix_llm_common::prefill_progress::add(t * (l + 1) / n_layers - t * l / n_layers);
            }
        }

        let h_out = if all_logits || t == 1 {
            x
        } else {
            x.narrow(0, t - 1, 1).map_err(fe)?.contiguous().map_err(fe)?
        };
        let h_norm = rms_norm(&h_out, &self.norm, self.config.rms_norm_eps).map_err(fe)?;
        let logits = h_norm.linear(&self.lm_head).map_err(fe)?;
        kern::to(&logits, DType::F32)
    }

    fn forward_moe(&self, moe: &MoeLayer, hn: &Tensor) -> R<Tensor> {
        let t = hn.dims()[0];
        let h = self.config.hidden_size;
        let k = self.config.num_experts_per_tok;

        // Роутер в F32 без транспонирования веса: x @ W^T + b -> top-k -> softmax
        let hn_f32 = kern::to(hn, DType::F32)?;
        let logits = hn_f32.linear(&moe.router_w).map_err(fe)?;
        let (idx_gpu, w_gpu) = kern::router_topk(&logits, &moe.router_b, k)?;

        if t <= 4 && self.ensure_zc(moe)? {
            let pool = self.zc_pool.as_ref().unwrap();
            let guard = moe.zc.layer.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(zc) = guard.as_ref() {
                let (gu_t, dn_t, iota) = zc.stage(pool, &idx_gpu)?;
                let x_f16 = kern::to(hn, DType::F16)?;
                let x_rows = if t == 1 {
                    kern::gather_u16(&x_f16, &self.rep_ids_1)?
                } else {
                    let rep_ids: Vec<u32> = (0..t as u32).flat_map(|i| std::iter::repeat_n(i, k)).collect();
                    let rep_t = Tensor::from_slice(&rep_ids, &[t * k], self.device).map_err(fe)?;
                    kern::gather_u16(&x_f16, &rep_t)?
                };
                let gu = gu_t.gemv_indexed_dense(&iota, &x_rows, true).map_err(fe)?;
                let act = kern::bias_swiglu_oai(
                    &gu,
                    &moe.gate_up_bias,
                    &idx_gpu,
                    Activation::SWIGLU_OAI_ALPHA,
                    self.config.swiglu_limit,
                )?;
                let dn = dn_t.gemv_indexed_dense(&iota, &act, true).map_err(fe)?;
                return kern::down_bias_weighted_sum(&dn, &moe.down_bias, &idx_gpu, &w_gpu, t, k);
            }
        }

        // Групповой префилл на GPU (без D2H-копий весов/активаций!):
        let idx_host: Vec<u32> = idx_gpu.to_vec1::<u32>().map_err(fe)?;
        let w_host: Vec<f32> = w_gpu.to_vec1::<f32>().map_err(fe)?;
        let e_n = self.config.num_local_experts;
        let mut buckets: Vec<Vec<(usize, f32)>> = vec![Vec::new(); e_n];
        {
            let mut counts = moe.counts.lock().unwrap_or_else(|e| e.into_inner());
            for tok in 0..t {
                for s in 0..k {
                    let e = idx_host[tok * k + s] as usize;
                    let w = w_host[tok * k + s];
                    buckets[e].push((tok, w));
                    counts[e] += 1.0;
                }
            }
        }

        let dev = self.device;
        let acc = kern::zeros(vec![t, h], DType::F32, dev)?;

        for (e, pairs) in buckets.iter().enumerate() {
            if pairs.is_empty() {
                continue;
            }
            let n = pairs.len();
            let tok_ids: Vec<u32> = pairs.iter().map(|&(tok, _)| tok as u32).collect();
            let wts: Vec<f32> = pairs.iter().map(|&(_, w)| w).collect();
            let tok_t = Tensor::from_slice(&tok_ids, &[n], dev).map_err(fe)?;
            let x_e = hn.index_select(0, &tok_t).map_err(fe)?; // [n, H] BF16

            let (gu_w, dn_w) = self.expert_source.fetch(moe.layer_idx, e, dev)?;

            let gu = gu_w.forward(&x_e).map_err(fe)?;
            let gu_bf = kern::to(&gu, ACT)?;
            let e_ids = Tensor::from_slice(&vec![e as u32; n], &[n], dev).map_err(fe)?;
            let act = kern::bias_swiglu_oai(
                &gu_bf,
                &moe.gate_up_bias,
                &e_ids,
                Activation::SWIGLU_OAI_ALPHA,
                self.config.swiglu_limit,
            )?;
            let dn = dn_w.forward(&act).map_err(fe)?;
            let dn_f32 = kern::to(&dn, DType::F32)?;
            let db = moe.down_bias.narrow(0, e, 1).map_err(fe)?;
            let db_f32 = kern::to(&db, DType::F32)?;
            let dn_b = dn_f32.broadcast_add(&db_f32).map_err(fe)?;
            let w_t = Tensor::from_slice(&wts, &[n, 1], dev).map_err(fe)?;
            let weighted = dn_b.broadcast_mul(&w_t).map_err(fe)?; // [n, H] F32
            kern::scatter_add(&acc, &weighted, &tok_t)?;
        }
        kern::to(&acc, ACT)
    }
}
