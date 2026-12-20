mod config;
mod conv;
mod selector;

pub use config::{DFlashConfig, DFLASH_COMPONENT, DFLASH_PREFIX};

use conv::BlockConv;
use selector::Selector;
use synaptix_core::device::Device;
use synaptix_core::dtype::DType;
use synaptix_core::error::SynaptixError;
use synaptix_core::tensor::Tensor;
use synaptix_llm_common::generate::argmax_rows_gpu;
use synaptix_llm_common::model::{DecoderModel, ModelError};
use synaptix_llm_common::weights::{QLinear, WeightSource};
use synaptix_ops::attention::softmax::scaled_dot_attention;
use synaptix_ops::norm::rms_norm::rms_norm;
use synaptix_ops::pos::rope::{apply_rope_range, RopeLayout};
use synaptix_ops::pos::rope_cache::RopeCache;

const RING_SLACK: usize = 2048;

struct Layer {
    input_norm: Tensor,
    post_attn_norm: Tensor,
    q_proj: QLinear,
    k_proj: QLinear,
    v_proj: QLinear,
    o_proj: QLinear,
    q_norm: Tensor,
    k_norm: Tensor,
    gate_proj: QLinear,
    up_proj: QLinear,
    down_proj: QLinear,
    attn_conv: Option<BlockConv>,
    mlp_conv: Option<BlockConv>,
}

pub struct DFlashCache {
    k: Vec<Tensor>,
    v: Vec<Tensor>,
    len: usize,
    start: usize,
    cap: usize,
}

impl DFlashCache {
    pub fn reset(&mut self) {
        self.len = 0;
        self.start = 0;
    }

    pub fn skip_to(&mut self, pos: usize) {
        self.start = pos;
        self.len = 0;
    }

    pub fn truncate_to(&mut self, pos: usize) -> bool {
        if pos < self.start || pos > self.start + self.len {
            return false;
        }
        self.len = pos - self.start;
        true
    }

    pub fn context_len(&self) -> usize {
        self.len
    }

    pub fn context_start(&self) -> usize {
        self.start
    }

    pub fn park_to_host(&mut self) -> Result<usize, ModelError> {
        let mut moved = 0;
        for t in self.k.iter_mut().chain(self.v.iter_mut()) {
            if t.device() == Device::Cpu {
                continue;
            }
            moved += t.dtype().bytes_for_numel(t.numel());
            *t = t
                .to_device(Device::Cpu)
                .map_err(|e| ModelError::Forward(e.to_string()))?;
        }
        Ok(moved)
    }

    pub fn unpark_to(&mut self, device: Device) -> Result<usize, ModelError> {
        let mut moved = 0;
        for t in self.k.iter_mut().chain(self.v.iter_mut()) {
            if t.device() == device {
                continue;
            }
            moved += t.dtype().bytes_for_numel(t.numel());
            *t = t
                .to_device(device)
                .map_err(|e| ModelError::Forward(e.to_string()))?;
        }
        Ok(moved)
    }

    pub fn device_bytes(&self) -> usize {
        self.k
            .iter()
            .chain(self.v.iter())
            .filter(|t| t.device() != Device::Cpu)
            .map(|t| t.dtype().bytes_for_numel(t.numel()))
            .sum()
    }
}

pub struct DFlashModule {
    pub config: DFlashConfig,
    layers: Vec<Layer>,
    selector: Option<Selector>,
    enc_fc: QLinear,
    enc_norm: Tensor,
    final_norm: Tensor,
    rope: RopeCache,
    device: Device,
    compute: DType,
}

pub struct BundleDFlashWeights {
    loader: synaptix_io::weights::syn_bundle::SynBundleLoader,
}

impl BundleDFlashWeights {
    pub fn open(path: impl AsRef<std::path::Path>, device: Device) -> Result<Self, ModelError> {
        let loader = synaptix_io::weights::syn_bundle::SynBundleLoader::open(path)
            .map_err(|e| ModelError::Load(e.to_string()))?
            .with_component(DFLASH_COMPONENT)
            .with_device(device);
        Ok(Self { loader })
    }
}

impl WeightSource for BundleDFlashWeights {
    fn tensor(&self, key: &str, device: Device, dtype: DType) -> Result<Tensor, ModelError> {
        use synaptix_io::weights::WeightLoader;
        self.loader
            .load_to(key, device, dtype)
            .map_err(|e| ModelError::Load(format!("dflash {key}: {e}")))
    }

    fn contains(&self, key: &str) -> bool {
        use synaptix_io::weights::WeightLoader;
        self.loader.names().iter().any(|n| *n == key)
    }

    fn quant(
        &self,
        key: &str,
        device: Device,
    ) -> Option<Result<synaptix_core::tensor::quant::QuantWeight, ModelError>> {
        self.loader.load_quant(key, device).map(|r| {
            r.map(|w| if w.has_global() { w.with_a16(true) } else { w })
                .map_err(|e| ModelError::Load(format!("dflash {key}: {e}")))
        })
    }
}

fn fc_names(weights: &dyn WeightSource) -> Option<(String, String)> {
    let v1 = (
        format!("{DFLASH_PREFIX}.encoder.fc.weight"),
        format!("{DFLASH_PREFIX}.encoder.output_norm_enc.weight"),
    );
    let v2 = (
        format!("{DFLASH_PREFIX}.fc.weight"),
        format!("{DFLASH_PREFIX}.hidden_norm.weight"),
    );
    [v1, v2].into_iter().find(|(fc, _)| weights.contains(fc))
}

pub fn present(weights: &dyn WeightSource) -> bool {
    fc_names(weights).is_some()
        && weights.contains(&format!("{DFLASH_PREFIX}.layers.0.self_attn.q_proj.weight"))
        && weights.contains(&format!("{DFLASH_PREFIX}.norm.weight"))
}

impl DFlashModule {
    #[allow(clippy::too_many_arguments)]
    pub fn build(
        config: DFlashConfig,
        weights: &dyn WeightSource,
        device: Device,
        compute: DType,
        attn_w: DType,
        mlp_w: DType,
    ) -> Result<Self, ModelError> {
        Self::build_with_rope(config, weights, device, compute, attn_w, mlp_w, None)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn build_with_rope(
        config: DFlashConfig,
        weights: &dyn WeightSource,
        device: Device,
        compute: DType,
        attn_w: DType,
        mlp_w: DType,
        shared_rope: Option<RopeCache>,
    ) -> Result<Self, ModelError> {
        let qlin = |key: &str, wq: DType| -> Result<QLinear, ModelError> {
            if let Some(q) = weights.quant(key, device) {
                return Ok(QLinear::Quant(q?));
            }
            let quantized = wq.is_quantized() && matches!(device, Device::Cuda(_));
            let load_dt = if quantized { DType::F16 } else { compute };
            let w = weights.tensor(key, device, load_dt)?;
            QLinear::build(w, if quantized { wq } else { compute }, compute)
        };
        let norm = |key: &str| -> Result<Tensor, ModelError> {
            weights.tensor(key, device, compute)
        };

        let conv = |p: &str| -> Result<Option<BlockConv>, ModelError> {
            if config.conv_taps == 0 {
                return Ok(None);
            }
            let groups = config.hidden_size / config.conv_group;
            Ok(Some(BlockConv {
                base: weights.tensor(&format!("{p}.base_kernel"), device, compute)?,
                proj: qlin(&format!("{p}.kernel_projection.weight"), compute)?,
                taps: config.conv_taps,
                groups,
                group: config.conv_group,
            }))
        };
        let (fc_key, fc_norm_key) = fc_names(weights)
            .ok_or_else(|| ModelError::Load("dflash: нет проекции контекста".into()))?;
        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for i in 0..config.num_hidden_layers {
            let p = format!("{DFLASH_PREFIX}.layers.{i}");
            layers.push(Layer {
                input_norm: norm(&format!("{p}.input_layernorm.weight"))?,
                post_attn_norm: norm(&format!("{p}.post_attention_layernorm.weight"))?,
                q_proj: qlin(&format!("{p}.self_attn.q_proj.weight"), attn_w)?,
                k_proj: qlin(&format!("{p}.self_attn.k_proj.weight"), attn_w)?,
                v_proj: qlin(&format!("{p}.self_attn.v_proj.weight"), attn_w)?,
                o_proj: qlin(&format!("{p}.self_attn.o_proj.weight"), attn_w)?,
                q_norm: norm(&format!("{p}.self_attn.q_norm.weight"))?,
                k_norm: norm(&format!("{p}.self_attn.k_norm.weight"))?,
                gate_proj: qlin(&format!("{p}.mlp.gate_proj.weight"), mlp_w)?,
                up_proj: qlin(&format!("{p}.mlp.up_proj.weight"), mlp_w)?,
                down_proj: qlin(&format!("{p}.mlp.down_proj.weight"), mlp_w)?,
                attn_conv: conv(&format!("{p}.attention_conv"))?,
                mlp_conv: conv(&format!("{p}.mlp_conv"))?,
            });
        }
        let selector = if config.selector_rank > 0 {
            let table = |key: &str| -> Result<Vec<u16>, ModelError> {
                let t = weights.tensor(key, Device::Cpu, DType::BF16)?;
                let v = t
                    .flatten_all()
                    .and_then(|t| t.to_dtype(DType::F32))
                    .and_then(|t| t.to_vec1::<f32>())
                    .map_err(|e| ModelError::Load(e.to_string()))?;
                Ok(v.into_iter().map(|x| (x.to_bits() >> 16) as u16).collect())
            };
            Some(Selector {
                pred: table(&format!("{DFLASH_PREFIX}.candidate_selector.predecessor_codebook"))?,
                succ: table(&format!("{DFLASH_PREFIX}.candidate_selector.successor_codebook"))?,
                proj: qlin(
                    &format!("{DFLASH_PREFIX}.candidate_selector.hidden_projection.weight"),
                    compute,
                )?,
                rank: config.selector_rank,
                top_k: config.selector_top_k,
            })
        } else {
            None
        };

        let rope_cap = config.max_position_embeddings;
        let rope = match shared_rope {
            Some(r)
                if r.head_dim() == config.head_dim
                    && (r.theta_base() - config.rope_theta).abs() < 1e-3
                    && r.max_seq() >= rope_cap =>
            {
                r
            }
            _ => RopeCache::new(config.head_dim, rope_cap, config.rope_theta, device)
                .map_err(|e| ModelError::Build(format!("dflash rope: {e}")))?,
        };

        Ok(Self {
            enc_fc: qlin(&fc_key, attn_w)?,
            enc_norm: norm(&fc_norm_key)?,
            selector,
            final_norm: norm(&format!("{DFLASH_PREFIX}.norm.weight"))?,
            config,
            layers,
            rope,
            device,
            compute,
        })
    }

    pub fn make_cache(&self) -> Result<DFlashCache, ModelError> {
        let c = &self.config;
        let cap = c.sliding_window + RING_SLACK + c.block_size;
        let nkv = c.num_key_value_heads;
        let hd = c.head_dim;
        let mut k = Vec::with_capacity(c.num_hidden_layers);
        let mut v = Vec::with_capacity(c.num_hidden_layers);
        for _ in 0..c.num_hidden_layers {
            k.push(
                Tensor::zeros(vec![1, nkv, cap, hd], self.compute, self.device)
                    .map_err(|e| ModelError::Build(e.to_string()))?,
            );
            v.push(
                Tensor::zeros(vec![1, nkv, cap, hd], self.compute, self.device)
                    .map_err(|e| ModelError::Build(e.to_string()))?,
            );
        }
        Ok(DFlashCache { k, v, len: 0, start: 0, cap })
    }

    fn roll_if_needed(&self, cache: &mut DFlashCache, need: usize) -> Result<(), ModelError> {
        let want = cache.len + need + self.config.block_size;
        if want <= cache.cap {
            return Ok(());
        }
        let keep = self.config.sliding_window.min(cache.len);
        let src = cache.len - keep;
        for l in 0..self.layers.len() {
            if keep > 0 {
                let tk = cache.k[l]
                    .narrow(2, src, keep)
                    .and_then(|t| t.contiguous())
                    .map_err(|e| ModelError::Forward(e.to_string()))?;
                let tv = cache.v[l]
                    .narrow(2, src, keep)
                    .and_then(|t| t.contiguous())
                    .map_err(|e| ModelError::Forward(e.to_string()))?;
                cache.k[l]
                    .kv_append_inplace(&tk, 0)
                    .map_err(|e| ModelError::Forward(e.to_string()))?;
                cache.v[l]
                    .kv_append_inplace(&tv, 0)
                    .map_err(|e| ModelError::Forward(e.to_string()))?;
            }
        }
        cache.start += src;
        cache.len = keep;
        Ok(())
    }

    fn heads(&self, x: &Tensor, s: usize, n: usize) -> Result<Tensor, ModelError> {
        x.reshape(vec![1, s, n, self.config.head_dim])
            .and_then(|t| t.permute(vec![0, 2, 1, 3]))
            .and_then(|t| t.contiguous())
            .map_err(|e| ModelError::Forward(e.to_string()))
    }

    fn draft_hidden(
        &self,
        target: &DecoderModel,
        cache: &mut DFlashCache,
        ctx_hidden: &[Tensor],
        ctx_pos: usize,
        anchor: u32,
        slots: usize,
    ) -> Result<Tensor, ModelError> {
        let c = &self.config;
        let e = |r: Result<Tensor, SynaptixError>| r.map_err(|x| ModelError::Forward(x.to_string()));
        if ctx_hidden.len() != c.target_layer_ids.len() {
            return Err(ModelError::Shape(format!(
                "dflash: ожидалось {} tap-слоёв, получено {}",
                c.target_layer_ids.len(),
                ctx_hidden.len()
            )));
        }
        let m = ctx_hidden[0].dims()[1];
        if cache.start + cache.len != ctx_pos {
            return Err(ModelError::Shape(format!(
                "dflash: разрыв контекста — кэш до {}, новый блок с {ctx_pos}",
                cache.start + cache.len
            )));
        }
        let (trimmed, ctx_hidden, ctx_pos, m) = if m > c.sliding_window {
            let keep = c.sliding_window;
            let cut: Vec<Tensor> = ctx_hidden
                .iter()
                .map(|t| e(t.narrow(1, m - keep, keep).and_then(|x| x.contiguous())))
                .collect::<Result<Vec<_>, _>>()?;
            cache.start = ctx_pos + (m - keep);
            cache.len = 0;
            (Some(cut), ctx_hidden, ctx_pos + (m - keep), keep)
        } else {
            (None, ctx_hidden, ctx_pos, m)
        };
        let ctx_hidden: &[Tensor] = trimmed.as_deref().unwrap_or(ctx_hidden);
        self.roll_if_needed(cache, m)?;

        let refs: Vec<&Tensor> = ctx_hidden.iter().collect();
        let ctx = e(Tensor::cat(&refs, 2))?;
        let ctx = e(ctx.to_dtype(self.compute))?;
        let ctx = self.enc_fc.forward(&ctx)?;
        let ctx = e(rms_norm(&ctx, &self.enc_norm, c.rms_norm_eps))?;

        let bs = c.block_size;
        let mut ids = Vec::with_capacity(bs);
        ids.push(anchor);
        ids.resize(bs, c.mask_token_id);
        let ids_t = e(Tensor::from_vec(ids, vec![bs], self.device))?;
        let mut hidden = e(target
            .embed_rows(&ids_t)?
            .reshape(vec![1, bs, c.hidden_size]))?;
        hidden = e(hidden.to_dtype(self.compute))?;

        let (nh, nkv) = (c.num_attention_heads, c.num_key_value_heads);
        let scale = 1.0 / (c.head_dim as f32).sqrt();
        let block_pos = ctx_pos + m;

        for (li, layer) in self.layers.iter().enumerate() {
            let h = e(rms_norm(&hidden, &layer.input_norm, c.rms_norm_eps))?;
            let attn_delta = match &layer.attn_conv {
                Some(cv) => Some(cv.delta(&h)?),
                None => None,
            };
            let h = match (&layer.attn_conv, &attn_delta) {
                (Some(cv), Some(dl)) => cv.apply(&h, dl, 0)?,
                _ => h,
            };

            let q = self.heads(&layer.q_proj.forward(&h)?, bs, nh)?;
            let q = e(rms_norm(&q, &layer.q_norm, c.rms_norm_eps))?;
            let q = e(apply_rope_range(&q, &self.rope, block_pos, bs, RopeLayout::Split))?;

            if m > 0 {
                let kc = self.heads(&layer.k_proj.forward(&ctx)?, m, nkv)?;
                let kc = e(rms_norm(&kc, &layer.k_norm, c.rms_norm_eps))?;
                let kc = e(apply_rope_range(&kc, &self.rope, ctx_pos, m, RopeLayout::Split))?;
                let vc = self.heads(&layer.v_proj.forward(&ctx)?, m, nkv)?;
                cache.k[li]
                    .kv_append_inplace(&kc, cache.len)
                    .map_err(|x| ModelError::Forward(x.to_string()))?;
                cache.v[li]
                    .kv_append_inplace(&vc, cache.len)
                    .map_err(|x| ModelError::Forward(x.to_string()))?;
            }

            let kb = self.heads(&layer.k_proj.forward(&h)?, bs, nkv)?;
            let kb = e(rms_norm(&kb, &layer.k_norm, c.rms_norm_eps))?;
            let kb = e(apply_rope_range(&kb, &self.rope, block_pos, bs, RopeLayout::Split))?;
            let vb = self.heads(&layer.v_proj.forward(&h)?, bs, nkv)?;
            let ctx_end = cache.len + m;
            cache.k[li]
                .kv_append_inplace(&kb, ctx_end)
                .map_err(|x| ModelError::Forward(x.to_string()))?;
            cache.v[li]
                .kv_append_inplace(&vb, ctx_end)
                .map_err(|x| ModelError::Forward(x.to_string()))?;

            let total = ctx_end + bs;
            let k_all = e(cache.k[li].narrow(2, 0, total))?;
            let v_all = e(cache.v[li].narrow(2, 0, total))?;
            let win = (c.sliding_window - 1) as i32;
            let attn = match q.flash_attention_window(&k_all, &v_all, scale, win, false) {
                Ok(a) => a,
                Err(SynaptixError::Unsupported(_)) | Err(SynaptixError::NonContiguous) => {
                    let group = nh / nkv;
                    let kr = e(repeat_kv(&k_all, group))?;
                    let vr = e(repeat_kv(&v_all, group))?;
                    let mask = band_mask(bs, total, c.sliding_window, self.device, self.compute)?;
                    e(scaled_dot_attention(&q, &kr, &vr, scale, Some(&mask)))?
                }
                Err(x) => return Err(ModelError::Forward(x.to_string())),
            };
            let attn = e(attn
                .permute(vec![0, 2, 1, 3])
                .and_then(|t| t.contiguous())
                .and_then(|t| t.reshape(vec![1, bs, nh * c.head_dim])))?;
            let attn = layer.o_proj.forward(&attn)?;
            let attn = match (&layer.attn_conv, &attn_delta) {
                (Some(cv), Some(dl)) => cv.apply(&attn, dl, 1)?,
                _ => attn,
            };
            hidden = e(hidden.add(&attn))?;

            let h2 = e(rms_norm(&hidden, &layer.post_attn_norm, c.rms_norm_eps))?;
            let mlp_delta = match &layer.mlp_conv {
                Some(cv) => Some(cv.delta(&h2)?),
                None => None,
            };
            let h2 = match (&layer.mlp_conv, &mlp_delta) {
                (Some(cv), Some(dl)) => cv.apply(&h2, dl, 0)?,
                _ => h2,
            };
            let gate = e(layer.gate_proj.forward(&h2)?.silu())?;
            let up = layer.up_proj.forward(&h2)?;
            let mlp = layer.down_proj.forward(&e(gate.mul(&up))?)?;
            let mlp = match (&layer.mlp_conv, &mlp_delta) {
                (Some(cv), Some(dl)) => cv.apply(&mlp, dl, 1)?,
                _ => mlp,
            };
            hidden = e(hidden.add(&mlp))?;
        }
        cache.len += m;

        let hidden = e(rms_norm(&hidden, &self.final_norm, c.rms_norm_eps))?;
        let keep = slots.clamp(1, c.draft_len());
        e(hidden
            .narrow(1, 1, keep)
            .and_then(|t| t.contiguous())
            .and_then(|t| t.reshape(vec![keep, c.hidden_size])))
    }

    pub fn draft_logits(
        &self,
        target: &DecoderModel,
        cache: &mut DFlashCache,
        ctx_hidden: &[Tensor],
        ctx_pos: usize,
        anchor: u32,
    ) -> Result<Tensor, ModelError> {
        let cand = self.draft_hidden(
            target,
            cache,
            ctx_hidden,
            ctx_pos,
            anchor,
            self.config.draft_len(),
        )?;
        target.lm_head_forward(&cand)
    }

    pub fn draft_tokens(
        &self,
        target: &DecoderModel,
        cache: &mut DFlashCache,
        ctx_hidden: &[Tensor],
        ctx_pos: usize,
        anchor: u32,
    ) -> Result<Vec<u32>, ModelError> {
        let (path, _) = self.draft_sample(
            target,
            cache,
            ctx_hidden,
            ctx_pos,
            anchor,
            self.config.draft_len(),
            0.0,
            1.0,
            &mut || 0.5,
        )?;
        Ok(path)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn draft_sample(
        &self,
        target: &DecoderModel,
        cache: &mut DFlashCache,
        ctx_hidden: &[Tensor],
        ctx_pos: usize,
        anchor: u32,
        span: usize,
        temperature: f32,
        top_p: f32,
        next_u: &mut dyn FnMut() -> f32,
    ) -> Result<(Vec<u32>, Vec<Vec<(u32, f32)>>), ModelError> {
        let e = |r: Result<Tensor, SynaptixError>| r.map_err(|x| ModelError::Forward(x.to_string()));
        let slots = span.clamp(1, self.config.draft_len());
        let cand = self.draft_hidden(target, cache, ctx_hidden, ctx_pos, anchor, slots)?;
        let host = |t: &Tensor| -> Result<Vec<f32>, ModelError> {
            t.to_dtype(DType::F32)
                .and_then(|x| x.flatten_all())
                .and_then(|x| x.to_vec1::<f32>())
                .map_err(|x| ModelError::Forward(x.to_string()))
        };
        let Some(sel) = &self.selector else {
            let lg = target.lm_head_forward(&cand)?;
            if temperature <= 0.0 {
                return Ok((argmax_rows_gpu(&lg)?, Vec::new()));
            }
            let f32_lg = e(lg.to_dtype(DType::F32))?;
            let vocab = f32_lg.dims()[1];
            let k = 64usize.min(vocab);
            let valid = e(Tensor::from_vec(vec![vocab as u32; slots], vec![slots], f32_lg.device()))?;
            let idx = e(f32_lg.topk_wide(&valid, k))?;
            let ids: Vec<u32> = idx
                .to_device(Device::Cpu)
                .and_then(|t| t.flatten_all())
                .and_then(|t| t.to_vec1::<u32>())
                .map_err(|x| ModelError::Forward(x.to_string()))?;
            let flat_ids: Vec<u32> = ids
                .iter()
                .enumerate()
                .map(|(j, &i)| ((j / k) * vocab) as u32 + i)
                .collect();
            let flat_ids = e(Tensor::from_vec(flat_ids, vec![slots * k], f32_lg.device()))?;
            let vals = host(&e(f32_lg.reshape(vec![slots * vocab]).and_then(|t| t.index_select(0, &flat_ids)))?)?;
            let inv_t = 1.0 / temperature.max(1e-6);
            let mut path = Vec::with_capacity(slots);
            let mut q_list = Vec::with_capacity(slots);
            for r in 0..slots {
                let row_ids = &ids[r * k..(r + 1) * k];
                let row_vals = &vals[r * k..(r + 1) * k];
                let mx = row_vals.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0f32;
                let mut entries: Vec<(u32, f32)> = row_ids
                    .iter()
                    .zip(row_vals)
                    .map(|(&id, &v)| {
                        let p = ((v - mx) * inv_t).exp();
                        sum += p;
                        (id, p)
                    })
                    .collect();
                if sum > 0.0 {
                    let inv = 1.0 / sum;
                    for (_, p) in &mut entries {
                        *p *= inv;
                    }
                }
                if top_p > 0.0 && top_p < 1.0 && entries.len() > 1 {
                    entries.sort_by(|a, b| b.1.total_cmp(&a.1));
                    let mut acc = 0.0f32;
                    let mut keep = 0usize;
                    for (_, p) in &entries {
                        acc += *p;
                        keep += 1;
                        if acc >= top_p {
                            break;
                        }
                    }
                    entries.truncate(keep.max(1));
                    let nsum: f32 = entries.iter().map(|(_, p)| *p).sum();
                    if nsum > 0.0 {
                        let inv = 1.0 / nsum;
                        for (_, p) in &mut entries {
                            *p *= inv;
                        }
                    }
                }
                entries.retain(|(_, p)| *p > 0.0);
                let u = next_u();
                let mut acc = 0.0f32;
                let mut chosen = entries.first().map(|(id, _)| *id).unwrap_or(row_ids[0]);
                for &(id, p) in &entries {
                    acc += p;
                    if u <= acc {
                        chosen = id;
                        break;
                    }
                }
                path.push(chosen);
                q_list.push(entries);
            }
            return Ok((path, q_list));
        };
        let logits = e(target.lm_head_raw(&cand)?.to_dtype(DType::F32))?;
        let vocab = logits.dims()[1];
        let valid = e(Tensor::from_vec(vec![vocab as u32; slots], vec![slots], logits.device()))?;
        let idx = e(logits.topk_wide(&valid, sel.top_k))?;
        let ids: Vec<u32> = idx
            .to_device(Device::Cpu)
            .and_then(|t| t.flatten_all())
            .and_then(|t| t.to_vec1::<u32>())
            .map_err(|x| ModelError::Forward(x.to_string()))?;
        if ids.iter().any(|&i| i as usize >= vocab) {
            return Err(ModelError::Forward("dflash: top-k кандидатов неполон".into()));
        }
        let k = sel.top_k;
        let flat_ids: Vec<u32> = ids
            .iter()
            .enumerate()
            .map(|(j, &i)| ((j / k) * vocab) as u32 + i)
            .collect();
        let flat_ids = e(Tensor::from_vec(flat_ids, vec![slots * k], logits.device()))?;
        let unary = host(&e(logits
            .reshape(vec![slots * vocab])
            .and_then(|t| t.index_select(0, &flat_ids)))?)?;
        let hp = host(&sel.proj.forward(&cand)?)?;
        if temperature <= 0.0 {
            Ok((sel.greedy_path(&ids, &unary, &hp, anchor, slots), Vec::new()))
        } else {
            Ok(sel.sample_path(
                &ids,
                &unary,
                &hp,
                anchor,
                slots,
                None,
                temperature,
                top_p,
                next_u,
            ))
        }
    }
}

fn repeat_kv(x: &Tensor, group: usize) -> Result<Tensor, SynaptixError> {
    if group == 1 {
        return Ok(x.clone());
    }
    let d = x.dims();
    let (b, nkv, s, hd) = (d[0], d[1], d[2], d[3]);
    let reps = Tensor::zeros(vec![b, nkv, group, s, hd], x.dtype(), x.device())?;
    x.unsqueeze(2)?
        .broadcast_add(&reps)?
        .reshape(vec![b, nkv * group, s, hd])
}

fn band_mask(
    tq: usize,
    tkv: usize,
    window: usize,
    device: Device,
    dtype: DType,
) -> Result<Tensor, ModelError> {
    let base = tkv - tq;
    let mut data = vec![0f32; tq * tkv];
    for i in 0..tq {
        let qi = (base + i) as i64;
        for j in 0..tkv {
            if (qi - j as i64).unsigned_abs() as usize >= window {
                data[i * tkv + j] = -1.0e4;
            }
        }
    }
    let m = Tensor::from_vec(data, vec![tq, tkv], device)
        .map_err(|e| ModelError::Forward(e.to_string()))?;
    m.to_dtype(dtype).map_err(|e| ModelError::Forward(e.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn band_mask_is_bidirectional() {
        let m = band_mask(4, 10, 3, Device::Cpu, DType::F32).unwrap();
        let v = m.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert_eq!(v[6], 0.0);
        assert_eq!(v[8], 0.0);
        assert_eq!(v[3], -1.0e4);
        assert_eq!(v[4], 0.0);
    }
}
