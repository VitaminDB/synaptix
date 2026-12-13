use synaptix_core::{device::Device, dtype::DType, tensor::Tensor};

use crate::{
    config::Qwen35TowerConfig,
    loader::Comp,
    qwen35::{
        attn::{FullAttention, KvState},
        gdn::{GatedDeltaNet, GdnSnapPool, GdnState},
        mlp::Qwen35Mlp,
        norm::Qwen35RmsNorm,
        RopeTable,
    },
    R,
};

pub enum LayerCache {
    Full(KvState),
    Linear(GdnState),
}

pub enum CacheSnapshot {
    Full(usize),
    Linear(GdnState),
}

impl LayerCache {
    pub fn snapshot(&self) -> R<CacheSnapshot> {
        match self {
            LayerCache::Full(kv) => Ok(CacheSnapshot::Full(kv.len())),
            LayerCache::Linear(gdn) => Ok(CacheSnapshot::Linear(gdn.snapshot()?)),
        }
    }

    pub fn restore(&mut self, snap: &CacheSnapshot) -> R<()> {
        match (self, snap) {
            (LayerCache::Full(kv), CacheSnapshot::Full(len)) => {
                kv.truncate(*len);
                Ok(())
            }
            (LayerCache::Linear(gdn), CacheSnapshot::Linear(s)) => gdn.restore(s),
            _ => unreachable!(),
        }
    }
}

pub enum Mixer {
    Full(FullAttention),
    Linear(GatedDeltaNet),
}

pub struct RefinerBuffers {
    key: Tensor,
    value: Tensor,
    scale: f32,
}

impl RefinerBuffers {
    pub fn load(comp: &Comp, prefix: &str, heads: usize, head_dim: usize, dtype: DType) -> R<Self> {
        let key = comp
            .get(&format!("{prefix}.refiner_key"), dtype)?
            .reshape(vec![1, 16, heads, head_dim])?
            .transpose(1, 2)?
            .contiguous()?;
        let value = comp
            .get(&format!("{prefix}.refiner_value"), dtype)?
            .reshape(vec![1, 16, heads, head_dim])?
            .transpose(1, 2)?
            .contiguous()?;
        let scale_t = comp.get(&format!("{prefix}.refiner_scale"), DType::F32)?;
        let scale = scale_t.flatten_all()?.to_vec1::<f32>()?[0];
        Ok(Self { key, value, scale })
    }

    pub fn apply(&self, mixed: &Tensor, query: &Tensor, audio_start: usize) -> R<Tensor> {
        let total = mixed.dims()[1];
        let audio_len = total - audio_start;
        let q_audio = query
            .narrow(1, audio_start, audio_len)?
            .transpose(1, 2)?
            .contiguous()?;
        let hd = q_audio.dims()[3];
        let attn_scale = (hd as f32).sqrt().recip();
        let attended = q_audio.flash_attention(&self.key, &self.value, attn_scale, false)?;
        let update = attended
            .transpose(1, 2)?
            .contiguous()?
            .reshape(vec![1, audio_len, mixed.dims()[2]])?
            .to_dtype(DType::F32)?
            .mul_scalar(self.scale)?
            .to_dtype(mixed.dtype())?;
        let audio = mixed.narrow(1, audio_start, audio_len)?.add(&update)?;
        if audio_start == 0 {
            Ok(audio)
        } else {
            let prefix = mixed.narrow(1, 0, audio_start)?;
            Ok(Tensor::cat(&[&prefix, &audio], 1)?)
        }
    }
}

pub struct Qwen35Layer {
    input_layernorm: Qwen35RmsNorm,
    post_attention_layernorm: Qwen35RmsNorm,
    mixer: Mixer,
    mlp: Qwen35Mlp,
    refiner: Option<RefinerBuffers>,
}

impl Qwen35Layer {
    pub fn load(
        comp: &Comp,
        prefix: &str,
        layer_idx: usize,
        cfg: &Qwen35TowerConfig,
        with_refiner: bool,
        dtype: DType,
    ) -> R<Self> {
        let is_full = cfg.is_full_attention(layer_idx);
        let input_layernorm = Qwen35RmsNorm::load(
            comp,
            &format!("{prefix}.input_layernorm.weight"),
            cfg.rms_norm_eps,
            dtype,
        )?;
        let post_attention_layernorm = Qwen35RmsNorm::load(
            comp,
            &format!("{prefix}.post_attention_layernorm.weight"),
            cfg.rms_norm_eps,
            dtype,
        )?;
        let (mixer, ref_heads, ref_dim) = if is_full {
            (
                Mixer::Full(FullAttention::load(
                    comp,
                    &format!("{prefix}.self_attn"),
                    cfg,
                    dtype,
                )?),
                cfg.num_attention_heads,
                cfg.head_dim,
            )
        } else {
            (
                Mixer::Linear(GatedDeltaNet::load(
                    comp,
                    &format!("{prefix}.linear_attn"),
                    cfg,
                    with_refiner,
                    dtype,
                )?),
                cfg.linear_num_key_heads,
                cfg.linear_key_head_dim,
            )
        };
        let mlp = Qwen35Mlp::load(comp, &format!("{prefix}.mlp"), dtype)?;
        let refiner = if with_refiner && comp.has(&format!("{prefix}.refiner_key")) {
            Some(RefinerBuffers::load(comp, prefix, ref_heads, ref_dim, dtype)?)
        } else {
            None
        };
        Ok(Self {
            input_layernorm,
            post_attention_layernorm,
            mixer,
            mlp,
            refiner,
        })
    }

    pub fn is_linear(&self) -> bool {
        matches!(self.mixer, Mixer::Linear(_))
    }

    pub fn new_cache(&self, max_len: usize, dtype: DType, device: Device) -> R<LayerCache> {
        match &self.mixer {
            Mixer::Full(a) => Ok(LayerCache::Full(a.new_kv(max_len, dtype, device)?)),
            Mixer::Linear(g) => Ok(LayerCache::Linear(g.new_state(dtype, device)?)),
        }
    }

    pub fn forward_cached(
        &self,
        hidden: &Tensor,
        rope: &RopeTable,
        cache: &mut LayerCache,
    ) -> R<Tensor> {
        let norm = self.input_layernorm.forward(hidden)?;
        let mixed = match (&self.mixer, cache) {
            (Mixer::Full(a), LayerCache::Full(kv)) => a.forward_cached(&norm, rope, kv)?,
            (Mixer::Linear(g), LayerCache::Linear(st)) => {
                if hidden.dims()[1] == 1 {
                    g.forward_decode(&norm, st)?
                } else {
                    g.forward_prefill(&norm, st)?
                }
            }
            _ => unreachable!(),
        };
        let residual = hidden.add(&mixed)?;
        let post = self.post_attention_layernorm.forward(&residual)?;
        Ok(residual.add(&self.mlp.forward(&post)?)?)
    }

    pub fn forward_decode_dev(
        &self,
        hidden: &Tensor,
        rope: &RopeTable,
        cache: &mut LayerCache,
        pos_dev: &Tensor,
        tcache_dev: &Tensor,
    ) -> R<Tensor> {
        let norm = self.input_layernorm.forward(hidden)?;
        let mixed = match (&self.mixer, cache) {
            (Mixer::Full(a), LayerCache::Full(kv)) => a.forward_dev(&norm, rope, kv, pos_dev, tcache_dev)?,
            (Mixer::Linear(g), LayerCache::Linear(st)) => g.forward_decode(&norm, st)?,
            _ => unreachable!(),
        };
        let residual = hidden.add(&mixed)?;
        let post = self.post_attention_layernorm.forward(&residual)?;
        Ok(residual.add(&self.mlp.forward(&post)?)?)
    }

    pub fn forward_verify_dev(
        &self,
        hidden: &Tensor,
        rope: &RopeTable,
        cache: &mut LayerCache,
        pool: Option<&mut GdnSnapPool>,
        pos_dev: &Tensor,
        tcache_dev: &Tensor,
    ) -> R<Tensor> {
        let norm = self.input_layernorm.forward(hidden)?;
        let mixed = match (&self.mixer, cache) {
            (Mixer::Full(a), LayerCache::Full(kv)) => a.forward_dev(&norm, rope, kv, pos_dev, tcache_dev)?,
            (Mixer::Linear(g), LayerCache::Linear(st)) => {
                g.forward_verify_steps(&norm, st, pool.unwrap())?
            }
            _ => unreachable!(),
        };
        let residual = hidden.add(&mixed)?;
        let post = self.post_attention_layernorm.forward(&residual)?;
        Ok(residual.add(&self.mlp.forward(&post)?)?)
    }

    pub fn forward_verify(
        &self,
        hidden: &Tensor,
        rope: &RopeTable,
        cache: &mut LayerCache,
        pool: Option<&mut GdnSnapPool>,
    ) -> R<Tensor> {
        let norm = self.input_layernorm.forward(hidden)?;
        let mixed = match (&self.mixer, cache) {
            (Mixer::Full(a), LayerCache::Full(kv)) => a.forward_cached(&norm, rope, kv)?,
            (Mixer::Linear(g), LayerCache::Linear(st)) => {
                g.forward_verify_steps(&norm, st, pool.unwrap())?
            }
            _ => unreachable!(),
        };
        let residual = hidden.add(&mixed)?;
        let post = self.post_attention_layernorm.forward(&residual)?;
        Ok(residual.add(&self.mlp.forward(&post)?)?)
    }

    pub fn forward_full(
        &self,
        hidden: &Tensor,
        rope: &RopeTable,
        causal: bool,
        reverse_idx: Option<&Tensor>,
        audio_start: Option<usize>,
    ) -> R<Tensor> {
        let norm = self.input_layernorm.forward(hidden)?;
        let mixed = if let Some(refiner) = &self.refiner {
            let start = audio_start.unwrap_or(0);
            let (m, q) = match &self.mixer {
                Mixer::Full(a) => a.forward_full_with_query(&norm, rope, causal)?,
                Mixer::Linear(g) => {
                    if let Some(rev) = reverse_idx {
                        let scan = norm.index_select(1, rev)?;
                        let (m_rev, q_rev) = g.forward_full_with_query(&scan)?;
                        (m_rev.index_select(1, rev)?, q_rev.index_select(1, rev)?)
                    } else {
                        g.forward_full_with_query(&norm)?
                    }
                }
            };
            refiner.apply(&m, &q, start)?
        } else {
            match &self.mixer {
                Mixer::Full(a) => a.forward_full(&norm, rope, causal)?,
                Mixer::Linear(g) => {
                    if let Some(rev) = reverse_idx {
                        let scan = norm.index_select(1, rev)?;
                        let m_rev = g.forward_full(&scan)?;
                        m_rev.index_select(1, rev)?
                    } else {
                        g.forward_full(&norm)?
                    }
                }
            }
        };
        let residual = hidden.add(&mixed)?;
        let post = self.post_attention_layernorm.forward(&residual)?;
        Ok(residual.add(&self.mlp.forward(&post)?)?)
    }
}
