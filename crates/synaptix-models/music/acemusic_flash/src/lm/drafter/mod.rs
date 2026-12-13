use std::sync::Arc;

use synaptix_core::{
    device::{cuda::CudaGraph, Device},
    dtype::DType,
    grad::no_grad,
    tensor::Tensor,
};
use synaptix_infer::{graph_capture::GraphCapturer, InferError};
use synaptix_ops::norm::rms_norm;

use crate::{
    config::{DrafterConfig, MUSIC_TOKEN_VOCAB},
    loader::Comp,
    qwen35::{attn::KvState, linear::Linear, mlp::Qwen35Mlp, RopeTable},
    FlashError, R,
};

struct SendDrafterGraph(Arc<CudaGraph>);
unsafe impl Send for SendDrafterGraph {}
unsafe impl Sync for SendDrafterGraph {}

struct DrafterBlockGraph {
    ids_dev: Tensor,
    pos_dev: Tensor,
    tcache_dev: Tensor,
    out_logits: Tensor,
    count: usize,
    graph: SendDrafterGraph,
}

struct DraftLayer {
    input_layernorm_w: Tensor,
    post_attention_layernorm_w: Tensor,
    qkv_proj: Linear,
    o_proj: Linear,
    q_norm_w: Tensor,
    k_norm_w: Tensor,
    mlp: Qwen35Mlp,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    q_dim: usize,
    kv_dim: usize,
    scale: f32,
    eps: f32,
}

impl DraftLayer {
    fn load(comp: &Comp, prefix: &str, cfg: &DrafterConfig, dtype: DType) -> R<Self> {
        let head_dim = cfg.head_dim;
        let q_dim = cfg.num_attention_heads * head_dim;
        let kv_dim = cfg.num_key_value_heads * head_dim;
        let wq = comp.get(&format!("{prefix}.self_attn.q_proj.weight"), dtype)?;
        let wk = comp.get(&format!("{prefix}.self_attn.k_proj.weight"), dtype)?;
        let wv = comp.get(&format!("{prefix}.self_attn.v_proj.weight"), dtype)?;
        let w_qkv = Tensor::cat(&[&wq, &wk, &wv], 0)?;
        Ok(Self {
            input_layernorm_w: comp.get(&format!("{prefix}.input_layernorm.weight"), dtype)?,
            post_attention_layernorm_w: comp.get(&format!("{prefix}.post_attention_layernorm.weight"), dtype)?,
            qkv_proj: Linear::from_dense(w_qkv, None),
            o_proj: Linear::load(comp, &format!("{prefix}.self_attn.o_proj"), false, dtype)?,
            q_norm_w: comp.get(&format!("{prefix}.self_attn.q_norm.weight"), dtype)?,
            k_norm_w: comp.get(&format!("{prefix}.self_attn.k_norm.weight"), dtype)?,
            mlp: Qwen35Mlp::load(comp, &format!("{prefix}.mlp"), dtype)?,
            num_heads: cfg.num_attention_heads,
            num_kv_heads: cfg.num_key_value_heads,
            head_dim,
            q_dim,
            kv_dim,
            scale: (head_dim as f32).sqrt().recip(),
            eps: cfg.rms_norm_eps,
        })
    }

    fn project_kv(&self, hidden: &Tensor, rope: &RopeTable, offset: usize) -> R<(Tensor, Tensor)> {
        let s = hidden.dims()[1];
        let norm = rms_norm(hidden, &self.input_layernorm_w, self.eps)?;
        let qkv = self.qkv_proj.forward(&norm)?;
        let k_raw = qkv
            .narrow(2, self.q_dim, self.kv_dim)?
            .contiguous()?
            .reshape(vec![1, s, self.num_kv_heads, self.head_dim])?;
        let k = rms_norm(&k_raw, &self.k_norm_w, self.eps)?
            .transpose(1, 2)?
            .contiguous()?;
        let k_rot = rope.apply(&k, offset)?;
        let v = qkv
            .narrow(2, self.q_dim + self.kv_dim, self.kv_dim)?
            .contiguous()?
            .reshape(vec![1, s, self.num_kv_heads, self.head_dim])?
            .transpose(1, 2)?
            .contiguous()?;
        Ok((k_rot, v))
    }

    fn forward_block_dev(
        &self,
        hidden: &Tensor,
        rope: &RopeTable,
        pos_dev: &Tensor,
        tcache_dev: &Tensor,
        kv: &mut KvState,
    ) -> R<Tensor> {
        let s = hidden.dims()[1];
        let norm = rms_norm(hidden, &self.input_layernorm_w, self.eps)?;
        let qkv = self.qkv_proj.forward(&norm)?;
        let q_raw = qkv
            .narrow(2, 0, self.q_dim)?
            .contiguous()?
            .reshape(vec![1, s, self.num_heads, self.head_dim])?;
        let q = rms_norm(&q_raw, &self.q_norm_w, self.eps)?
            .transpose(1, 2)?
            .contiguous()?;
        let q_rot = rope.apply_dev(&q, pos_dev)?;

        let k_anchor_raw = qkv
            .narrow(1, 0, 1)?
            .narrow(2, self.q_dim, self.kv_dim)?
            .contiguous()?
            .reshape(vec![1, 1, self.num_kv_heads, self.head_dim])?;
        let k_anchor = rms_norm(&k_anchor_raw, &self.k_norm_w, self.eps)?
            .transpose(1, 2)?
            .contiguous()?;
        let k_anchor_rot = rope.apply_dev(&k_anchor, pos_dev)?;
        let v_anchor = qkv
            .narrow(1, 0, 1)?
            .narrow(2, self.q_dim + self.kv_dim, self.kv_dim)?
            .contiguous()?
            .reshape(vec![1, 1, self.num_kv_heads, self.head_dim])?
            .transpose(1, 2)?
            .contiguous()?;

        let (k_buf, v_buf) = kv.append_dev(&k_anchor_rot, &v_anchor, pos_dev)?;
        let attn = q_rot.flash_attention_prefill_dev(k_buf, v_buf, tcache_dev, self.scale, false)?;
        let out = attn
            .transpose(1, 2)?
            .contiguous()?
            .reshape(vec![1, s, self.q_dim])?;
        let res = hidden.add(&self.o_proj.forward(&out)?)?;
        let post = rms_norm(&res, &self.post_attention_layernorm_w, self.eps)?;
        Ok(res.add(&self.mlp.forward(&post)?)?)
    }

    fn forward_block(
        &self,
        hidden: &Tensor,
        rope: &RopeTable,
        offset: usize,
        kv: &mut KvState,
    ) -> R<Tensor> {
        let s = hidden.dims()[1];
        let norm = rms_norm(hidden, &self.input_layernorm_w, self.eps)?;
        let qkv = self.qkv_proj.forward(&norm)?;
        let q_raw = qkv
            .narrow(2, 0, self.q_dim)?
            .contiguous()?
            .reshape(vec![1, s, self.num_heads, self.head_dim])?;
        let q = rms_norm(&q_raw, &self.q_norm_w, self.eps)?
            .transpose(1, 2)?
            .contiguous()?;
        let q_rot = rope.apply(&q, offset)?;

        let k_anchor_raw = qkv
            .narrow(1, 0, 1)?
            .narrow(2, self.q_dim, self.kv_dim)?
            .contiguous()?
            .reshape(vec![1, 1, self.num_kv_heads, self.head_dim])?;
        let k_anchor = rms_norm(&k_anchor_raw, &self.k_norm_w, self.eps)?
            .transpose(1, 2)?
            .contiguous()?;
        let k_anchor_rot = rope.apply(&k_anchor, offset)?;
        let v_anchor = qkv
            .narrow(1, 0, 1)?
            .narrow(2, self.q_dim + self.kv_dim, self.kv_dim)?
            .contiguous()?
            .reshape(vec![1, 1, self.num_kv_heads, self.head_dim])?
            .transpose(1, 2)?
            .contiguous()?;

        let (k_all, v_all) = kv.preview_with(&k_anchor_rot, &v_anchor)?;
        let attn = q_rot.flash_attention(&k_all, &v_all, self.scale, false)?;
        let out = attn
            .transpose(1, 2)?
            .contiguous()?
            .reshape(vec![1, s, self.q_dim])?;
        let res = hidden.add(&self.o_proj.forward(&out)?)?;
        let post = rms_norm(&res, &self.post_attention_layernorm_w, self.eps)?;
        Ok(res.add(&self.mlp.forward(&post)?)?)
    }
}

pub struct DSparkDrafter {
    fc: Linear,
    hidden_norm_w: Tensor,
    norm_w: Tensor,
    layers: Vec<DraftLayer>,
    markov_w1: Tensor,
    markov_w2_music: Tensor,
    prev_tok_dev: Tensor,
    rope: RopeTable,
    caches: Vec<KvState>,
    block_graph: Option<DrafterBlockGraph>,
    taps: Vec<usize>,
    mask_token_id: u32,
    block_size: usize,
    eps: f32,
    device: Device,
    dtype: DType,
}

impl DSparkDrafter {
    pub fn load(
        comp: &Comp,
        cfg: &DrafterConfig,
        depth: usize,
        music_first: u32,
        eos_id: u32,
        dtype: DType,
    ) -> R<Self> {
        let device = comp.device();
        let fc = Linear::load(comp, "fc", false, dtype)?;
        let hidden_norm_w = comp.get("hidden_norm.weight", dtype)?;
        let norm_w = comp.get("norm.weight", dtype)?;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            layers.push(DraftLayer::load(comp, &format!("layers.{i}"), cfg, dtype)?);
        }
        let markov_w1 = comp.get("markov_head.markov_w1.weight", dtype)?;
        let mw2_full = comp.get("markov_head.markov_w2.weight", dtype)?;
        let mw2_music = mw2_full
            .narrow(0, music_first as usize, MUSIC_TOKEN_VOCAB)?
            .contiguous()?;
        let mw2_eos = mw2_full.narrow(0, eos_id as usize, 1)?.contiguous()?;
        let markov_w2_music = Tensor::cat(&[&mw2_music, &mw2_eos], 0)?;

        let rope = RopeTable::new(
            cfg.head_dim,
            cfg.rope_parameters.rope_theta,
            24576,
            device,
            dtype,
        )?;
        let mut caches = Vec::with_capacity(layers.len());
        for _ in 0..layers.len() {
            caches.push(KvState::new(
                cfg.num_key_value_heads,
                16384,
                cfg.head_dim,
                dtype,
                device,
            )?);
        }
        let prev_tok_dev = Tensor::zeros(vec![1], DType::U32, device)?;
        let taps = cfg.taps_for_depth(depth);
        Ok(Self {
            fc,
            hidden_norm_w,
            norm_w,
            layers,
            markov_w1,
            markov_w2_music,
            prev_tok_dev,
            rope,
            caches,
            block_graph: None,
            taps,
            mask_token_id: cfg.mask_token_id,
            block_size: cfg.block_size,
            eps: cfg.rms_norm_eps,
            device,
            dtype,
        })
    }

    pub fn taps(&self) -> &[usize] {
        &self.taps
    }

    pub fn block_size(&self) -> usize {
        self.block_size
    }

    pub fn reset(&mut self) -> R<()> {
        for c in &mut self.caches {
            c.truncate(0);
        }
        Ok(())
    }

    pub fn append_taps(&mut self, tap_cat: &Tensor) -> R<()> {
        let rows = tap_cat.dims()[1];
        let offset = self.caches[0].len();
        self.rope.ensure_len(offset + rows + self.block_size)?;
        let proj = self.fc.forward(tap_cat)?;
        let hidden = rms_norm(&proj, &self.hidden_norm_w, self.eps)?;
        for (layer, cache) in self.layers.iter().zip(self.caches.iter_mut()) {
            let (k, v) = layer.project_kv(&hidden, &self.rope, offset)?;
            cache.append(&k, &v)?;
        }
        Ok(())
    }

    pub fn forward_block_logits(
        &mut self,
        anchor_token_id: u32,
        embed_tokens: &Tensor,
        music_head: &Tensor,
        count: usize,
    ) -> R<Tensor> {
        let offset = self.caches[0].len();
        self.rope.ensure_len(offset + count)?;
        if let Device::Cuda(ord) = self.device {
            if count == self.block_size && offset + count < 16384 {
                if self.block_graph.as_ref().map(|g| g.count) != Some(count) {
                    let mut ids_init = vec![self.mask_token_id; count];
                    ids_init[0] = anchor_token_id;
                    let ids_dev = Tensor::from_vec(ids_init, vec![count], self.device)?;
                    let pos_dev = Tensor::from_vec(vec![offset as u32], vec![1], self.device)?;
                    let tcache_dev = Tensor::from_vec(vec![(offset + 1) as u32], vec![1], self.device)?;
                    let vocab = music_head.dims()[0];
                    let mut out_logits = Tensor::zeros(vec![count, vocab], self.dtype, self.device)?;
                    let stream = synaptix_core::device::cuda::default_stream(ord)?;
                    let mut capturer = GraphCapturer::new(2);
                    let layers = &self.layers;
                    let rope = &self.rope;
                    let hidden_norm_w = &self.hidden_norm_w;
                    let norm_w = &self.norm_w;
                    let eps = self.eps;
                    let caches = &mut self.caches;
                    let graph = no_grad(|| {
                        capturer.capture_with(&stream, |_s| {
                            let emb = embed_tokens
                                .embed_gather(&ids_dev)
                                .map_err(|e| InferError::Other(e.to_string()))?
                                .unsqueeze(0)
                                .map_err(|e| InferError::Other(e.to_string()))?;
                            let mut hidden = rms_norm(&emb, hidden_norm_w, eps)
                                .map_err(|e| InferError::Other(e.to_string()))?;
                            for (layer, cache) in layers.iter().zip(caches.iter_mut()) {
                                hidden = layer
                                    .forward_block_dev(&hidden, rope, &pos_dev, &tcache_dev, cache)
                                    .map_err(|e| InferError::Other(e.to_string()))?;
                            }
                            let normed = rms_norm(&hidden, norm_w, eps)
                                .map_err(|e| InferError::Other(e.to_string()))?
                                .squeeze(0)
                                .map_err(|e| InferError::Other(e.to_string()))?
                                .contiguous()
                                .map_err(|e| InferError::Other(e.to_string()))?;
                            let logits = normed
                                .linear(music_head)
                                .map_err(|e| InferError::Other(e.to_string()))?;
                            out_logits
                                .copy_from(&logits)
                                .map_err(|e| InferError::Other(e.to_string()))?;
                            Ok(())
                        })
                    })
                    .map_err(|e| FlashError::Input(format!("drafter graph capture: {e}")))?;
                    let _ = graph.upload();
                    self.block_graph = Some(DrafterBlockGraph {
                        ids_dev,
                        pos_dev,
                        tcache_dev,
                        out_logits,
                        count,
                        graph: SendDrafterGraph(graph),
                    });
                }
                let g = self.block_graph.as_mut().unwrap();
                let mut ids_host = vec![self.mask_token_id; count];
                ids_host[0] = anchor_token_id;
                g.ids_dev.write_host_u32(&ids_host)?;
                g.pos_dev.write_host_u32(&[offset as u32])?;
                g.tcache_dev.write_host_u32(&[(offset + 1) as u32])?;
                g.graph
                    .0
                    .launch()
                    .map_err(|e| FlashError::Input(format!("drafter graph launch: {e:?}")))?;
                return Ok(g.out_logits.clone());
            }
        }
        let mut block_ids = vec![self.mask_token_id; count];
        block_ids[0] = anchor_token_id;
        let idx = Tensor::from_vec(block_ids, vec![count], self.device)?;
        let emb = embed_tokens.embed_gather(&idx)?.unsqueeze(0)?;
        let mut hidden = rms_norm(&emb, &self.hidden_norm_w, self.eps)?;
        for (layer, cache) in self.layers.iter().zip(self.caches.iter_mut()) {
            hidden = layer.forward_block(&hidden, &self.rope, offset, cache)?;
        }
        let normed = rms_norm(&hidden, &self.norm_w, self.eps)?.squeeze(0)?.contiguous()?;
        Ok(normed.linear(music_head)?)
    }

    pub fn markov_bias_music(&mut self, prev_token_id: u32) -> R<Tensor> {
        self.prev_tok_dev.write_host_u32(&[prev_token_id])?;
        let w1_row = self.markov_w1.embed_gather(&self.prev_tok_dev)?;
        let _ = self.dtype;
        Ok(w1_row.linear(&self.markov_w2_music)?)
    }
}
