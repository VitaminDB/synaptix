use std::sync::atomic::Ordering;
use std::sync::Mutex;

use synaptix_core::device::Device;
use synaptix_core::dtype::DType;
use synaptix_core::memory::pinned::PinnedBuf;
use synaptix_core::tensor::Tensor;
use synaptix_infer::graph_capture::{GraphCapturer, GraphReplayer};

use crate::kern::{self, fe, R};

use super::cache::{LayerState, ModelCache};
use super::types::{Attn, FfnW, MixerW};
use super::{Mistral5Model, ACT};

#[derive(Clone, Copy, PartialEq, Eq)]
struct DecodeGraphKey {
    cache_hash: u64,
    zc_gen: u64,
    sparse_bucket: usize,
}

pub(crate) struct DecodeGraphState {
    emb_buf: Tensor,
    pos_buf: Tensor,
    valid_buf: Tensor,
    logits_buf: Tensor,
    host_stage: PinnedBuf,
    idx_scores_buf: Option<(usize, Tensor)>,
    captured: Option<(DecodeGraphKey, GraphReplayer)>,
    capture_failed: bool,
}

pub(crate) struct DecodeGraphCell(Mutex<Option<DecodeGraphState>>);

unsafe impl Send for DecodeGraphCell {}
unsafe impl Sync for DecodeGraphCell {}

impl DecodeGraphCell {
    pub(crate) fn new() -> Self {
        Self(Mutex::new(None))
    }
}

fn cache_ptrs_hash(cache: &ModelCache) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    let mut mix = |v: u64| {
        h ^= v;
        h = h.wrapping_mul(0x100000001b3);
    };
    for l in &cache.layers {
        match l {
            LayerState::Gdp { conv, ssm } => {
                mix(conv.device_address().unwrap_or(0));
                mix(ssm.device_address().unwrap_or(0));
            }
            LayerState::Attn { k, v, ik } => {
                mix(k.device_address().unwrap_or(0));
                mix(v.device_address().unwrap_or(0));
                mix(ik.as_ref().and_then(|t| t.device_address()).unwrap_or(0));
            }
        }
    }
    h
}

impl Mistral5Model {
    fn all_zc_ready(&self) -> bool {
        self.blocks.iter().all(|b| match &b.ffn {
            FfnW::Moe { moe, .. } => moe.zc_decode_ready(),
            _ => true,
        })
    }

    pub fn zc_stats(&self) -> (u64, u64) {
        let (mut hits, mut total) = (0u64, 0u64);
        for b in &self.blocks {
            if let FfnW::Moe { moe, .. } = &b.ffn {
                if let Some((h, t, _)) = moe.zc_stats() {
                    hits += h;
                    total += t;
                }
            }
        }
        (hits, total)
    }

    pub fn decode_step_logits(&self, tok: u32, cache: &mut ModelCache) -> R<Tensor> {
        let Device::Cuda(ord) = self.device else {
            let h = self.forward(&[tok], cache, Some(1))?;
            return self.logits(&h);
        };
        if self.opts.dump_dir.is_some() {
            let h = self.forward(&[tok], cache, Some(1))?;
            return self.logits(&h);
        }
        let p0 = cache.ids.len();
        if p0 + 1 > cache.max_seq {
            return Err(fe(format!("контекст {} > ёмкости {}", p0 + 1, cache.max_seq)));
        }

        let topk = self.opts.topk_override.or_else(|| self.config.dsa.as_ref().map(|d| d.topk)).unwrap_or(usize::MAX);
        let sparse_bucket = if self.config.dsa.is_some() && p0 + 1 > topk {
            ((p0 + 1).div_ceil(4096) * 4096).min(cache.max_seq)
        } else {
            0
        };

        let mut guard = self.decode_graph.0.lock().map_err(|_| fe("decode_graph mutex poisoned"))?;
        let state = match guard.as_mut() {
            Some(s) => s,
            None => {
                let h = self.config.hidden;
                let s = DecodeGraphState {
                    emb_buf: kern::zeros(vec![1, h], DType::F32, self.device)?,
                    pos_buf: kern::zeros(vec![1], DType::I32, self.device)?,
                    valid_buf: kern::zeros(vec![1], DType::U32, self.device)?,
                    logits_buf: kern::zeros(vec![1, self.config.vocab], DType::F32, self.device)?,
                    host_stage: PinnedBuf::new(h * 4 + 16),
                    idx_scores_buf: None,
                    captured: None,
                    capture_failed: false,
                };
                *guard = Some(s);
                guard.as_mut().unwrap()
            }
        };

        if sparse_bucket > 0 {
            let need_alloc = state.idx_scores_buf.as_ref().is_none_or(|(cap, _)| *cap != sparse_bucket);
            if need_alloc {
                state.idx_scores_buf = Some((sparse_bucket, kern::empty(vec![1, sparse_bucket], DType::F32, self.device)?));
            }
        }

        let h = self.config.hidden;
        let row_idx = (tok as usize).min(self.config.vocab - 1);
        let stage = state.host_stage.as_mut_slice();
        let emb_bytes = h * 4;
        for (i, &bits) in self.embed[row_idx * h..(row_idx + 1) * h].iter().enumerate() {
            let f = f32::from_bits((bits as u32) << 16);
            stage[i * 4..(i + 1) * 4].copy_from_slice(&f.to_le_bytes());
        }
        stage[emb_bytes..emb_bytes + 4].copy_from_slice(&(p0 as i32).to_le_bytes());
        stage[emb_bytes + 4..emb_bytes + 8].copy_from_slice(&((p0 + 1) as u32).to_le_bytes());

        let emb_addr = kern::addr(&state.emb_buf)?;
        let pos_addr = kern::addr(&state.pos_buf)?;
        let val_addr = kern::addr(&state.valid_buf)?;
        let stage_ro = state.host_stage.as_slice();
        synaptix_core::device::cuda::copy_htod_ordered(ord, emb_addr, &stage_ro[..emb_bytes]).map_err(fe)?;
        synaptix_core::device::cuda::copy_htod_ordered(ord, pos_addr, &stage_ro[emb_bytes..emb_bytes + 4]).map_err(fe)?;
        synaptix_core::device::cuda::copy_htod_ordered(ord, val_addr, &stage_ro[emb_bytes + 4..emb_bytes + 8]).map_err(fe)?;

        let zc_gen = synaptix_llm_common::moe_zc::ZC_GENERATION.load(Ordering::Relaxed);
        let key = DecodeGraphKey {
            cache_hash: cache_ptrs_hash(cache),
            zc_gen,
            sparse_bucket,
        };

        if let Some((k, g)) = &state.captured {
            if *k == key {
                g.replay().map_err(|e| fe(format!("graph replay: {e}")))?;
                cache.ids.push(tok);
                return Ok(state.logits_buf.clone());
            }
        }

        let idx_scores = state.idx_scores_buf.as_ref().map(|(_, t)| t);
        if !state.capture_failed && self.all_zc_ready() {
            synaptix_core::device::cuda::synchronize_all(ord).map_err(fe)?;
            let stream = synaptix_core::device::cuda::default_stream(ord).map_err(fe)?;
            let mut capturer = GraphCapturer::new(0);
            let cap_res = capturer.capture_with(&stream, |_| {
                self.decode_step_body(
                    cache,
                    &state.emb_buf,
                    &state.pos_buf,
                    &state.valid_buf,
                    &mut state.logits_buf,
                    idx_scores,
                    sparse_bucket,
                )
                .map_err(|e| synaptix_infer::InferError::Other(e.to_string()))
            });
            match cap_res {
                Ok(graph) => {
                    let replayer = GraphReplayer::from_graph(Default::default(), graph, 1, 1);
                    let _ = replayer.upload();
                    replayer.replay().map_err(|e| fe(format!("graph first replay: {e}")))?;
                    state.captured = Some((key, replayer));
                    cache.ids.push(tok);
                    return Ok(state.logits_buf.clone());
                }
                Err(e) => {
                    eprintln!("[mistral5] захват CUDA-графа не удался ({e}), переход на eager");
                    state.capture_failed = true;
                    state.captured = None;
                }
            }
        }

        self.decode_step_body(
            cache,
            &state.emb_buf,
            &state.pos_buf,
            &state.valid_buf,
            &mut state.logits_buf,
            idx_scores,
            sparse_bucket,
        )?;
        cache.ids.push(tok);
        Ok(state.logits_buf.clone())
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_step_body(
        &self,
        cache: &mut ModelCache,
        emb_buf: &Tensor,
        pos_buf: &Tensor,
        valid_buf: &Tensor,
        logits_buf: &mut Tensor,
        idx_scores: Option<&Tensor>,
        sparse_bucket: usize,
    ) -> R<()> {
        let c = &self.config;
        let eps = c.norm_eps;
        let x = kern::wide_init(emb_buf, c.streams)?;
        let (mut cur_h, mut cur_sc) = if let Some(b0) = self.blocks.first() {
            match &b0.ffn {
                FfnW::Moe { shortcut, shortcut_norm, .. } => {
                    let (h, sc) = kern::wide_read2(&x, &b0.attn_port.read, Some(&b0.in_norm), &shortcut.read, Some(shortcut_norm), eps, ACT)?;
                    (h, Some(sc))
                }
                _ => (kern::wide_read(&x, &b0.attn_port.read, Some(&b0.in_norm), eps, ACT)?, None),
            }
        } else {
            let h = kern::wide_read(&x, &self.readout, Some(&self.norm), eps, ACT)?;
            return self.logits_into(&h, logits_buf);
        };

        let mut final_h: Option<Tensor> = None;
        for (bi, (blk, st)) in self.blocks.iter().zip(cache.layers.iter_mut()).enumerate() {
            let zc_handle = match (&blk.ffn, &cur_sc) {
                (FfnW::Moe { moe, .. }, Some(sc)) => moe.zc_stage_async_start(sc)?,
                _ => None,
            };

            let y = match (&blk.mixer, st) {
                (MixerW::Gdp(g), LayerState::Gdp { conv, ssm }) => self.gdp(g, &cur_h, conv, ssm, None, bi)?,
                (MixerW::Attn(a), LayerState::Attn { k, v, ik }) => {
                    self.attn_decode_step(a, &cur_h, pos_buf, valid_buf, k, v, ik.as_ref(), idx_scores, sparse_bucket)?
                }
                _ => return Err(fe(format!("блок {bi}: состояние не того типа"))),
            };

            let attn_coef = blk.attn_port.coef.as_ref().expect("запись");
            let next_blk = self.blocks.get(bi + 1);
            if let (Some(port), Some(norm)) = (&blk.ffn_port, &blk.ffn_norm) {
                let hf = kern::wide_write_read(&x, &y, None, attn_coef, &port.read, Some(norm), eps, ACT)?;
                let coef = port.coef.as_ref().expect("запись");
                let (u1, u2) = match &blk.ffn {
                    FfnW::Dense { w1, w2 } => {
                        let a1 = w1.forward(&hf)?;
                        let z = w2.forward(&kern::relu2c(&a1, c.clamp, ACT)?)?;
                        (z, None)
                    }
                    FfnW::Moe { moe, down, lat_norm, up, sh_w1, sh_w2, .. } => {
                        let sc = cur_sc.as_ref().expect("вход роутера");
                        let shared = sh_w2.forward(&kern::relu2c(&sh_w1.forward(&hf)?, c.clamp, ACT)?)?;
                        let lat = down.forward(sc)?;
                        let routed = match zc_handle {
                            Some(handle) => {
                                let (rows, wts) = moe.zc_finish_rows(&lat, handle)?;
                                let normed = kern::moe_reduce_norm(&rows, &wts, lat_norm, 1, c.moe.top_k, eps, ACT)?;
                                up.forward(&normed)?
                            }
                            None => {
                                let r = moe.forward_routed(&lat, Some(sc))?;
                                up.forward(&kern::rms(&r, Some(lat_norm), eps, ACT)?)?
                            }
                        };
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
                } else {
                    final_h = Some(kern::wide_write_read(&x, &u1, u2.as_ref(), coef, &self.readout, Some(&self.norm), eps, ACT)?);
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
            } else {
                final_h = Some(kern::wide_write_read(&x, &y, None, attn_coef, &self.readout, Some(&self.norm), eps, ACT)?);
            }
        }

        let h = final_h.expect("финальное чтение");
        self.logits_into(&h, logits_buf)
    }

    #[allow(clippy::too_many_arguments)]
    fn attn_decode_step(
        &self,
        a: &Attn,
        h: &Tensor,
        pos_buf: &Tensor,
        valid_buf: &Tensor,
        kc: &mut Tensor,
        vc: &mut Tensor,
        ik: Option<&Tensor>,
        idx_scores: Option<&Tensor>,
        sparse_bucket: usize,
    ) -> R<Tensor> {
        let c = &self.config;
        let (nh, hd) = (c.heads, c.head_dim);
        let q = kern::to(&a.wq.forward(h)?, ACT)?;
        let k = a.wk.forward(h)?;
        let v = a.wv.forward(h)?;
        if let (Some(ix), Some(ik), Some(d)) = (&a.indexer, ik, &c.dsa) {
            let kx = kern::layernorm(&ix.wk.forward(h)?, &ix.k_norm_w, &ix.k_norm_b, d.norm_eps, DType::F32)?;
            kern::cache_put_kv(&k, kc, &v, vc, pos_buf, Some((&kx, ik)))?;
            if sparse_bucket > 0 {
                let topk = self.opts.topk_override.unwrap_or(d.topk);
                let scores_buf = idx_scores.ok_or_else(|| fe("нет idx_scores_buf для sparse decode"))?;
                let qn = kern::layernorm(h, &ix.q_norm_w, &ix.q_norm_b, d.norm_eps, ACT)?;
                let qx = kern::to(&ix.wq_b.forward(&qn)?, DType::F32)?.reshape(vec![1, d.heads, d.head_dim]).map_err(fe)?;
                let wscale = 1.0 / ((d.head_dim as f32).sqrt() * (d.heads as f32).sqrt());
                let wx = kern::contig(&kern::to(&ix.wproj.forward(h)?, DType::F32)?.mul_scalar(wscale).map_err(fe)?)?;
                kern::idx_score_into(&kern::contig(&qx)?, &wx, ik, pos_buf, scores_buf, sparse_bucket)?;
                let sel = kern::contig(&scores_buf.topk_wide(valid_buf, topk).map_err(fe)?)?;
                let q3 = kern::contig(&q.reshape(vec![1, nh, hd]).map_err(fe)?)?;
                let o = kern::sparse_attn(&q3, kc, vc, &sel, 1.0 / (hd as f32).sqrt())?;
                return a.wo.forward(&o.reshape(vec![1, nh * hd]).map_err(fe)?);
            }
        } else {
            kern::cache_put_kv(&k, kc, &v, vc, pos_buf, None)?;
        }
        let o = kern::mqa_decode(&q, kc, vc, pos_buf, nh, 1.0 / (hd as f32).sqrt())?;
        a.wo.forward(&o)
    }

    fn logits_into(&self, hidden: &Tensor, out: &mut Tensor) -> R<()> {
        self.lm_head.forward_f32_into(hidden, out)
    }
}
