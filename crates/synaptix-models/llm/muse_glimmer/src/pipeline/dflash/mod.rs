use synaptix_core::tensor::Tensor;
use synaptix_llm_common::generate::{argmax_rows_gpu, TokenSampler};

use super::{GenerationConfig, GenerationStats, LookupStats, MusePipeline, PipelineError, StreamSink};

const DFLASH_DEFAULT_SPAN: usize = 7;

impl MusePipeline {
    pub fn has_dflash(&self) -> bool {
        self.dflash.is_some()
    }

    pub fn make_dflash_caches(
        &self,
        ctx_tokens: usize,
    ) -> Result<(synaptix_llm_common::KvCache, crate::dflash::DFlashCache), PipelineError> {
        let dflash = self
            .dflash
            .as_ref()
            .ok_or_else(|| PipelineError::Model("DFlash-драфтер не загружен".into()))?;
        let kv = self
            .model
            .make_kv_cache(1, ctx_tokens.max(2))
            .map_err(|e| PipelineError::Forward(e.to_string()))?;
        let dcache = dflash
            .make_cache()
            .map_err(|e| PipelineError::Forward(e.to_string()))?;
        Ok((kv, dcache))
    }

    pub fn generate_dflash_streaming(
        &self,
        prompt_ids: &[u32],
        gen_cfg: GenerationConfig,
        sink: &mut dyn StreamSink,
    ) -> Result<(Vec<u32>, GenerationStats, LookupStats), PipelineError> {
        let l = self.maybe_prepend_bos(prompt_ids).len();
        let ctx = gen_cfg
            .max_seq
            .unwrap_or(l + gen_cfg.max_new_tokens + 1);
        let (mut kv, mut dcache) = self.make_dflash_caches(ctx)?;
        self.generate_dflash_inner(&mut kv, &mut dcache, prompt_ids, gen_cfg, sink)
    }

    pub fn generate_dflash_resume(
        &self,
        kv: &mut synaptix_llm_common::KvCache,
        dcache: &mut crate::dflash::DFlashCache,
        prompt_ids: &[u32],
        gen_cfg: GenerationConfig,
        sink: &mut dyn StreamSink,
    ) -> Result<(Vec<u32>, GenerationStats, LookupStats), PipelineError> {
        self.generate_dflash_inner(kv, dcache, prompt_ids, gen_cfg, sink)
    }

    fn generate_dflash_inner(
        &self,
        kv: &mut synaptix_llm_common::KvCache,
        dcache: &mut crate::dflash::DFlashCache,
        prompt_ids: &[u32],
        gen_cfg: GenerationConfig,
        sink: &mut dyn StreamSink,
    ) -> Result<(Vec<u32>, GenerationStats, LookupStats), PipelineError> {
        use synaptix_core::grad::no_grad;

        let dflash = self
            .dflash
            .as_ref()
            .ok_or_else(|| PipelineError::Model("DFlash-драфтер не загружен".into()))?;
        if prompt_ids.is_empty() {
            return Err(PipelineError::Tokenize("empty prompt".into()));
        }
        let cfg = self.prepare_cfg(gen_cfg);
        let device = self.model.device;
        let prompt = self.maybe_prepend_bos(prompt_ids);
        let l = prompt.len();
        if l > kv.max_seq {
            return Err(PipelineError::Forward(format!(
                "промпт {l} ток не влезает в KV-кэш на {} ток",
                kv.max_seq
            )));
        }
        let eos = synaptix_llm_common::generate::eos_set(&cfg);
        let taps = dflash.config.target_layer_ids.clone();
        let draft_len = DFLASH_DEFAULT_SPAN.min(dflash.config.draft_len());

        let t0 = std::time::Instant::now();
        let chunk = cfg.prefill_batch.max(1);
        let prefix = kv.seq_len.min(l.saturating_sub(1));
        kv.seq_len = prefix;
        if prefix == 0 {
            dcache.reset();
        }
        let mut off = prefix;
        let mut last_hidden: Option<Tensor> = None;
        let mut tap_chunks: Vec<Vec<Tensor>> = vec![Vec::new(); taps.len()];
        let keep_from = if l.saturating_sub(prefix) > dflash.config.sliding_window {
            let kf = l - dflash.config.sliding_window;
            dcache.skip_to(kf);
            kf
        } else {
            prefix
        };
        let ctx_pos0 = keep_from;
        while off < l {
            if sink.interrupted() {
                return Err(PipelineError::Forward(synaptix_llm_common::INTERRUPTED.into()));
            }
            let end = (off + chunk).min(l);
            let part = Tensor::from_vec(prompt[off..end].to_vec(), vec![1usize, end - off], device)
                .map_err(|e| PipelineError::Forward(e.to_string()))?;
            let (h, tapped) = no_grad(|| self.model.forward_trunk_tapped(&part, &mut *kv, &taps))
                .map_err(|e| PipelineError::Forward(e.to_string()))?;
            if end > keep_from {
                let skip = keep_from.saturating_sub(off);
                let take = end - off - skip;
                for (slot, t) in tap_chunks.iter_mut().zip(tapped.into_iter()) {
                    let piece = if skip > 0 {
                        t.narrow(1, skip, take)
                            .and_then(|x| x.contiguous())
                            .map_err(|e| PipelineError::Forward(e.to_string()))?
                    } else {
                        t
                    };
                    slot.push(piece);
                }
            }
            last_hidden = Some(h);
            synaptix_llm_common::prefill_progress::add(end - off);
            off = end;
        }
        let hidden = last_hidden.ok_or_else(|| PipelineError::Forward("empty prefill".into()))?;
        let mut ctx_pos = ctx_pos0;
        let mut ctx_taps: Vec<Tensor> = tap_chunks
            .iter()
            .map(|parts| {
                if parts.len() == 1 {
                    Ok(parts[0].clone())
                } else {
                    let refs: Vec<&Tensor> = parts.iter().collect();
                    Tensor::cat(&refs, 1)
                }
            })
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| PipelineError::Forward(e.to_string()))?;
        let logits = self
            .model
            .head_at(&hidden, hidden.dims()[1] - 1)
            .map_err(|e| PipelineError::Forward(e.to_string()))?;
        let prefill_ms = t0.elapsed().as_millis();

        let pure_greedy = cfg.temperature <= 0.0
            && cfg.repetition_penalty == 1.0
            && cfg.presence_penalty == 0.0
            && cfg.frequency_penalty == 0.0;
        let mut sampler = TokenSampler::new(&cfg, &prompt);

        let mut out: Vec<u32> = Vec::with_capacity(cfg.max_new_tokens);
        let mut anchor = if pure_greedy {
            let tok = argmax_rows_gpu(&logits).map_err(PipelineError::from)?[0];
            sampler.commit(tok);
            tok
        } else {
            sampler.sample(&logits).map_err(PipelineError::from)?
        };
        out.push(anchor);
        let mut cancelled = !sink.on_token(anchor);
        let mut stats = LookupStats::default();

        let dec_t0 = std::time::Instant::now();
        'outer: while !cancelled && out.len() < cfg.max_new_tokens {
            if eos.contains(&anchor) {
                break;
            }
            let pos = kv.seq_len;
            if pos + 1 >= kv.max_seq {
                break;
            }
            let budget = (cfg.max_new_tokens - out.len()).min(kv.max_seq - pos - 1);
            if budget == 0 {
                break;
            }
            let span = draft_len.min(budget);

            let (draft, q_list) = no_grad(|| {
                let temp = if cfg.temperature > 0.0 { cfg.temperature } else { 0.0 };
                dflash.draft_sample(
                    &self.model,
                    &mut *dcache,
                    &ctx_taps,
                    ctx_pos,
                    anchor,
                    span,
                    temp,
                    cfg.top_p,
                    &mut || sampler.uniform(),
                )
            })
            .map_err(|e| PipelineError::Forward(format!("dflash draft: {e}")))?;

            stats.steps += 1;
            stats.drafted += draft.len();

            let mut chunk_ids = Vec::with_capacity(1 + draft.len());
            chunk_ids.push(anchor);
            chunk_ids.extend_from_slice(&draft);
            let s = chunk_ids.len();
            let t = Tensor::from_vec(chunk_ids, vec![1usize, s], device)
                .map_err(|e| PipelineError::Forward(e.to_string()))?;
            let (hh, tapped) = no_grad(|| self.model.forward_trunk_tapped(&t, &mut *kv, &taps))
                .map_err(|e| PipelineError::Forward(e.to_string()))?;
            let lg = self
                .model
                .heads_all(&hh)
                .map_err(|e| PipelineError::Forward(e.to_string()))?;

            let (accepted, emitted) = if pure_greedy {
                let preds = argmax_rows_gpu(&lg).map_err(PipelineError::from)?;
                let mut acc = 0usize;
                while acc < draft.len() && preds[acc] == draft[acc] {
                    acc += 1;
                }
                let em: Vec<u32> = preds.into_iter().take(acc + 1).collect();
                (acc, em)
            } else if cfg.temperature <= 0.0 {
                let mut acc = 0usize;
                let mut em = Vec::with_capacity(draft.len() + 1);
                for i in 0..draft.len() {
                    let row = lg
                        .narrow(0, i, 1)
                        .map_err(|e| PipelineError::Forward(e.to_string()))?;
                    let tok = sampler.sample(&row).map_err(PipelineError::from)?;
                    em.push(tok);
                    if tok == draft[i] {
                        acc += 1;
                    } else {
                        break;
                    }
                }
                if acc == draft.len() {
                    let row = lg
                        .narrow(0, draft.len(), 1)
                        .map_err(|e| PipelineError::Forward(e.to_string()))?;
                    let bonus = sampler.sample(&row).map_err(PipelineError::from)?;
                    em.push(bonus);
                }
                (acc, em)
            } else {
                let pf = sampler.prefilter_batch(&lg).map_err(PipelineError::from)?;
                let mut acc = 0usize;
                let mut em = Vec::with_capacity(draft.len() + 1);
                for i in 0..draft.len() {
                    let p = sampler
                        .row_probs(&lg, pf.as_ref(), i)
                        .map_err(PipelineError::from)?;
                    let (tok, ok) = sampler.decide_speculative(&p, draft[i], &q_list[i]);
                    sampler.commit(tok);
                    em.push(tok);
                    if ok {
                        acc += 1;
                    } else {
                        break;
                    }
                }
                if acc == draft.len() {
                    let p_bonus = sampler
                        .row_probs(&lg, pf.as_ref(), draft.len())
                        .map_err(PipelineError::from)?;
                    let bonus = sampler.sample_from_sparse_or_dense(&p_bonus);
                    sampler.commit(bonus);
                    em.push(bonus);
                }
                (acc, em)
            };

            stats.accepted += accepted;
            kv.seq_len = pos + 1 + accepted;

            let keep = accepted + 1;
            ctx_pos = pos;
            ctx_taps = tapped
                .iter()
                .map(|x| x.narrow(1, 0, keep).and_then(|y| y.contiguous()))
                .collect::<Result<Vec<_>, _>>()
                .map_err(|e| PipelineError::Forward(e.to_string()))?;

            for tok in emitted {
                out.push(tok);
                cancelled = !sink.on_token(tok);
                anchor = tok;
                if cancelled || out.len() >= cfg.max_new_tokens || eos.contains(&tok) {
                    break 'outer;
                }
            }
        }
        let decode_ms = dec_t0.elapsed().as_millis();
        let new_tokens = out.len();
        Ok((
            out,
            GenerationStats { prompt_tokens: l, new_tokens, prefill_ms, decode_ms },
            stats,
        ))
    }
}
