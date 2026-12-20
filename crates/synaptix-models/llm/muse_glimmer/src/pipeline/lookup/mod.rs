use synaptix_core::tensor::Tensor;
use synaptix_llm_common::generate::argmax_rows_gpu;

use super::{GenerationConfig, GenerationStats, LookupStats, MusePipeline, PipelineError, StreamSink};

const LOOKUP_NGRAM: usize = 3;
const LOOKUP_SPAN: usize = 12;

fn lookup_draft(ids: &[u32], max_ngram: usize, span: usize) -> Vec<u32> {
    if span == 0 || ids.len() < 2 {
        return Vec::new();
    }
    for n in (1..=max_ngram.min(ids.len() - 1)).rev() {
        let needle = &ids[ids.len() - n..];
        let hay_end = ids.len() - 1;
        let mut i = hay_end;
        while i >= n {
            let start = i - n;
            if &ids[start..i] == needle {
                let cont_start = i;
                let cont_end = (cont_start + span).min(ids.len());
                if cont_end > cont_start {
                    return ids[cont_start..cont_end].to_vec();
                }
                break;
            }
            i -= 1;
        }
    }
    Vec::new()
}

impl MusePipeline {
    pub fn generate_lookup_streaming(
        &self,
        prompt_ids: &[u32],
        gen_cfg: GenerationConfig,
        sink: &mut dyn StreamSink,
    ) -> Result<(Vec<u32>, GenerationStats, LookupStats), PipelineError> {
        let l = self.maybe_prepend_bos(prompt_ids).len();
        let ctx = gen_cfg.max_seq.unwrap_or(l + gen_cfg.max_new_tokens + 1);
        let mut kv = self
            .model
            .make_kv_cache(1, ctx.max(2))
            .map_err(|e| PipelineError::Forward(e.to_string()))?;
        self.generate_lookup_inner(&mut kv, prompt_ids, gen_cfg, sink)
    }

    pub fn generate_lookup_resume(
        &self,
        kv: &mut synaptix_llm_common::KvCache,
        prompt_ids: &[u32],
        gen_cfg: GenerationConfig,
        sink: &mut dyn StreamSink,
    ) -> Result<(Vec<u32>, GenerationStats, LookupStats), PipelineError> {
        self.generate_lookup_inner(kv, prompt_ids, gen_cfg, sink)
    }

    fn generate_lookup_inner(
        &self,
        kv: &mut synaptix_llm_common::KvCache,
        prompt_ids: &[u32],
        gen_cfg: GenerationConfig,
        sink: &mut dyn StreamSink,
    ) -> Result<(Vec<u32>, GenerationStats, LookupStats), PipelineError> {
        use synaptix_core::grad::no_grad;

        if prompt_ids.is_empty() {
            return Err(PipelineError::Tokenize("empty prompt".into()));
        }
        let cfg = self.prepare_cfg(gen_cfg);
        if cfg.temperature > 0.0 {
            return Err(PipelineError::Model(
                "lookup-декод реализован для greedy (--temperature 0)".into(),
            ));
        }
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

        let t0 = std::time::Instant::now();
        let chunk = cfg.prefill_batch.max(1);
        let prefix = kv.seq_len.min(l.saturating_sub(1));
        kv.seq_len = prefix;
        let mut off = prefix;
        let mut logits_opt = None;
        while off < l {
            if sink.interrupted() {
                return Err(PipelineError::Forward(synaptix_llm_common::INTERRUPTED.into()));
            }
            let end = (off + chunk).min(l);
            let part = Tensor::from_vec(prompt[off..end].to_vec(), vec![1usize, end - off], device)
                .map_err(|e| PipelineError::Forward(e.to_string()))?;
            let lg = no_grad(|| self.model.forward(&part, &mut *kv))
                .map_err(|e| PipelineError::Forward(e.to_string()))?;
            logits_opt = Some(lg);
            synaptix_llm_common::prefill_progress::add(end - off);
            off = end;
        }
        let logits = logits_opt.ok_or_else(|| PipelineError::Forward("empty prefill".into()))?;
        let prefill_ms = t0.elapsed().as_millis();

        let mut all_ids: Vec<u32> = prompt.clone();
        let mut out: Vec<u32> = Vec::with_capacity(cfg.max_new_tokens);
        let first = argmax_rows_gpu(&logits).map_err(PipelineError::from)?[0];
        out.push(first);
        all_ids.push(first);
        let cancelled = !sink.on_token(first);

        let dec_t0 = std::time::Instant::now();
        let stats = if cancelled {
            LookupStats::default()
        } else {
            self.lookup_loop(&mut *kv, &mut all_ids, &mut out, &cfg, &eos, sink)?
        };
        let decode_ms = dec_t0.elapsed().as_millis();
        let new_tokens = out.len();
        Ok((
            out,
            GenerationStats { prompt_tokens: l, new_tokens, prefill_ms, decode_ms },
            stats,
        ))
    }

    pub(super) fn lookup_loop(
        &self,
        kv: &mut synaptix_llm_common::KvCache,
        all_ids: &mut Vec<u32>,
        out: &mut Vec<u32>,
        cfg: &GenerationConfig,
        eos: &std::collections::HashSet<u32>,
        sink: &mut dyn StreamSink,
    ) -> Result<LookupStats, PipelineError> {
        use synaptix_core::grad::no_grad;
        let device = self.model.device;
        let mut stats = LookupStats::default();
        let mut cancelled = false;
        'outer: while !cancelled && out.len() < cfg.max_new_tokens {
            let cur = *out.last().unwrap();
            if eos.contains(&cur) {
                break;
            }
            let pos = kv.seq_len;
            if pos + 1 > kv.max_seq {
                break;
            }
            let budget = (cfg.max_new_tokens - out.len()).min(kv.max_seq - pos - 1);
            let draft = lookup_draft(all_ids, LOOKUP_NGRAM, LOOKUP_SPAN.min(budget));
            let mut chunk_ids = Vec::with_capacity(1 + draft.len());
            chunk_ids.push(cur);
            chunk_ids.extend_from_slice(&draft);
            let s = chunk_ids.len();
            let t = Tensor::from_vec(chunk_ids, vec![1usize, s], device)
                .map_err(|e| PipelineError::Forward(e.to_string()))?;
            let hidden = no_grad(|| self.model.forward_trunk(&t, kv))
                .map_err(|e| PipelineError::Forward(e.to_string()))?;
            let lg = self
                .model
                .heads_all(&hidden)
                .map_err(|e| PipelineError::Forward(e.to_string()))?;
            let preds = argmax_rows_gpu(&lg).map_err(PipelineError::from)?;
            stats.steps += 1;
            stats.drafted += draft.len();

            let mut accepted = 0usize;
            while accepted < draft.len() && preds[accepted] == draft[accepted] {
                accepted += 1;
            }
            stats.accepted += accepted;
            kv.seq_len = pos + 1 + accepted;

            for &tok in preds.iter().take(accepted + 1) {
                out.push(tok);
                all_ids.push(tok);
                cancelled = !sink.on_token(tok);
                if cancelled || out.len() >= cfg.max_new_tokens || eos.contains(&tok) {
                    break 'outer;
                }
            }
        }
        Ok(stats)
    }
}
