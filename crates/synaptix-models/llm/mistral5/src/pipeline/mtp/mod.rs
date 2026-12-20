use synaptix_core::dtype::DType;
use synaptix_core::grad::no_grad;
use synaptix_core::tensor::Tensor;
use synaptix_llm_common::generate::{GenerationConfig, StreamSink, TokenSampler};

use crate::kern;

use super::session::Mistral5Session;
use super::{Mistral5Pipeline, PipelineError};

impl Mistral5Pipeline {
    pub(crate) fn mtp_active(&self) -> bool {
        self.model.has_mtp() && self.mtp_depth > 0
    }

    pub(crate) fn draft(&self, s: &mut Mistral5Session, next: &[u32], h: &Tensor, p0: usize) -> Result<Vec<u32>, PipelineError> {
        let mut out = Vec::with_capacity(self.mtp_depth);
        let hm = no_grad(|| self.model.mtp_forward(next, h, p0, &mut s.cache))?;
        let mut last = kern::contig(&hm.narrow(0, next.len() - 1, 1).map_err(kern::fe)?)?;
        let mut pos = p0 + next.len();
        for j in 0..self.mtp_depth {
            let tok = argmax(&no_grad(|| self.model.logits(&last))?)?;
            out.push(tok);
            if j + 1 == self.mtp_depth || pos + 1 >= s.cache.max_seq {
                break;
            }
            last = no_grad(|| self.model.mtp_forward(&[tok], &last, pos, &mut s.cache))?;
            pos += 1;
        }
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn decode_mtp(
        &self,
        s: &mut Mistral5Session,
        first: u32,
        last_h: &Tensor,
        sampler: &mut TokenSampler,
        eos: &std::collections::HashSet<u32>,
        cfg: &GenerationConfig,
        sink: &mut dyn StreamSink,
        out: &mut Vec<u32>,
    ) -> Result<(), PipelineError> {
        let mut x = first;
        out.push(x);
        if !sink.on_token(x) || eos.contains(&x) || out.len() >= cfg.max_new_tokens {
            return Ok(());
        }
        let mut n = s.cache.seq_len();
        let mut drafts = self.draft(s, &[x], last_h, n - 1).map_err(|e| PipelineError::Tokenize(format!("драфт: {e}")))?;
        'gen: loop {
            let room = s.cache.max_seq.saturating_sub(n + 1);
            drafts.truncate(room.min(cfg.max_new_tokens - out.len()));
            let mut feed = vec![x];
            feed.extend_from_slice(&drafts);
            let (hid, cap) = no_grad(|| self.model.forward_spec(&feed, &mut s.cache)).map_err(|e| PipelineError::Tokenize(format!("проверка: {e}")))?;
            let lg = no_grad(|| self.model.logits(&hid))?;
            let mut new = Vec::with_capacity(feed.len());
            for j in 0..feed.len() {
                let row = kern::contig(&lg.narrow(0, j, 1).map_err(kern::fe)?)?;
                let y = sampler.sample(&row)?;
                new.push(y);
                if j >= drafts.len() || y != drafts[j] {
                    break;
                }
            }
            let keep = new.len();
            self.model.spec_commit(&mut s.cache, cap, keep).map_err(|e| PipelineError::Tokenize(format!("откат: {e}")))?;
            for &y in &new {
                out.push(y);
                if !sink.on_token(y) || eos.contains(&y) || out.len() >= cfg.max_new_tokens {
                    break 'gen;
                }
            }
            if n + keep + 1 >= s.cache.max_seq {
                break;
            }
            let rows = kern::contig(&hid.narrow(0, 0, keep).map_err(kern::fe)?)?;
            drafts = self.draft(s, &new, &rows, n)?;
            n += keep;
            x = *new.last().expect("хотя бы один токен");
        }
        Ok(())
    }
}

fn argmax(logits: &Tensor) -> Result<u32, PipelineError> {
    let n = logits.numel();
    if logits.device().is_cuda() && n > 1 {
        let row = logits
            .flatten_all()
            .and_then(|t| t.to_dtype(DType::F32))
            .and_then(|t| t.reshape(vec![1, n]))
            .map_err(|e| PipelineError::Model(kern::fe(e)))?;
        let valid = Tensor::from_vec(vec![n as u32], vec![1], logits.device()).map_err(|e| PipelineError::Model(kern::fe(e)))?;
        let id = row
            .topk_wide(&valid, 1)
            .and_then(|t| t.flatten_all())
            .and_then(|t| t.to_vec1::<u32>())
            .map_err(|e| PipelineError::Model(kern::fe(e)))?;
        return Ok(id[0]);
    }
    let v = logits.flatten_all().and_then(|t| t.to_vec1::<f32>()).map_err(|e| PipelineError::Model(kern::fe(e)))?;
    Ok(v.iter().enumerate().fold((0usize, f32::NEG_INFINITY), |b, (i, &x)| if x > b.1 { (i, x) } else { b }).0 as u32)
}
