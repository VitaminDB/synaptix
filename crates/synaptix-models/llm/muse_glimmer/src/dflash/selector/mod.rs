use synaptix_llm_common::weights::QLinear;

pub(crate) struct Selector {
    pub pred: Vec<u16>,
    pub succ: Vec<u16>,
    pub proj: QLinear,
    pub rank: usize,
    pub top_k: usize,
}

#[inline]
fn bf16_at(v: &[u16], i: usize) -> f32 {
    f32::from_bits((v[i] as u32) << 16)
}

impl Selector {
    pub fn greedy_path(&self, ids: &[u32], unary: &[f32], hp: &[f32], anchor: u32, slots: usize) -> Vec<u32> {
        let (k, r) = (self.top_k, self.rank);
        let mut path = Vec::with_capacity(slots);
        let mut prev = anchor;
        let mut w = vec![0.0f32; r];
        for e in 0..slots {
            let ao = prev as usize * r;
            for j in 0..r {
                w[j] = bf16_at(&self.pred, ao + j) * hp[e * r + j];
            }
            let mut best = (f32::NEG_INFINITY, 0usize);
            for c in 0..k {
                let bo = ids[e * k + c] as usize * r;
                let mut dot = 0.0f32;
                for j in 0..r {
                    dot += w[j] * bf16_at(&self.succ, bo + j);
                }
                let s = unary[e * k + c] + dot;
                if s > best.0 {
                    best = (s, c);
                }
            }
            prev = ids[e * k + best.1];
            path.push(prev);
        }
        path
    }

    #[allow(clippy::too_many_arguments)]
    pub fn sample_path(
        &self,
        ids: &[u32],
        unary: &[f32],
        hp: &[f32],
        anchor: u32,
        slots: usize,
        logit_softcap: Option<f32>,
        temperature: f32,
        top_p: f32,
        next_u: &mut dyn FnMut() -> f32,
    ) -> (Vec<u32>, Vec<Vec<(u32, f32)>>) {
        let (k, r) = (self.top_k, self.rank);
        let inv_t = 1.0 / temperature.max(1e-6);
        let mut path = Vec::with_capacity(slots);
        let mut q_list = Vec::with_capacity(slots);
        let mut prev = anchor;
        let mut w = vec![0.0f32; r];
        let mut scores = vec![0.0f32; k];
        for e in 0..slots {
            let ao = prev as usize * r;
            for j in 0..r {
                w[j] = bf16_at(&self.pred, ao + j) * hp[e * r + j];
            }
            let mut mx = f32::NEG_INFINITY;
            for c in 0..k {
                let bo = ids[e * k + c] as usize * r;
                let mut dot = 0.0f32;
                for j in 0..r {
                    dot += w[j] * bf16_at(&self.succ, bo + j);
                }
                let mut s = unary[e * k + c] + dot;
                if let Some(cap) = logit_softcap {
                    s = cap * (s / cap).tanh();
                }
                s *= inv_t;
                scores[c] = s;
                if s > mx {
                    mx = s;
                }
            }
            let mut sum = 0.0f32;
            let mut entries: Vec<(u32, f32)> = Vec::with_capacity(k);
            for c in 0..k {
                let v = if scores[c].is_finite() { (scores[c] - mx).exp() } else { 0.0 };
                sum += v;
                entries.push((ids[e * k + c], v));
            }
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
            let mut chosen = entries.first().map(|(id, _)| *id).unwrap_or(ids[e * k]);
            for &(id, p) in &entries {
                acc += p;
                if u <= acc {
                    chosen = id;
                    break;
                }
            }
            prev = chosen;
            path.push(chosen);
            q_list.push(entries);
        }
        (path, q_list)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use synaptix_core::device::Device;
    use synaptix_core::dtype::DType;
    use synaptix_core::tensor::Tensor;
    use synaptix_llm_common::generate::{GenerationConfig, SparseOrDenseProbs, TokenSampler};

    #[test]
    fn selector_walks_transitions() {
        let bf = |x: f32| (x.to_bits() >> 16) as u16;
        let sel = Selector {
            pred: [0.0, 1.0, 0.0, 0.0].map(bf).to_vec(),
            succ: [0.0, 0.0, 0.0, 1.0].map(bf).to_vec(),
            proj: QLinear::Dense(
                synaptix_nn::linear::Linear::new(
                    Tensor::zeros(vec![1, 1], DType::F32, Device::Cpu).unwrap(),
                    None,
                )
                .unwrap(),
            ),
            rank: 1,
            top_k: 2,
        };
        let ids = [0u32, 1, 2, 3];
        let unary = [0.0f32, 1.0, 1.0, 0.5];
        let hp = [1.0f32, 5.0];
        assert_eq!(sel.greedy_path(&ids, &unary, &hp, 0, 2), vec![1, 3]);
    }

    #[test]
    fn rejection_sampling_matches_target_distribution() {
        let cases: Vec<(Vec<(u32, f32)>, Vec<(u32, f32)>)> = vec![
            (
                vec![(0, 0.65), (1, 0.20), (2, 0.10), (3, 0.05)],
                vec![(0, 0.50), (1, 0.35), (2, 0.10), (3, 0.05)],
            ),
            (
                vec![(0, 0.25), (1, 0.25), (2, 0.25), (3, 0.25)],
                vec![(0, 0.70), (1, 0.15), (2, 0.10), (3, 0.05)],
            ),
            (
                vec![(0, 0.30), (1, 0.30), (2, 0.25), (3, 0.15)],
                vec![(0, 0.60), (1, 0.40)],
            ),
        ];
        let n_draws = 50_000usize;
        for (ci, (p_vec, q_vec)) in cases.iter().enumerate() {
            let mut cfg = GenerationConfig::default();
            cfg.seed = 42 + ci as u64;
            let mut sampler = TokenSampler::new(&cfg, &[]);
            let p_sparse = SparseOrDenseProbs::Sparse(p_vec.clone());
            let mut counts = [0usize; 4];
            for _ in 0..n_draws {
                let u = sampler.uniform();
                let mut acc = 0.0f32;
                let mut draft = q_vec[0].0;
                for &(id, pr) in q_vec {
                    acc += pr;
                    if u <= acc {
                        draft = id;
                        break;
                    }
                }
                let (tok, _) = sampler.decide_speculative(&p_sparse, draft, q_vec);
                counts[tok as usize] += 1;
            }
            let tv: f32 = 0.5
                * p_vec
                    .iter()
                    .map(|&(id, pr)| (counts[id as usize] as f32 / n_draws as f32 - pr).abs())
                    .sum::<f32>();
            assert!(tv < 0.015, "case {ci}: TV={tv} exceeds 0.015");
        }
    }
}
