use crate::config::SamplingStage;

pub struct StageRng {
    state: u64,
}

impl StageRng {
    pub fn new(seed: u64) -> Self {
        Self {
            state: seed.wrapping_add(0x9E37_79B9_7F4A_7C15),
        }
    }

    pub fn next_f32(&mut self) -> f32 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        ((z >> 40) as f32) * (1.0 / ((1u32 << 24) as f32))
    }
}

pub fn truncated_distribution(
    indices: &[u32],
    values: &[f32],
    recent_indices: &[usize],
    cfg: SamplingStage,
) -> Vec<(usize, f32)> {
    let mut pairs: Vec<(usize, f32)> = Vec::with_capacity(indices.len());
    let win_start = if cfg.window > 0 {
        recent_indices.len().saturating_sub(cfg.window)
    } else {
        recent_indices.len()
    };
    let recent = &recent_indices[win_start..];
    for (&idx_u32, &raw_v) in indices.iter().zip(values.iter()) {
        if idx_u32 == u32::MAX || !raw_v.is_finite() {
            continue;
        }
        let idx = idx_u32 as usize;
        let mut v = raw_v;
        if cfg.window > 0 && cfg.penalty != 1.0 && !recent.is_empty() {
            for &r in recent {
                if r == idx {
                    v = if v > 0.0 { v / cfg.penalty } else { v * cfg.penalty };
                }
            }
        }
        pairs.push((idx, v));
    }
    if pairs.is_empty() {
        return vec![(0, 1.0)];
    }
    pairs.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
    if cfg.temperature <= 1e-5 {
        return vec![(pairs[0].0, 1.0)];
    }
    if cfg.top_k > 0 && cfg.top_k < pairs.len() {
        pairs.truncate(cfg.top_k);
    }
    let inv_t = 1.0 / cfg.temperature;
    let max_v = pairs[0].1 * inv_t;
    let mut probs: Vec<(usize, f32)> = Vec::with_capacity(pairs.len());
    let mut sum = 0.0f32;
    for &(idx, val) in &pairs {
        let p = (val * inv_t - max_v).exp();
        sum += p;
        probs.push((idx, p));
    }
    if sum <= 0.0 || !sum.is_finite() {
        return vec![(pairs[0].0, 1.0)];
    }
    let inv_sum = 1.0 / sum;
    for (_, p) in &mut probs {
        *p *= inv_sum;
    }
    if cfg.top_p < 1.0 {
        let mut cum = 0.0f32;
        let mut keep = 0usize;
        for &(_, p) in &probs {
            cum += p;
            keep += 1;
            if cum >= cfg.top_p {
                break;
            }
        }
        probs.truncate(keep.max(1));
        let new_sum: f32 = probs.iter().map(|(_, p)| *p).sum();
        if new_sum > 0.0 {
            let inv = 1.0 / new_sum;
            for (_, p) in &mut probs {
                *p *= inv;
            }
        }
    }
    probs
}

pub fn sample_from_dist(probs: &[(usize, f32)], rng: &mut StageRng) -> usize {
    if probs.is_empty() {
        return 0;
    }
    let r = rng.next_f32();
    let mut acc = 0.0f32;
    for &(idx, p) in probs {
        acc += p;
        if r <= acc {
            return idx;
        }
    }
    probs[probs.len() - 1].0
}

pub fn prob_of(dist: &[(usize, f32)], target: usize) -> f32 {
    dist.iter()
        .find(|&&(idx, _)| idx == target)
        .map(|&(_, p)| p)
        .unwrap_or(0.0)
}

pub fn sample_residual(p_dist: &[(usize, f32)], q_dist: &[(usize, f32)], rng: &mut StageRng) -> usize {
    let mut residual: Vec<(usize, f32)> = Vec::with_capacity(p_dist.len());
    let mut sum = 0.0f32;
    for &(idx, p) in p_dist {
        let q = prob_of(q_dist, idx);
        let d = (p - q).max(0.0);
        if d > 0.0 {
            residual.push((idx, d));
            sum += d;
        }
    }
    if sum <= 1e-9 || residual.is_empty() {
        return sample_from_dist(p_dist, rng);
    }
    let inv = 1.0 / sum;
    for (_, v) in &mut residual {
        *v *= inv;
    }
    sample_from_dist(&residual, rng)
}

pub fn sample_candidates(
    indices: &[u32],
    values: &[f32],
    recent_indices: &[usize],
    cfg: SamplingStage,
    rng: &mut StageRng,
) -> usize {
    let probs = truncated_distribution(indices, values, recent_indices, cfg);
    sample_from_dist(&probs, rng)
}
