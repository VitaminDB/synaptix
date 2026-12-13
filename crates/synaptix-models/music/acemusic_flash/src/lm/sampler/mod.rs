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

pub fn sample_logits(
    logits: &mut [f32],
    recent_indices: &[usize],
    cfg: SamplingStage,
    rng: &mut StageRng,
) -> usize {
    if cfg.window > 0 && cfg.penalty != 1.0 && !recent_indices.is_empty() {
        let start = recent_indices.len().saturating_sub(cfg.window);
        for &idx in &recent_indices[start..] {
            if idx < logits.len() {
                let v = logits[idx];
                logits[idx] = if v > 0.0 { v / cfg.penalty } else { v * cfg.penalty };
            }
        }
    }

    if cfg.temperature <= 1e-5 {
        return argmax(logits);
    }

    let inv_t = 1.0 / cfg.temperature;
    let k = if cfg.top_k == 0 || cfg.top_k >= logits.len() {
        logits.len()
    } else {
        cfg.top_k
    };

    let mut pairs: Vec<(usize, f32)> = logits
        .iter()
        .enumerate()
        .filter(|(_, v)| v.is_finite())
        .map(|(i, &v)| (i, v * inv_t))
        .collect();
    if pairs.is_empty() {
        return 0;
    }
    if k < pairs.len() {
        pairs.select_nth_unstable_by(k - 1, |a, b| b.1.total_cmp(&a.1));
        pairs.truncate(k);
    }
    pairs.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));

    let max_v = pairs[0].1;
    let mut probs: Vec<(usize, f32)> = Vec::with_capacity(pairs.len());
    let mut sum = 0.0f32;
    for &(idx, val) in &pairs {
        let p = (val - max_v).exp();
        sum += p;
        probs.push((idx, p));
    }
    if sum <= 0.0 || !sum.is_finite() {
        return pairs[0].0;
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

    let r = rng.next_f32();
    let mut acc = 0.0f32;
    for &(idx, p) in &probs {
        acc += p;
        if r <= acc {
            return idx;
        }
    }
    probs[probs.len() - 1].0
}

fn argmax(logits: &[f32]) -> usize {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i
}
