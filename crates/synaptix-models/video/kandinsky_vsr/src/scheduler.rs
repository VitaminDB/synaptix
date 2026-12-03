//! π-Flow (DX-политика, сетка) для дистиллированных чекпойнтов Kandinsky 6
//! (`PiflowScheduler`): модель на шаге выдаёт `n_grid` предсказаний скорости
//! `u_g`, между точками сетки политика интегрируется без сети. Все операции
//! линейны по `x` и `X0_g = x − σ·u_g` со скалярными весами, поэтому 128
//! подшагов сворачиваются на хосте в `x' = A·x − σ·Σ B_g·u_g`; скаляры
//! считаются в F32 в том же порядке, что у оригинала.

#[derive(Debug, Clone)]
pub struct PiflowConfig {
    pub shift: f32,
    pub n_grid: usize,
    pub eps: f32,
    pub final_step_size_scale: f32,
    pub num_policy_substeps: usize,
    pub num_train_timesteps: f32,
}

impl Default for PiflowConfig {
    fn default() -> Self {
        Self { shift: 5.0, n_grid: 10, eps: 1e-6, final_step_size_scale: 0.5, num_policy_substeps: 128, num_train_timesteps: 1000.0 }
    }
}

impl PiflowConfig {
    pub fn from_json(v: &serde_json::Value) -> Self {
        let d = Self::default();
        let f = |k: &str, def: f32| v.get(k).and_then(|x| x.as_f64()).map(|x| x as f32).unwrap_or(def);
        let u = |k: &str, def: usize| v.get(k).and_then(|x| x.as_u64()).map(|x| x as usize).unwrap_or(def);
        Self {
            shift: f("shift", d.shift),
            n_grid: u("n_grid", d.n_grid),
            eps: f("eps", d.eps),
            final_step_size_scale: f("final_step_size_scale", d.final_step_size_scale),
            num_policy_substeps: u("num_policy_substeps", d.num_policy_substeps),
            num_train_timesteps: f("num_train_timesteps", d.num_train_timesteps),
        }
    }
}

/// Один шаг: время модели и свёрнутые веса.
#[derive(Debug, Clone)]
pub struct PiflowStep {
    /// Время для модели (σ·1000).
    pub timestep: f32,
    pub sigma: f32,
    /// `x' = a·x − sigma·Σ b[g]·u_g`.
    pub a: f32,
    pub b: Vec<f32>,
}

fn shift_t(t: f32, shift: f32) -> f32 {
    shift * t / (1.0 + (shift - 1.0) * t)
}

/// Расписание на `steps` вычислений модели.
pub fn schedule(cfg: &PiflowConfig, steps: usize) -> Vec<PiflowStep> {
    let one_minus_final = 1.0 - cfg.final_step_size_scale;
    let segment = 1.0 / (steps as f32 - one_minus_final);
    let segments: Vec<f32> = (0..steps).map(|i| if i + 1 < steps { segment } else { segment * cfg.final_step_size_scale }).collect();
    let mut raws = Vec::with_capacity(steps);
    let mut raw = 1.0f32;
    for _ in 0..steps {
        raws.push(raw);
        raw = (raw - segment).max(cfg.eps);
    }
    let shift = cfg.shift;
    let unwarp = |s: f32| s / (shift + (1.0 - shift) * s);
    raws.iter()
        .zip(&segments)
        .map(|(&raw_src, &seg)| {
            let sigma_src = shift_t(raw_src, shift);
            // DXPolicy: границы сегмента — от σ источника.
            let p_raw_src = unwarp(sigma_src);
            let p_raw_dst = (p_raw_src - seg).max(0.0);
            let seg_size = (p_raw_src - p_raw_dst).max(cfg.eps);
            // Rollout: от raw_src до max(raw_src − seg, eps).
            let raw_end = (raw_src - seg).max(cfg.eps);
            let delta = raw_src - raw_end;
            let nsub = ((delta * cfg.num_policy_substeps as f32).round() as usize).max(1);
            let sub = delta / nsub as f32;
            let n = cfg.n_grid;
            let (mut a, mut c) = (1.0f32, vec![0f32; n]);
            let (mut raw_t, mut sigma_t) = (raw_src, sigma_src);
            for _ in 0..nsub {
                // x0 = линейная интерполяция X0 по сетке.
                let tt = ((unwarp(sigma_t) - p_raw_dst) / seg_size).clamp(0.0, 1.0) * (n - 1) as f32;
                let t0 = (tt.floor() as usize).min(n - 2);
                let (w0, w1) = ((t0 + 1) as f32 - tt, tt - t0 as f32);
                let raw_minus = (raw_t - sub).max(0.0);
                let sigma_minus = shift_t(raw_minus, shift);
                let k = (sigma_minus - sigma_t) / sigma_t.max(cfg.eps);
                // x += (x − x0)·k
                a *= 1.0 + k;
                for cg in c.iter_mut() {
                    *cg *= 1.0 + k;
                }
                c[t0] -= k * w0;
                c[t0 + 1] -= k * w1;
                raw_t = raw_minus;
                sigma_t = sigma_minus;
            }
            // X0_g = x − σ·u_g.
            let a_total = a + c.iter().sum::<f32>();
            PiflowStep { timestep: sigma_src * cfg.num_train_timesteps, sigma: sigma_src, a: a_total, b: c }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_step_schedule_matches_reference_times() {
        let s = schedule(&PiflowConfig::default(), 2);
        assert_eq!(s.len(), 2);
        assert!((s[0].timestep - 1000.0).abs() < 1e-3);
        // raw = 1 − 1/1.5 = 1/3 → σ = 5·(1/3)/(1 + 4/3) = 5/7.
        assert!((s[1].sigma - 5.0 / 7.0).abs() < 1e-5);
        // При одинаковых предсказаниях сетки (X0_g = X0) скорость (x − X0)/σ
        // интегрируется точно: x' = X0 + (x − X0)·σ_end/σ_src. В записи
        // x' = a·x − σ·Σb·u с u = (x − X0)/σ доля x равна a − Σb.
        for (i, st) in s.iter().enumerate() {
            let sigma_end = if i + 1 < s.len() { s[i + 1].sigma } else { super::shift_t((1.0f32 / 3.0 - 1.0 / 3.0).max(1e-6), 5.0) };
            let frac = st.a - st.b.iter().sum::<f32>();
            assert!((frac - sigma_end / st.sigma).abs() < 2e-3, "шаг {i}: {frac} против {}", sigma_end / st.sigma);
        }
    }
}
