//! Расписание Ideogram 4.6 dev (`scheduler.py`): логит-нормальное время с
//! центром, сдвинутым по площади картинки, и шаг Эйлера без CFG.
//!
//! «Время» здесь — доля данных: интегрирование идёт от `t ≈ 0` (шум) к
//! `t ≈ 1` (картинка), `z ← z + v·(s − t)`.

/// Обратная функция нормального распределения (Wichura, AS241 PPND16:
/// точность ~1e-16 — как `torch.special.ndtri` в float64).
pub fn ndtri(p: f64) -> f64 {
    if p <= 0.0 {
        return f64::NEG_INFINITY;
    }
    if p >= 1.0 {
        return f64::INFINITY;
    }
    let q = p - 0.5;
    if q.abs() <= 0.425 {
        let r = 0.180625 - q * q;
        let num = ((((((2.509_080_928_730_122_6e3 * r + 3.343_057_558_358_813e4) * r + 6.726_577_092_700_87e4) * r
            + 4.592_195_393_154_987e4)
            * r
            + 1.373_169_376_550_946e4)
            * r
            + 1.971_590_950_306_551_3e3)
            * r
            + 1.331_416_678_917_843_7e2)
            * r
            + 3.387_132_872_796_366_5;
        let den = ((((((5.226_495_278_852_854_5e3 * r + 2.872_908_573_572_194_3e4) * r + 3.930_789_580_009_271e4) * r
            + 2.121_379_430_158_659_7e4)
            * r
            + 5.394_196_021_424_751e3)
            * r
            + 6.871_870_074_920_579e2)
            * r
            + 4.231_333_070_160_091e1)
            * r
            + 1.0;
        return q * num / den;
    }
    let r0 = if q < 0.0 { p } else { 1.0 - p };
    let mut r = (-r0.ln()).sqrt();
    let val = if r <= 5.0 {
        r -= 1.6;
        let num = ((((((7.745_450_142_783_414e-4 * r + 2.272_384_498_926_918_4e-2) * r + 2.417_807_251_774_506e-1)
            * r
            + 1.270_458_252_452_368_4)
            * r
            + 3.647_848_324_763_204_5)
            * r
            + 5.769_497_221_460_691)
            * r
            + 4.630_337_846_156_545)
            * r
            + 1.423_437_110_749_683_5;
        let den = ((((((1.050_750_071_644_416_9e-9 * r + 5.475_938_084_995_345e-4) * r + 1.519_866_656_361_645_7e-2)
            * r
            + 1.481_039_764_274_800_8e-1)
            * r
            + 6.897_673_349_851e-1)
            * r
            + 1.676_384_830_183_803_8)
            * r
            + 2.053_191_626_637_758_8)
            * r
            + 1.0;
        num / den
    } else {
        r -= 5.0;
        let num = ((((((2.010_334_399_292_288_1e-7 * r + 2.711_555_568_743_487_6e-5) * r + 1.242_660_947_388_078_4e-3)
            * r
            + 2.653_218_952_657_612_4e-2)
            * r
            + 2.965_605_718_285_048_7e-1)
            * r
            + 1.784_826_539_917_291_3)
            * r
            + 5.463_784_911_164_114)
            * r
            + 6.657_904_643_501_103;
        let den = ((((((2.044_263_103_389_939_7e-15 * r + 1.421_511_758_316_445_9e-7) * r + 1.846_318_317_510_054_8e-5)
            * r
            + 7.868_691_311_456_133e-4)
            * r
            + 1.487_536_129_085_061_5e-2)
            * r
            + 1.369_298_809_227_358e-1)
            * r
            + 5.998_322_065_558_88e-1)
            * r
            + 1.0;
        num / den
    };
    if q < 0.0 {
        -val
    } else {
        val
    }
}

/// `LogitNormalSchedule`: `t ↦ clamp(1 − σ(mean + std·Φ⁻¹(t)))` в float64,
/// результат в f32.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LogitNormalSchedule {
    pub mean: f64,
    pub std: f64,
}

const LOGSNR_MIN: f64 = -15.0;
const LOGSNR_MAX: f64 = 18.0;

impl LogitNormalSchedule {
    /// `get_schedule_for_resolution`: центр сдвигается на
    /// `alpha·ln(пикселей / 512²)`.
    pub fn for_resolution(width: usize, height: usize, mu: f64, std: f64, alpha: f64) -> Self {
        let px = (width * height) as f64;
        Self { mean: mu + alpha * (px / (512.0 * 512.0)).ln(), std }
    }

    pub fn at(&self, t: f32) -> f32 {
        let z = ndtri(t as f64);
        let y = self.mean + self.std * z;
        let s = 1.0 / (1.0 + (-y).exp());
        let t_ = 1.0 - s;
        let t_min = 1.0 / (1.0 + (0.5 * LOGSNR_MAX).exp());
        let t_max = 1.0 / (1.0 + (0.5 * LOGSNR_MIN).exp());
        t_.clamp(t_min, t_max) as f32
    }

    /// Пары `(t, s)` шагов по порядку: на шаге `z ← z + v(t)·(s − t)`.
    pub fn steps(&self, num_steps: usize) -> Vec<(f32, f32)> {
        let iv = linspace01(num_steps);
        (0..num_steps).rev().map(|i| (self.at(iv[i + 1]), self.at(iv[i]))).collect()
    }
}

/// `torch.linspace(0, 1, n + 1, dtype=float32)`: первая половина
/// `start + step·i`, вторая `end − step·(n − i)` (как у ядра torch).
pub fn linspace01(n: usize) -> Vec<f32> {
    let steps = n + 1;
    if n == 0 {
        return vec![0.0];
    }
    let step = 1.0f32 / n as f32;
    let half = steps / 2;
    (0..steps).map(|i| if i < half { step * i as f32 } else { 1.0 - step * (n - i) as f32 }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ndtri_matches_torch() {
        for (p, want) in [
            (0.975, 1.959963984540054),
            (0.1, -1.2815515655446004),
            (1e-10, -6.361340902404056),
            (0.5, 0.0),
            (0.3, -0.5244005127080409),
            (0.999999, 4.753424308817087),
            (0.0833333358168602, -1.3829941109015564),
            (0.999999999999, 7.0344869100478356),
        ] {
            let got = ndtri(p);
            assert!((got - want).abs() <= 1e-13 * want.abs().max(1.0), "ndtri({p}) = {got}, torch {want}");
        }
    }

    #[test]
    fn linspace_like_torch() {
        let v = linspace01(12);
        assert_eq!(v.len(), 13);
        assert_eq!(v[1], 0.0833333358168602f32);
        assert_eq!(v[7], 0.5833333134651184f32);
        assert_eq!(v[11], 0.9166666865348816f32);
        assert_eq!((v[0], v[12]), (0.0, 1.0));
    }

    #[test]
    fn schedule_runs_noise_to_data() {
        let s = LogitNormalSchedule::for_resolution(1024, 1024, 1.25, 2.25, 0.25);
        let st = s.steps(12);
        assert_eq!(st.len(), 12);
        // Начало — у шума (нижняя граница), конец — у данных (верхняя).
        assert!((st[0].0 as f64 - 1.0 / (1.0 + 9f64.exp())).abs() < 1e-9);
        assert!((st[11].1 as f64 - 1.0 / (1.0 + (-7.5f64).exp())).abs() < 1e-6);
        for w in st.windows(2) {
            assert_eq!(w[0].1, w[1].0);
            assert!(w[0].0 < w[0].1);
        }
    }
}
