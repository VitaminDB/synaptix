//! Масштабирование матрицами строк и столбцов — точно как `F.interpolate`
//! (`align_corners=False`, без сглаживания), дополнение отражением — теми же матрицами.

use synaptix_core::{device::Device, error::Result, tensor::Tensor};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Filter {
    Bilinear,
    Bicubic,
}

/// Веса `[pad_to, src]`: `src → dst` фильтром, строки `dst..pad_to` — отражение без края.
fn weights(src: usize, dst: usize, pad_to: usize, f: Filter) -> Vec<f32> {
    let mut m = vec![0f32; pad_to * src];
    let ratio = src as f64 / dst as f64;
    let clamp = |i: i64| i.clamp(0, src as i64 - 1) as usize;
    for i in 0..dst {
        let x = (i as f64 + 0.5) * ratio - 0.5;
        let row = &mut m[i * src..(i + 1) * src];
        match f {
            Filter::Bilinear => {
                let x = x.max(0.0);
                let l = x - x.floor();
                row[clamp(x.floor() as i64)] += (1.0 - l) as f32;
                row[clamp(x.floor() as i64 + 1)] += l as f32;
            }
            Filter::Bicubic => {
                const A: f64 = -0.75;
                let t = x - x.floor();
                let near = |d: f64| ((A + 2.0) * d - (A + 3.0)) * d * d + 1.0;
                let far = |d: f64| ((A * d - 5.0 * A) * d + 8.0 * A) * d - 4.0 * A;
                for (k, w) in [far(t + 1.0), near(t), near(1.0 - t), far(2.0 - t)].into_iter().enumerate() {
                    row[clamp(x.floor() as i64 - 1 + k as i64)] += w as f32;
                }
            }
        }
    }
    for i in dst..pad_to {
        let from = 2 * (dst - 1) - i;
        m.copy_within(from * src..(from + 1) * src, i * src);
    }
    m
}

/// Готовый переход `[h, w, 3] → [H, W, 3]` (F32).
pub struct Resize {
    rows: Tensor,
    cols_t: Tensor,
    src: (usize, usize),
    out: (usize, usize),
}

impl Resize {
    /// `src` → `dst`, затем отражением до `pad`.
    pub fn new(src: (usize, usize), dst: (usize, usize), pad: (usize, usize), f: Filter, dev: Device) -> Result<Self> {
        let rows = Tensor::from_vec(weights(src.0, dst.0, pad.0, f), vec![pad.0, src.0], dev)?;
        let cols = Tensor::from_vec(weights(src.1, dst.1, pad.1, f), vec![pad.1, src.1], dev)?;
        Ok(Self { rows, cols_t: cols.transpose(0, 1)?.contiguous()?, src, out: pad })
    }

    pub fn apply(&self, x: &Tensor) -> Result<Tensor> {
        let ((h, w), (oh, ow)) = (self.src, self.out);
        let t = x.permute(vec![0, 2, 1])?.contiguous()?.reshape(vec![h * 3, w])?.matmul(&self.cols_t)?;
        let t = t.reshape(vec![h, 3, ow])?.permute(vec![0, 2, 1])?.contiguous()?.reshape(vec![h, ow * 3])?;
        self.rows.matmul(&t)?.reshape(vec![oh, ow, 3])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weights_sum_to_one_and_reflect() {
        for f in [Filter::Bilinear, Filter::Bicubic] {
            let (s, d, p) = (9usize, 18usize, 24usize);
            let m = weights(s, d, p, f);
            for r in m.chunks(s) {
                assert!((r.iter().sum::<f32>() - 1.0).abs() < 1e-5);
            }
            assert_eq!(m[18 * s..19 * s], m[16 * s..17 * s]);
            assert_eq!(m[23 * s..24 * s], m[11 * s..12 * s]);
        }
    }

    #[test]
    fn bilinear_x2_matches_torch() {
        // F.interpolate([0,1,2], 6, bilinear): 0, .25, .75, 1.25, 1.75, 2
        let m = weights(3, 6, 6, Filter::Bilinear);
        let y: Vec<f32> = m.chunks(3).map(|r| r[1] + 2.0 * r[2]).collect();
        assert_eq!(y, vec![0.0, 0.25, 0.75, 1.25, 1.75, 2.0]);
    }
}
