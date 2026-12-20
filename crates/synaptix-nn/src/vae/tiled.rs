//! Плитки VAE: картинка или латент обрабатываются кусками с перекрытием,
//! швы смешиваются линейно — пик памяти активаций зависит от плитки, а не от
//! размера картинки. Общее для VAE всех моделей (Qwen-Image 2.1, FLUX.2,
//! Ideogram).

use synaptix_core::error::Result;
use synaptix_core::tensor::Tensor;

/// Линейное смешивание вертикального шва: первые `extent` строк `b` берутся
/// из хвоста `a` с весом `1 − y/extent`.
fn blend_rows(a: &Tensor, b: &Tensor, extent: usize) -> Result<Tensor> {
    let extent = extent.min(a.dims()[2]).min(b.dims()[2]);
    if extent == 0 {
        return Ok(b.clone());
    }
    let ha = a.dims()[2];
    let hb = b.dims()[2];
    let wa = a.narrow(2, ha - extent, extent)?.contiguous()?;
    let wb = b.narrow(2, 0, extent)?.contiguous()?;
    let ramp: Vec<f32> = (0..extent).map(|y| y as f32 / extent as f32).collect();
    let ramp = Tensor::from_vec(ramp, (1, 1, extent, 1), b.device())?;
    let one_minus = ramp.affine(-1.0, 1.0)?;
    let mixed = wa.broadcast_mul(&one_minus)?.add(&wb.broadcast_mul(&ramp)?)?;
    if hb == extent {
        return Ok(mixed);
    }
    let rest = b.narrow(2, extent, hb - extent)?.contiguous()?;
    Tensor::cat(&[&mixed, &rest], 2)
}

fn blend_cols(a: &Tensor, b: &Tensor, extent: usize) -> Result<Tensor> {
    let extent = extent.min(a.dims()[3]).min(b.dims()[3]);
    if extent == 0 {
        return Ok(b.clone());
    }
    let wa_ = a.dims()[3];
    let wb_ = b.dims()[3];
    let wa = a.narrow(3, wa_ - extent, extent)?.contiguous()?;
    let wb = b.narrow(3, 0, extent)?.contiguous()?;
    let ramp: Vec<f32> = (0..extent).map(|x| x as f32 / extent as f32).collect();
    let ramp = Tensor::from_vec(ramp, (1, 1, 1, extent), b.device())?;
    let one_minus = ramp.affine(-1.0, 1.0)?;
    let mixed = wa.broadcast_mul(&one_minus)?.add(&wb.broadcast_mul(&ramp)?)?;
    if wb_ == extent {
        return Ok(mixed);
    }
    let rest = b.narrow(3, extent, wb_ - extent)?.contiguous()?;
    Tensor::cat(&[&mixed, &rest], 3)
}

/// Декод/энкод по плиткам с перекрытием и линейным смешиванием швов
/// (как `tiled_encode/tiled_decode` diffusers). Общая схема плиток: `run(y0, x0, th, tw)` считает плитку входа
/// `[y0, y0+th) × [x0, x0+tw)` (в единицах входа) и возвращает её выход;
/// `scale` — во сколько раз выход крупнее входа (декод 16, энкод 1/16 →
/// передаётся как `(mul, div)`).
pub fn tiled(
    h: usize,
    w: usize,
    tile: usize,
    stride: usize,
    out_mul: usize,
    out_div: usize,
    run: &mut dyn FnMut(usize, usize, usize, usize) -> Result<Tensor>,
) -> Result<Tensor> {
    let blend = (tile - stride) * out_mul / out_div;
    let out_stride = stride * out_mul / out_div;
    let (out_h, out_w) = (h * out_mul / out_div, w * out_mul / out_div);
    let mut rows: Vec<Vec<Tensor>> = Vec::new();
    let mut y0 = 0;
    while y0 < h {
        let mut row = Vec::new();
        let mut x0 = 0;
        while x0 < w {
            let th = tile.min(h - y0);
            let tw = tile.min(w - x0);
            row.push(run(y0, x0, th, tw)?);
            x0 += stride;
        }
        rows.push(row);
        y0 += stride;
    }
    let mut result_rows: Vec<Tensor> = Vec::with_capacity(rows.len());
    for i in 0..rows.len() {
        let mut result_row: Vec<Tensor> = Vec::with_capacity(rows[i].len());
        for j in 0..rows[i].len() {
            let mut t = rows[i][j].clone();
            if i > 0 {
                t = blend_rows(&rows[i - 1][j], &t, blend)?;
            }
            if j > 0 {
                t = blend_cols(&rows[i][j - 1], &t, blend)?;
            }
            let th = out_stride.min(t.dims()[2]);
            let tw = out_stride.min(t.dims()[3]);
            result_row.push(t.narrow(2, 0, th)?.narrow(3, 0, tw)?.contiguous()?);
        }
        let refs: Vec<&Tensor> = result_row.iter().collect();
        result_rows.push(Tensor::cat(&refs, 3)?);
    }
    let refs: Vec<&Tensor> = result_rows.iter().collect();
    let out = Tensor::cat(&refs, 2)?;
    out.narrow(2, 0, out_h)?.narrow(3, 0, out_w)?.contiguous()
}


#[cfg(test)]
mod tests {
    use super::*;
    use synaptix_core::device::Device;

    #[test]
    fn tiled_identity_is_seamless() {
        synaptix_kernels_cpu::ensure_registered();
        // Тождественная «сеть»: плитки 4 с шагом 3 собираются в исходник.
        let v: Vec<f32> = (0..(2 * 7 * 9)).map(|i| i as f32).collect();
        let x = Tensor::from_vec(v.clone(), (1, 2, 7, 9), Device::Cpu).unwrap();
        let out = tiled(7, 9, 4, 3, 1, 1, &mut |y0, x0, th, tw| x.narrow(2, y0, th)?.narrow(3, x0, tw)?.contiguous()).unwrap();
        assert_eq!(out.dims(), &[1, 2, 7, 9]);
        assert_eq!(out.flatten_all().unwrap().to_vec1::<f32>().unwrap(), v);
    }
}
