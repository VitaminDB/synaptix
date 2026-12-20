use crate::error::Result;
use crate::image_buf::RgbImage;

pub fn resize_bilinear(img: &RgbImage, new_w: usize, new_h: usize) -> Result<RgbImage> {
    let src = img.to_hwc();
    let mut out = RgbImage::zeros_hwc(new_w, new_h, src.channels);
    if new_w == 0 || new_h == 0 || src.width == 0 || src.height == 0 {
        return Ok(out);
    }
    let scale_x = src.width as f32 / new_w as f32;
    let scale_y = src.height as f32 / new_h as f32;
    for y_out in 0..new_h {
        let sy = (y_out as f32 + 0.5) * scale_y - 0.5;
        let y0 = sy.floor().clamp(0.0, (src.height - 1) as f32) as usize;
        let y1 = (y0 + 1).min(src.height - 1);
        let fy = (sy - y0 as f32).clamp(0.0, 1.0);
        for x_out in 0..new_w {
            let sx = (x_out as f32 + 0.5) * scale_x - 0.5;
            let x0 = sx.floor().clamp(0.0, (src.width - 1) as f32) as usize;
            let x1 = (x0 + 1).min(src.width - 1);
            let fx = (sx - x0 as f32).clamp(0.0, 1.0);
            for c in 0..src.channels {
                let v00 = src.pixel(x0, y0, c);
                let v01 = src.pixel(x1, y0, c);
                let v10 = src.pixel(x0, y1, c);
                let v11 = src.pixel(x1, y1, c);
                let v0 = v00 * (1.0 - fx) + v01 * fx;
                let v1 = v10 * (1.0 - fx) + v11 * fx;
                out.set_pixel(x_out, y_out, c, v0 * (1.0 - fy) + v1 * fy);
            }
        }
    }
    Ok(out)
}

pub fn resize_nearest(img: &RgbImage, new_w: usize, new_h: usize) -> Result<RgbImage> {
    let src = img.to_hwc();
    let mut out = RgbImage::zeros_hwc(new_w, new_h, src.channels);
    if new_w == 0 || new_h == 0 || src.width == 0 || src.height == 0 {
        return Ok(out);
    }
    let scale_x = src.width as f32 / new_w as f32;
    let scale_y = src.height as f32 / new_h as f32;
    for y_out in 0..new_h {
        let sy = ((y_out as f32 + 0.5) * scale_y).floor() as usize;
        let sy = sy.min(src.height - 1);
        for x_out in 0..new_w {
            let sx = ((x_out as f32 + 0.5) * scale_x).floor() as usize;
            let sx = sx.min(src.width - 1);
            for c in 0..src.channels {
                out.set_pixel(x_out, y_out, c, src.pixel(sx, sy, c));
            }
        }
    }
    Ok(out)
}

/// Коэффициенты бикубики OpenCV (`INTER_CUBIC`, A = −0.75) для сдвига `t ∈ [0, 1)`:
/// веса соседей −1, 0, 1, 2.
fn cv2_cubic_weights(t: f32) -> [f32; 4] {
    const A: f32 = -0.75;
    let w0 = ((A * (t + 1.0) - 5.0 * A) * (t + 1.0) + 8.0 * A) * (t + 1.0) - 4.0 * A;
    let w1 = ((A + 2.0) * t - (A + 3.0)) * t * t + 1.0;
    let w2 = ((A + 2.0) * (1.0 - t) - (A + 3.0)) * (1.0 - t) * (1.0 - t) + 1.0;
    [w0, w1, w2, 1.0 - w0 - w1 - w2]
}

/// Таблица одной оси: для каждого выходного индекса — 4 исходных индекса
/// (за краем — крайний, как в `cv2.resize`) и их веса.
fn cv2_cubic_axis(src: usize, dst: usize) -> Vec<([usize; 4], [f32; 4])> {
    let scale = src as f64 / dst as f64;
    (0..dst)
        .map(|d| {
            let f = (d as f64 + 0.5) * scale - 0.5;
            let s = f.floor();
            let w = cv2_cubic_weights((f - s) as f32);
            let s = s as isize;
            let idx = [-1isize, 0, 1, 2].map(|o| (s + o).clamp(0, src as isize - 1) as usize);
            (idx, w)
        })
        .collect()
}

/// Бикубический ресайз как `cv2.resize(..., interpolation=cv2.INTER_CUBIC)` на
/// планарном f32 `[c, h, w]`: без сглаживания при уменьшении, центры пикселей
/// сдвинуты на ½, края повторяются. Значения не округляются и не обрезаются —
/// как у OpenCV на float32-входе.
pub fn resize_bicubic_cv2_chw(src: &[f32], c: usize, h: usize, w: usize, nh: usize, nw: usize) -> Vec<f32> {
    assert_eq!(src.len(), c * h * w, "resize_bicubic_cv2_chw: размер входа");
    if nh == 0 || nw == 0 || h == 0 || w == 0 {
        return vec![0.0; c * nh * nw];
    }
    let ax = cv2_cubic_axis(w, nw);
    let ay = cv2_cubic_axis(h, nh);
    // Сначала по горизонтали ([c, h, nw]), затем по вертикали.
    let mut tmp = vec![0f32; c * h * nw];
    for ch in 0..c {
        for y in 0..h {
            let row = &src[(ch * h + y) * w..(ch * h + y + 1) * w];
            let out = &mut tmp[(ch * h + y) * nw..(ch * h + y + 1) * nw];
            for (o, (idx, wt)) in out.iter_mut().zip(&ax) {
                *o = (0..4).map(|k| row[idx[k]] * wt[k]).sum();
            }
        }
    }
    let mut dst = vec![0f32; c * nh * nw];
    for ch in 0..c {
        for (y, (idx, wt)) in ay.iter().enumerate() {
            let out = &mut dst[(ch * nh + y) * nw..(ch * nh + y + 1) * nw];
            for (x, o) in out.iter_mut().enumerate() {
                *o = (0..4).map(|k| tmp[(ch * h + idx[k]) * nw + x] * wt[k]).sum();
            }
        }
    }
    dst
}

#[cfg(test)]
mod cv2_tests {
    use super::*;

    #[test]
    fn cubic_weights_sum_to_one_and_hit_samples() {
        for t in [0.0f32, 0.25, 0.5, 0.9] {
            let w = cv2_cubic_weights(t);
            assert!((w.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        }
        assert_eq!(cv2_cubic_weights(0.0).map(|x| (x * 1e6).round() / 1e6), [0.0, 1.0, 0.0, 0.0]);
    }

    #[test]
    fn same_size_is_identity_and_constant_stays_constant() {
        let src: Vec<f32> = (0..2 * 3 * 4).map(|i| i as f32).collect();
        assert_eq!(resize_bicubic_cv2_chw(&src, 2, 3, 4, 3, 4), src);
        let flat = vec![7.5f32; 3 * 10 * 13];
        assert!(resize_bicubic_cv2_chw(&flat, 3, 10, 13, 4, 6).iter().all(|v| (v - 7.5).abs() < 1e-4));
    }
}
