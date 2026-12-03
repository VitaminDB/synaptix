//! Картинка ↔ плоские F32-плоскости и всё, что пайплайн делает на хосте:
//! загрузка (EXIF-поворот, RGB без альфы — как `Image.convert("RGB")`),
//! бикубика `F.interpolate(mode="bicubic", align_corners=False)` (a = −0,75,
//! индексы прижаты к краю), дополнение повтором края, позиции плиток и окно
//! Ханна с краями.

use std::path::Path;

use image::{DynamicImage, ImageDecoder, ImageReader};
use rayon::prelude::*;

use crate::{KandinskySrError, Result};

/// RGB `[3, h, w]` в [0, 1].
#[derive(Clone, Debug)]
pub struct Planar {
    pub w: usize,
    pub h: usize,
    pub data: Vec<f32>,
}

impl Planar {
    pub fn zeros(w: usize, h: usize) -> Self {
        Self { w, h, data: vec![0.0; 3 * w * h] }
    }

    pub fn from_dynamic(img: &DynamicImage) -> Self {
        let rgb = img.to_rgb8();
        let (w, h) = (rgb.width() as usize, rgb.height() as usize);
        let mut data = vec![0f32; 3 * w * h];
        for (i, p) in rgb.pixels().enumerate() {
            for c in 0..3 {
                data[c * w * h + i] = p.0[c] as f32 / 255.0;
            }
        }
        Self { w, h, data }
    }

    /// Как `tensor_to_pil`: `·255`, прижать к [0, 255], отбросить дробь.
    pub fn to_rgb8(&self) -> image::RgbImage {
        let (w, h) = (self.w, self.h);
        image::RgbImage::from_fn(w as u32, h as u32, |x, y| {
            let i = y as usize * w + x as usize;
            let px = |c: usize| (self.data[c * w * h + i] * 255.0).clamp(0.0, 255.0) as u8;
            image::Rgb([px(0), px(1), px(2)])
        })
    }

    /// Окно `[x0, x0 + tw) × [y0, y0 + th)`.
    pub fn crop(&self, x0: usize, y0: usize, tw: usize, th: usize) -> Self {
        let mut out = Self::zeros(tw, th);
        for c in 0..3 {
            for y in 0..th {
                let src = c * self.w * self.h + (y0 + y) * self.w + x0;
                let dst = c * tw * th + y * tw;
                out.data[dst..dst + tw].copy_from_slice(&self.data[src..src + tw]);
            }
        }
        out
    }
}

/// Загрузка с учётом EXIF-поворота.
pub fn load(path: &Path) -> Result<Planar> {
    let err = |e: &dyn std::fmt::Display| KandinskySrError::Image(format!("{}: {e}", path.display()));
    let reader = ImageReader::open(path).map_err(|e| err(&e))?.with_guessed_format().map_err(|e| err(&e))?;
    let mut decoder = reader.into_decoder().map_err(|e| err(&e))?;
    let orientation = decoder.orientation().ok();
    let mut img = DynamicImage::from_decoder(decoder).map_err(|e| err(&e))?;
    if let Some(o) = orientation {
        img.apply_orientation(o);
    }
    Ok(Planar::from_dynamic(&img))
}

/// Дополнить справа/снизу повтором края до `min` по каждой стороне.
pub fn pad_to_min(src: &Planar, min: usize) -> Planar {
    let (nw, nh) = (src.w.max(min), src.h.max(min));
    if nw == src.w && nh == src.h {
        return src.clone();
    }
    let mut out = Planar::zeros(nw, nh);
    for c in 0..3 {
        for y in 0..nh {
            let sy = y.min(src.h - 1);
            for x in 0..nw {
                let sx = x.min(src.w - 1);
                out.data[c * nw * nh + y * nw + x] = src.data[c * src.w * src.h + sy * src.w + sx];
            }
        }
    }
    out
}

fn cubic(t: f32) -> [f32; 4] {
    // torch upsample_bicubic2d: A = −0,75.
    const A: f32 = -0.75;
    let c1 = |x: f32| ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0;
    let c2 = |x: f32| ((A * x - 5.0 * A) * x + 8.0 * A) * x - 4.0 * A;
    [c2(t + 1.0), c1(t), c1(1.0 - t), c2(2.0 - t)]
}

/// Таблица отсчётов по одной оси: `(i0, веса)` для каждого выходного индекса.
fn taps(inp: usize, out: usize) -> Vec<(isize, [f32; 4])> {
    let scale = inp as f32 / out as f32;
    (0..out)
        .map(|o| {
            let src = (o as f32 + 0.5) * scale - 0.5;
            let f = src.floor();
            (f as isize, cubic(src - f))
        })
        .collect()
}

/// Бикубика как `F.interpolate(bicubic, align_corners=False)` без
/// антиалиасинга; результат прижат к [0, 1] (как `prepare_tiles`).
pub fn resize_bicubic(src: &Planar, nw: usize, nh: usize) -> Planar {
    let (tx, ty) = (taps(src.w, nw), taps(src.h, nh));
    let clampi = |i: isize, n: usize| i.clamp(0, n as isize - 1) as usize;
    let mut out = Planar::zeros(nw, nh);
    let (sw, sh) = (src.w, src.h);
    out.data.par_chunks_mut(nw).enumerate().for_each(|(row, dst)| {
        let (c, y) = (row / nh, row % nh);
        let plane = &src.data[c * sw * sh..(c + 1) * sw * sh];
        let (y0, wy) = ty[y];
        for (x, d) in dst.iter_mut().enumerate() {
            let (x0, wx) = tx[x];
            let mut acc = 0f32;
            for (j, wyj) in wy.iter().enumerate() {
                let r = &plane[clampi(y0 - 1 + j as isize, sh) * sw..];
                let mut s = 0f32;
                for (i, wxi) in wx.iter().enumerate() {
                    s += r[clampi(x0 - 1 + i as isize, sw)] * wxi;
                }
                acc += s * wyj;
            }
            *d = acc.clamp(0.0, 1.0);
        }
    });
    out
}

/// Начала плиток по оси (`tile_positions`).
pub fn tile_positions(length: usize, tile: usize, stride: usize) -> Vec<usize> {
    if length <= tile {
        return vec![0];
    }
    let mut p: Vec<usize> = (0..length - tile).step_by(stride).collect();
    if p.last().copied().unwrap_or(0) + tile < length {
        p.push(length - tile);
    }
    p
}

/// Окно Ханна `[h·w]` с единицами у краёв картинки (`boundary_aware_window`).
pub fn window(h: usize, w: usize, top: bool, bottom: bool, left: bool, right: bool) -> Vec<f32> {
    let han = |n: usize, lo: bool, hi: bool| -> Vec<f32> {
        (0..n)
            .map(|i| {
                if (lo && i < n / 2) || (hi && i >= n / 2) {
                    1.0
                } else {
                    0.5 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / n as f32).cos()
                }
            })
            .collect()
    };
    let (wy, wx) = (han(h, top, bottom), han(w, left, right));
    let mut out = vec![0f32; h * w];
    for y in 0..h {
        for x in 0..w {
            out[y * w + x] = wy[y] * wx[x];
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn positions_like_reference() {
        assert_eq!(tile_positions(256, 256, 192), vec![0]);
        assert_eq!(tile_positions(300, 256, 192), vec![0, 44]);
        assert_eq!(tile_positions(1000, 256, 192), vec![0, 192, 384, 576, 744]);
    }

    #[test]
    fn bicubic_identity_and_constant() {
        let mut p = Planar::zeros(5, 4);
        for (i, v) in p.data.iter_mut().enumerate() {
            *v = (i % 7) as f32 / 7.0;
        }
        let same = resize_bicubic(&p, 5, 4);
        for (a, b) in p.data.iter().zip(&same.data) {
            assert!((a - b).abs() < 1e-6);
        }
        let mut c = Planar::zeros(3, 3);
        c.data.iter_mut().for_each(|v| *v = 0.25);
        let up = resize_bicubic(&c, 12, 12);
        assert!(up.data.iter().all(|v| (v - 0.25).abs() < 1e-6));
    }
}
