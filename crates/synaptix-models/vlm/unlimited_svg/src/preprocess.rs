//! Подготовка картинки как в README модели: EXIF-поворот, прозрачное — на
//! белый фон, `ImageOps.pad` до 2048×2048 (бикубика PIL, поля серые 127),
//! затем `(x/255 − 0.5)/0.5`.
//!
//! Ресайз повторяет PIL побайтно (`Resample.c`, 8 бит на канал): веса
//! фильтра в `f64`, нормировка, перевод в фиксированную точку с 22 битами
//! дроби, сначала проход по ширине с округлением в `u8`, затем по высоте.

use std::path::Path;

use image::{DynamicImage, ImageDecoder, ImageReader};

use crate::config::enc;

/// RGB-картинка 8 бит, строки подряд, `[h, w, 3]`.
#[derive(Debug, Clone)]
pub struct Rgb8 {
    pub w: usize,
    pub h: usize,
    pub data: Vec<u8>,
}

#[derive(Debug, thiserror::Error)]
pub enum PreprocessError {
    #[error("картинка {0}: {1}")]
    Decode(String, String),
    #[error("пустая картинка")]
    Empty,
}

/// Прочитать файл с EXIF-поворотом; прозрачное — на белом фоне.
pub fn load_rgb(path: &Path) -> Result<Rgb8, PreprocessError> {
    let err = |e: &dyn std::fmt::Display| PreprocessError::Decode(path.display().to_string(), e.to_string());
    let reader = ImageReader::open(path).map_err(|e| err(&e))?.with_guessed_format().map_err(|e| err(&e))?;
    let mut decoder = reader.into_decoder().map_err(|e| err(&e))?;
    let orientation = decoder.orientation().ok();
    let mut img = DynamicImage::from_decoder(decoder).map_err(|e| err(&e))?;
    if let Some(o) = orientation {
        img.apply_orientation(o);
    }
    Ok(from_dynamic(&img))
}

/// RGB из любой картинки; альфа (если есть) смешивается с белым как
/// `Image.paste(rgba, mask=alpha)` в PIL.
pub fn from_dynamic(img: &DynamicImage) -> Rgb8 {
    let (w, h) = (img.width() as usize, img.height() as usize);
    if !img.color().has_alpha() {
        return Rgb8 { w, h, data: img.to_rgb8().into_raw() };
    }
    let rgba = img.to_rgba8().into_raw();
    let mut data = Vec::with_capacity(w * h * 3);
    for px in rgba.chunks_exact(4) {
        let a = px[3] as u32;
        for &c in &px[..3] {
            data.push(blend_white(c as u32, a));
        }
    }
    Rgb8 { w, h, data }
}

/// `BLEND(mask, 255, in)` из `Paste.c`: `DIV255(255·(255 − a) + in·a)`.
fn blend_white(c: u32, a: u32) -> u8 {
    let v = 255 * (255 - a) + c * a;
    let tmp = v + 128;
    (((tmp >> 8) + tmp) >> 8) as u8
}

const PRECISION_BITS: u32 = 32 - 8 - 2;

fn bicubic(x: f64) -> f64 {
    const A: f64 = -0.5;
    let x = x.abs();
    if x < 1.0 {
        ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * A
    } else {
        0.0
    }
}

/// `precompute_coeffs` + `normalize_coeffs_8bpc`: начало окна и веса в
/// фиксированной точке для каждого выходного индекса.
fn coeffs(in_size: usize, out_size: usize) -> Vec<(usize, Vec<i32>)> {
    let scale = in_size as f64 / out_size as f64;
    let filterscale = scale.max(1.0);
    let support = 2.0 * filterscale;
    let ss = 1.0 / filterscale;
    (0..out_size)
        .map(|xx| {
            let center = (xx as f64 + 0.5) * scale;
            let xmin = ((center - support + 0.5) as i64).max(0) as usize;
            let xmax = ((center + support + 0.5) as i64).min(in_size as i64) as usize;
            let n = xmax.saturating_sub(xmin);
            let mut k: Vec<f64> = (0..n).map(|x| bicubic((x as f64 + xmin as f64 - center + 0.5) * ss)).collect();
            let ww: f64 = k.iter().sum();
            if ww != 0.0 {
                k.iter_mut().for_each(|v| *v /= ww);
            }
            let one = (1u32 << PRECISION_BITS) as f64;
            let ki = k
                .iter()
                .map(|&v| if v < 0.0 { (-0.5 + v * one) as i32 } else { (0.5 + v * one) as i32 })
                .collect();
            (xmin, ki)
        })
        .collect()
}

#[inline]
fn clip8(ss: i64) -> u8 {
    (ss >> PRECISION_BITS).clamp(0, 255) as u8
}

/// `Image.resize((nw, nh), BICUBIC)` для RGB.
pub fn resize_bicubic(src: &Rgb8, nw: usize, nh: usize) -> Rgb8 {
    if (nw, nh) == (src.w, src.h) {
        return src.clone();
    }
    use rayon::prelude::*;
    let half: i64 = 1 << (PRECISION_BITS - 1);
    // По ширине (если меняется) — все строки исходника.
    let tmp = if nw != src.w {
        let kx = coeffs(src.w, nw);
        let mut out = vec![0u8; src.h * nw * 3];
        out.par_chunks_mut(nw * 3).enumerate().for_each(|(y, row)| {
            let line = &src.data[y * src.w * 3..(y + 1) * src.w * 3];
            for (x, (x0, ks)) in kx.iter().enumerate() {
                for c in 0..3 {
                    let mut ss = half;
                    for (i, &k) in ks.iter().enumerate() {
                        ss += line[(x0 + i) * 3 + c] as i64 * k as i64;
                    }
                    row[x * 3 + c] = clip8(ss);
                }
            }
        });
        Rgb8 { w: nw, h: src.h, data: out }
    } else {
        src.clone()
    };
    if nh == tmp.h {
        return tmp;
    }
    let ky = coeffs(tmp.h, nh);
    let mut out = vec![0u8; nh * nw * 3];
    out.par_chunks_mut(nw * 3).enumerate().for_each(|(y, row)| {
        let (y0, ks) = &ky[y];
        for i in 0..nw * 3 {
            let mut ss = half;
            for (j, &k) in ks.iter().enumerate() {
                ss += tmp.data[(y0 + j) * nw * 3 + i] as i64 * k as i64;
            }
            row[i] = clip8(ss);
        }
    });
    Rgb8 { w: nw, h: nh, data: out }
}

/// Python `round` (к чётному) для положительных.
fn round_half_even(v: f64) -> usize {
    v.round_ties_even().max(0.0) as usize
}

/// `ImageOps.pad(image, (side, side), BICUBIC, color=gray)`.
pub fn pad_square(src: &Rgb8, side: usize, gray: u8) -> Result<Rgb8, PreprocessError> {
    if src.w == 0 || src.h == 0 {
        return Err(PreprocessError::Empty);
    }
    // ImageOps.contain
    let im_ratio = src.w as f64 / src.h as f64;
    let (mut tw, mut th) = (side, side);
    if im_ratio != 1.0 {
        if im_ratio > 1.0 {
            let nh = round_half_even(src.h as f64 / src.w as f64 * side as f64);
            if nh != side {
                th = nh;
            }
        } else {
            let nw = round_half_even(src.w as f64 / src.h as f64 * side as f64);
            if nw != side {
                tw = nw;
            }
        }
    }
    if tw == 0 || th == 0 {
        return Ok(Rgb8 { w: side, h: side, data: vec![gray; side * side * 3] });
    }
    let resized = resize_bicubic(src, tw, th);
    if (tw, th) == (side, side) {
        return Ok(resized);
    }
    let mut out = vec![gray; side * side * 3];
    let (ox, oy) = if tw != side {
        (round_half_even((side - tw) as f64 * 0.5), 0)
    } else {
        (0, round_half_even((side - th) as f64 * 0.5))
    };
    for y in 0..th {
        let dst = ((oy + y) * side + ox) * 3;
        out[dst..dst + tw * 3].copy_from_slice(&resized.data[y * tw * 3..(y + 1) * tw * 3]);
    }
    Ok(Rgb8 { w: side, h: side, data: out })
}

/// Вход энкодера `[3, side, side]` в `f32`: `(v/255 − 0.5)/0.5`.
pub fn normalize_chw(img: &Rgb8) -> Vec<f32> {
    let n = img.w * img.h;
    let mut out = vec![0f32; 3 * n];
    for (i, px) in img.data.chunks_exact(3).enumerate() {
        for c in 0..3 {
            out[c * n + i] = (px[c] as f32 / 255.0 - 0.5) / 0.5;
        }
    }
    out
}

/// Всё вместе: файл → `[3, 2048, 2048]`.
pub fn prepare(path: &Path) -> Result<Vec<f32>, PreprocessError> {
    let img = load_rgb(path)?;
    let sq = pad_square(&img, enc::IMAGE_SIZE, enc::PAD_GRAY)?;
    Ok(normalize_chw(&sq))
}

/// То же из готовой картинки в памяти.
pub fn prepare_dynamic(img: &DynamicImage) -> Result<Vec<f32>, PreprocessError> {
    let sq = pad_square(&from_dynamic(img), enc::IMAGE_SIZE, enc::PAD_GRAY)?;
    Ok(normalize_chw(&sq))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blend_matches_pil_extremes() {
        assert_eq!(blend_white(10, 255), 10);
        assert_eq!(blend_white(10, 0), 255);
        // DIV255(255·127 + 0·128) = 127
        assert_eq!(blend_white(0, 128), 127);
    }

    #[test]
    fn pad_keeps_size_and_centers() {
        let src = Rgb8 { w: 4, h: 2, data: vec![200; 4 * 2 * 3] };
        let out = pad_square(&src, 8, 127).unwrap();
        assert_eq!((out.w, out.h), (8, 8));
        // Высота 4 по центру: строки 2..6.
        assert_eq!(out.data[0], 127);
        assert_eq!(out.data[(2 * 8) * 3], 200);
        assert_eq!(out.data[(6 * 8) * 3], 127);
    }
}
