//! «Возврат неизменённого» (`snapback.py`, `diff_snapback`): у правки
//! пиксели, которые модель не меняла, берутся из исходной картинки; на
//! границе изменённой области — плавный переход, а цвет изменённого куска
//! подгоняется к окружению (сдвиг средних в Lab по кольцу вокруг него).
//!
//! Порядок как у эталона: разница |выход − исходник| по каналам → размытие
//! Гауссом (σ 8) → ядро изменений (≥ 15) → альфа по расстоянию до ядра
//! (перо 60 px, smoothstep) → подгонка оттенка → смешивание. Эталон считает
//! расстояние приближённой маской 5×5 OpenCV, здесь — точное евклидово.

use synaptix_core::{device::Device, dtype::DType, error::Result, tensor::Tensor};

pub const CHANGE_THRESHOLD: f32 = 15.0;
pub const BLUR: f32 = 8.0;
pub const FEATHER: f32 = 60.0;

/// `[3, H, W]` F32 [0, 1] → HWC в 0..255 (с округлением до целых, как
/// картинка PIL).
fn to_hwc255(t: &Tensor) -> Result<(Vec<f32>, usize, usize)> {
    let d = t.dims().to_vec();
    let (h, w) = (d[1], d[2]);
    let v: Vec<f32> = t.to_device(Device::Cpu)?.to_dtype(DType::F32)?.contiguous()?.flatten_all()?.to_vec1()?;
    let mut out = vec![0f32; h * w * 3];
    for c in 0..3 {
        for i in 0..h * w {
            out[i * 3 + c] = (v[c * h * w + i].clamp(0.0, 1.0) * 255.0).round();
        }
    }
    Ok((out, h, w))
}

fn from_hwc255(v: &[f32], h: usize, w: usize) -> Result<Tensor> {
    let mut out = vec![0f32; h * w * 3];
    for c in 0..3 {
        for i in 0..h * w {
            out[c * h * w + i] = v[i * 3 + c] / 255.0;
        }
    }
    Tensor::from_vec(out, vec![3, h, w], Device::Cpu)
}

/// Гауссово размытие (σ, ядро как у OpenCV для float: `round(8σ+1)|1`,
/// граница REFLECT_101).
fn gaussian_blur(src: &[f32], h: usize, w: usize, sigma: f32) -> Vec<f32> {
    let k = (((sigma * 4.0 * 2.0 + 1.0).round() as usize) | 1).max(1);
    let r = (k / 2) as isize;
    let mut ker: Vec<f32> = (0..k).map(|i| (-((i as f32 - r as f32).powi(2)) / (2.0 * sigma * sigma)).exp()).collect();
    let s: f32 = ker.iter().sum();
    ker.iter_mut().for_each(|x| *x /= s);
    let refl = |i: isize, n: usize| -> usize {
        let n = n as isize;
        if n == 1 {
            return 0;
        }
        let mut i = i;
        loop {
            if i < 0 {
                i = -i;
            } else if i >= n {
                i = 2 * n - 2 - i;
            } else {
                return i as usize;
            }
        }
    };
    let mut tmp = vec![0f32; h * w];
    for y in 0..h {
        for x in 0..w {
            let mut acc = 0f32;
            for (j, kv) in ker.iter().enumerate() {
                acc += kv * src[y * w + refl(x as isize + j as isize - r, w)];
            }
            tmp[y * w + x] = acc;
        }
    }
    let mut out = vec![0f32; h * w];
    for y in 0..h {
        for x in 0..w {
            let mut acc = 0f32;
            for (j, kv) in ker.iter().enumerate() {
                acc += kv * tmp[refl(y as isize + j as isize - r, h) * w + x];
            }
            out[y * w + x] = acc;
        }
    }
    out
}

/// Одномерное преобразование квадратов расстояний (Felzenszwalb–Huttenlocher).
fn edt_1d(f: &[f32], out: &mut [f32]) {
    let n = f.len();
    let mut v = vec![0usize; n];
    let mut z = vec![0f32; n + 1];
    let mut k = 0usize;
    z[0] = f32::NEG_INFINITY;
    z[1] = f32::INFINITY;
    let cross = |q: usize, p: usize| ((f[q] + (q * q) as f32) - (f[p] + (p * p) as f32)) / (2.0 * (q as f32 - p as f32));
    for q in 1..n {
        let mut s = cross(q, v[k]);
        while s <= z[k] {
            k -= 1;
            s = cross(q, v[k]);
        }
        k += 1;
        v[k] = q;
        z[k] = s;
        z[k + 1] = f32::INFINITY;
    }
    k = 0;
    for (q, o) in out.iter_mut().enumerate() {
        while z[k + 1] < q as f32 {
            k += 1;
        }
        let d = q as f32 - v[k] as f32;
        *o = d * d + f[v[k]];
    }
}

/// Евклидово расстояние до ближайшего пикселя `core` (у самих — 0).
fn distance_to(core: &[bool], h: usize, w: usize) -> Vec<f32> {
    const BIG: f32 = 1e20;
    let mut g: Vec<f32> = core.iter().map(|&c| if c { 0.0 } else { BIG }).collect();
    let mut col = vec![0f32; h];
    let mut res = vec![0f32; h];
    for x in 0..w {
        for y in 0..h {
            col[y] = g[y * w + x];
        }
        edt_1d(&col, &mut res);
        for y in 0..h {
            g[y * w + x] = res[y];
        }
    }
    let mut row = vec![0f32; w];
    for y in 0..h {
        edt_1d(&g[y * w..(y + 1) * w], &mut row);
        g[y * w..(y + 1) * w].copy_from_slice(&row);
    }
    g.iter().map(|&v| v.sqrt()).collect()
}

fn srgb_to_lin(x: f32) -> f32 {
    if x <= 0.04045 {
        x / 12.92
    } else {
        ((x + 0.055) / 1.055).powf(2.4)
    }
}

fn lin_to_srgb(x: f32) -> f32 {
    if x <= 0.003_130_8 {
        12.92 * x
    } else {
        1.055 * x.powf(1.0 / 2.4) - 0.055
    }
}

const XN: f32 = 0.950456;
const ZN: f32 = 1.088754;

/// RGB [0, 1] → Lab (формулы OpenCV `COLOR_RGB2Lab` для float).
fn rgb_to_lab(p: [f32; 3]) -> [f32; 3] {
    let (r, g, b) = (srgb_to_lin(p[0]), srgb_to_lin(p[1]), srgb_to_lin(p[2]));
    let x = (0.412453 * r + 0.357580 * g + 0.180423 * b) / XN;
    let y = 0.212671 * r + 0.715160 * g + 0.072169 * b;
    let z = (0.019334 * r + 0.119193 * g + 0.950227 * b) / ZN;
    let f = |t: f32| if t > 0.008856 { t.cbrt() } else { 7.787 * t + 16.0 / 116.0 };
    let (fx, fy, fz) = (f(x), f(y), f(z));
    let l = if y > 0.008856 { 116.0 * fy - 16.0 } else { 903.3 * y };
    [l, 500.0 * (fx - fy), 200.0 * (fy - fz)]
}

/// Lab → RGB [0, 1] (обратное к [`rgb_to_lab`], с обрезкой).
fn lab_to_rgb(p: [f32; 3]) -> [f32; 3] {
    let (l, a, b) = (p[0], p[1], p[2]);
    let (y, fy) = if l <= 8.0 {
        let y = l / 903.3;
        (y, 7.787 * y + 16.0 / 116.0)
    } else {
        let fy = (l + 16.0) / 116.0;
        (fy * fy * fy, fy)
    };
    let inv = |f: f32| if f > 0.206_893 { f * f * f } else { (f - 16.0 / 116.0) / 7.787 };
    let x = inv(a / 500.0 + fy) * XN;
    let z = inv(fy - b / 200.0) * ZN;
    let r = 3.240479 * x - 1.53715 * y - 0.498535 * z;
    let g = -0.969256 * x + 1.875991 * y + 0.041556 * z;
    let bb = 0.055648 * x - 0.204043 * y + 1.057311 * z;
    [lin_to_srgb(r).clamp(0.0, 1.0), lin_to_srgb(g).clamp(0.0, 1.0), lin_to_srgb(bb).clamp(0.0, 1.0)]
}

/// Вернуть из `reference` пиксели выхода, которые правка не тронула.
/// Обе картинки `[3, H, W]` F32 [0, 1] одного размера; результат — на CPU.
pub fn snapback(output: &Tensor, reference: &Tensor) -> Result<Tensor> {
    let (mut out, h, w) = to_hwc255(output)?;
    let (rf, rh, rw) = to_hwc255(reference)?;
    if (rh, rw) != (h, w) {
        return Err(synaptix_core::error::SynaptixError::Other(format!(
            "snapback: размеры {w}×{h} и {rw}×{rh} разные"
        )));
    }
    let n = h * w;
    let d: Vec<f32> = (0..n)
        .map(|i| ((out[i * 3] - rf[i * 3]).abs() + (out[i * 3 + 1] - rf[i * 3 + 1]).abs() + (out[i * 3 + 2] - rf[i * 3 + 2]).abs()) / 3.0)
        .collect();
    let d = gaussian_blur(&d, h, w, BLUR);
    let core: Vec<bool> = d.iter().map(|&v| v >= CHANGE_THRESHOLD).collect();
    let any = core.iter().any(|&c| c);
    let dist = if any { distance_to(&core, h, w) } else { vec![f32::INFINITY; n] };
    let alpha: Vec<f32> = dist
        .iter()
        .map(|&dd| {
            let a = (1.0 - dd / FEATHER).clamp(0.0, 1.0);
            a * a * (3.0 - 2.0 * a)
        })
        .collect();

    if any {
        // Кольцо: в пределах пера от ядра, но вне его (дилатация эллипсом).
        let ring: Vec<bool> = (0..n).map(|i| !core[i] && dist[i] <= FEATHER).collect();
        if ring.iter().filter(|&&r| r).count() > 50 {
            let lab = |v: &[f32], i: usize| rgb_to_lab([v[i * 3] / 255.0, v[i * 3 + 1] / 255.0, v[i * 3 + 2] / 255.0]);
            let mut lo: Vec<[f32; 3]> = (0..n).map(|i| lab(&out, i)).collect();
            let mut so = [0f64; 3];
            let mut sr = [0f64; 3];
            let mut cnt = 0f64;
            for i in (0..n).filter(|&i| ring[i]) {
                let r = lab(&rf, i);
                for c in 0..3 {
                    so[c] += lo[i][c] as f64;
                    sr[c] += r[c] as f64;
                }
                cnt += 1.0;
            }
            let shift: Vec<f32> = (0..3).map(|c| ((sr[c] - so[c]) / cnt) as f32).collect();
            for (i, p) in lo.iter_mut().enumerate() {
                for c in 0..3 {
                    p[c] += shift[c];
                }
                let rgb = lab_to_rgb(*p);
                for c in 0..3 {
                    out[i * 3 + c] = (rgb[c] * 255.0).round();
                }
            }
        }
    }

    let res: Vec<f32> = (0..n * 3)
        .map(|j| {
            let a = alpha[j / 3];
            (rf[j] * (1.0 - a) + out[j] * a).clamp(0.0, 255.0).trunc()
        })
        .collect();
    from_hwc255(&res, h, w)
}

/// Ресэмплинг `[3, H, W]` F32 [0, 1] бикубикой PIL (как `Image.resize(…,
/// BICUBIC)` у эталона) → `[3, nh, nw]`.
pub fn resize_bicubic(t: &Tensor, nw: usize, nh: usize) -> Result<Tensor> {
    let d = t.dims().to_vec();
    let (c, h, w) = (d[0], d[1], d[2]);
    if (h, w) == (nh, nw) {
        return Ok(t.clone());
    }
    let v: Vec<f32> = t.to_device(Device::Cpu)?.to_dtype(DType::F32)?.contiguous()?.flatten_all()?.to_vec1()?;
    let u8s: Vec<u8> = v.iter().map(|x| (x.clamp(0.0, 1.0) * 255.0).round() as u8).collect();
    let r = synaptix_io_resize(&u8s, c, h, w, nh, nw);
    Tensor::from_vec(r.iter().map(|&b| b as f32 / 255.0).collect::<Vec<f32>>(), vec![c, nh, nw], Device::Cpu)
}

fn synaptix_io_resize(src: &[u8], c: usize, h: usize, w: usize, nh: usize, nw: usize) -> Vec<u8> {
    use synaptix_io::image::resample::{resize_u8, Filter, Precision};
    resize_u8(src, c, h, w, nh, nw, Filter::Bicubic, Precision::Pil)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn edt_matches_brute_force() {
        let (h, w) = (7, 9);
        let mut core = vec![false; h * w];
        core[2 * w + 3] = true;
        core[5 * w + 7] = true;
        let d = distance_to(&core, h, w);
        for y in 0..h {
            for x in 0..w {
                let a = (((y as f32 - 2.0).powi(2) + (x as f32 - 3.0).powi(2)).sqrt())
                    .min(((y as f32 - 5.0).powi(2) + (x as f32 - 7.0).powi(2)).sqrt());
                assert!((d[y * w + x] - a).abs() < 1e-4, "({y},{x}) {} ≠ {a}", d[y * w + x]);
            }
        }
    }

    #[test]
    fn lab_round_trip() {
        for p in [[0.2f32, 0.5, 0.9], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [0.9, 0.1, 0.3]] {
            let q = lab_to_rgb(rgb_to_lab(p));
            for c in 0..3 {
                assert!((p[c] - q[c]).abs() < 2e-4, "{p:?} → {q:?}");
            }
        }
        // белый: L = 100, a = b = 0
        let l = rgb_to_lab([1.0, 1.0, 1.0]);
        assert!((l[0] - 100.0).abs() < 0.01 && l[1].abs() < 0.01 && l[2].abs() < 0.01, "{l:?}");
    }

    #[test]
    fn unchanged_image_snaps_back() {
        let (h, w) = (32, 40);
        let mut a = vec![0f32; 3 * h * w];
        for (i, v) in a.iter_mut().enumerate() {
            *v = ((i * 37) % 255) as f32 / 255.0;
        }
        let r = Tensor::from_vec(a.clone(), vec![3, h, w], Device::Cpu).unwrap();
        // лёгкий шум ниже порога → всё возвращается из исходника
        let o: Vec<f32> = a.iter().map(|v| (v + 2.0 / 255.0).min(1.0)).collect();
        let o = Tensor::from_vec(o, vec![3, h, w], Device::Cpu).unwrap();
        let s = snapback(&o, &r).unwrap();
        let sv: Vec<f32> = s.flatten_all().unwrap().to_vec1().unwrap();
        for (x, y) in sv.iter().zip(&a) {
            assert!((x - (y * 255.0).round() / 255.0).abs() < 1e-6);
        }
    }
}
