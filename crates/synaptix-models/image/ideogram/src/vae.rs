//! VAE Ideogram 4.6 — тот же `AutoencoderKLFlux2` (32 канала), но
//! нормировка латента своя: сдвиг/масштаб из `latent_norm.py` на каждый
//! слот пакета 2×2 в порядке `(строка, столбец, канал)` (статистика
//! BatchNorm VAE не используется). Выход пакуется 2×2 → 128, референсы —
//! 4×4 → 512. Считается в F32 (в F16/BF16 декодер переполняется).

use synaptix_core::{device::Device, dtype::DType, error::Result, tensor::Tensor};
use synaptix_image_flux2::config::Flux2VaeConfig;
use synaptix_image_flux2::memory;
use synaptix_image_flux2::source::Weights;
use synaptix_image_flux2::vae::kl_config;
use synaptix_nn::vae::{AutoencoderKlDecoder, AutoencoderKlEncoder};

use crate::config::{AE_CHANNELS, PATCH, REF_PATCH};
use crate::latent_norm::{LATENT_SCALE, LATENT_SHIFT};

/// Статистика как `[1, C, 1, 2, 1, 2]`: элемент `(c, pr, pc)` — слот
/// `(pr·2 + pc)·C + c`.
fn tiled(v: &[f32; 128], dev: Device) -> Result<Tensor> {
    let c = AE_CHANNELS;
    let mut out = vec![0f32; 128];
    for ch in 0..c {
        for pr in 0..PATCH {
            for pc in 0..PATCH {
                out[(ch * PATCH + pr) * PATCH + pc] = v[(pr * PATCH + pc) * c + ch];
            }
        }
    }
    Tensor::from_vec(out, vec![1, c, 1, PATCH, 1, PATCH], dev)
}

/// Картинка `[3, H, W]` в [0, 1] (стороны кратны 32) → токены референса
/// `[gh·gw, 512]` (F32, на `dev`) и сетка `(gh, gw)`. Кодируется мода
/// распределения (первые 32 канала моментов).
pub fn encode_reference(w: &Weights, c: &Flux2VaeConfig, dev: Device, image: &Tensor) -> Result<(Tensor, (usize, usize))> {
    let d = image.dims().to_vec();
    let (hh, ww) = (d[1], d[2]);
    let x = image.to_device(dev)?.to_dtype(DType::F32)?.reshape(vec![1, 3, hh, ww])?.affine(2.0, -1.0)?;
    let enc = {
        let _g = memory::weights_guard(dev);
        AutoencoderKlEncoder::load(&kl_config(c), &|n| w.get(n, dev, DType::F32))?
    };
    let moments = enc.encode(&x)?;
    drop((x, enc));
    let z = moments.narrow(1, 0, AE_CHANNELS)?.contiguous()?;
    drop(moments);
    let ch = AE_CHANNELS;
    let (lh, lw) = (hh / 8, ww / 8);
    let z = z
        .reshape(vec![1, ch, lh / PATCH, PATCH, lw / PATCH, PATCH])?
        .broadcast_sub(&tiled(&LATENT_SHIFT, dev)?)?
        .broadcast_div(&tiled(&LATENT_SCALE, dev)?)?;
    let (gh, gw) = (lh / REF_PATCH, lw / REF_PATCH);
    // (строка пакета, столбец пакета, канал) — младшие оси.
    let tokens = z
        .reshape(vec![ch, gh, REF_PATCH, gw, REF_PATCH])?
        .permute([1, 3, 2, 4, 0])?
        .contiguous()?
        .reshape((gh * gw, ch * REF_PATCH * REF_PATCH))?;
    memory::release_pools(dev);
    Ok((tokens, (gh, gw)))
}

/// Масштаб VAE FLUX.2: пиксель латента — 8×8 пикселей картинки.
const VAE_SCALE: usize = 8;
/// Перекрытие плиток декода, пикселей (швы смешиваются линейно).
const TILE_OVERLAP: usize = 128;

/// Пик активаций декодера F32 на пиксель выхода с запасом: замер OOM на
/// 3072×2272 — 24,6 ГБ живых буферов (2×7,1 + 2×3,6 ГБ на 256 и 128 каналов
/// и мелочь), ≈3,5 КБ на пиксель; берём 4 КБ.
fn decode_bytes(w: usize, h: usize) -> usize {
    4096 * w * h + (1 << 30)
}

/// Плитка декода (сторона, px) — если картинка целиком не влезает в 85 %
/// свободной видеопамяти; `None` — декод целиком, как у эталона.
fn decode_tile(w: usize, h: usize, free: usize) -> Option<usize> {
    let budget = free / 100 * 85;
    if decode_bytes(w, h) <= budget {
        return None;
    }
    [2048, 1536, 1024, 768, 512].into_iter().find(|&t| t < w.max(h) && decode_bytes(t, t) <= budget).or(Some(512))
}

/// Токены латента `[1, gh, gw, 128]` (нормированные) → картинка `[3, 16gh,
/// 16gw]` F32 в [0, 1] на CPU.
pub fn decode(w: &Weights, c: &Flux2VaeConfig, dev: Device, latent: &Tensor) -> Result<Tensor> {
    let d = latent.dims().to_vec();
    let (gh, gw, k) = (d[1], d[2], d[3]);
    let ch = AE_CHANNELS;
    let scale = Tensor::from_vec(LATENT_SCALE.to_vec(), (1, k), dev)?;
    let shift = Tensor::from_vec(LATENT_SHIFT.to_vec(), (1, k), dev)?;
    let z = latent
        .to_device(dev)?
        .to_dtype(DType::F32)?
        .reshape((gh * gw, k))?
        .broadcast_mul(&scale)?
        .broadcast_add(&shift)?
        .reshape(vec![gh, gw, PATCH, PATCH, ch])?
        .permute([4, 0, 2, 1, 3])?
        .contiguous()?
        .reshape((1, ch, gh * PATCH, gw * PATCH))?;
    let image = {
        let vae = {
            let _g = memory::weights_guard(dev);
            AutoencoderKlDecoder::load(&kl_config(c), &|n| w.get(n, dev, DType::F32))?
        };
        let (lh, lw) = (gh * PATCH, gw * PATCH);
        match decode_tile(lh * VAE_SCALE, lw * VAE_SCALE, memory::free_vram(dev)) {
            None => vae.decode(&z)?,
            Some(t) => {
                let (tile, stride) = (t / VAE_SCALE, (t - TILE_OVERLAP) / VAE_SCALE);
                eprintln!("[ideogram] VAE {}×{} плитками {t} px", lw * VAE_SCALE, lh * VAE_SCALE);
                synaptix_nn::vae::tiled::tiled(lh, lw, tile, stride, VAE_SCALE, 1, &mut |y0, x0, th, tw| {
                    vae.decode(&z.narrow(2, y0, th)?.narrow(3, x0, tw)?.contiguous()?)
                })?
            }
        }
    };
    drop(z);
    let image = image.affine(0.5, 0.5)?.clamp(0.0, 1.0)?;
    let dd = image.dims().to_vec();
    let out = image.reshape(vec![dd[1], dd[2], dd[3]])?.contiguous()?.to_device(Device::Cpu)?;
    drop(image);
    memory::release_pools(dev);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_tiles_only_when_memory_is_short() {
        let gb = 1usize << 30;
        assert_eq!(decode_tile(1024, 1024, 20 * gb), None);
        // замер: 3072×2272 при 23,4 ГБ свободных падал по памяти целиком
        assert_eq!(decode_tile(3072, 2272, 23 * gb + 400 * (1 << 20)), Some(2048));
        assert_eq!(decode_tile(3072, 2272, 6 * gb), Some(1024));
        assert_eq!(decode_tile(4320, 3232, 0), Some(512));
    }

    #[test]
    fn tiled_matches_slot_order() {
        let mut v = [0f32; 128];
        for (i, x) in v.iter_mut().enumerate() {
            *x = i as f32;
        }
        let t = tiled(&v, Device::Cpu).unwrap();
        let flat: Vec<f32> = t.flatten_all().unwrap().to_vec1().unwrap();
        // канал 3, строка 1, столбец 0 → слот (1·2+0)·32+3 = 67
        assert_eq!(flat[(3 * 2 + 1) * 2], 67.0);
        assert_eq!(flat[0], 0.0);
        assert_eq!(flat[1], 32.0); // канал 0, (0,1)
    }
}
