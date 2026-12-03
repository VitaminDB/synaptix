//! Плиточный пайплайн Kandinsky ImageSR 2.0: плитка → (бикубика) → VAE →
//! один шаг DiT → VAE → сведение окнами Ханна.

use std::path::Path;
use std::time::Instant;

use synaptix_core::{device::Device, dtype::DType, grad::no_grad, tensor::Tensor};
use synaptix_image_qwen::memory;
use synaptix_image_qwen::source::QwenImageSource;
use synaptix_nn::vae::{AutoencoderKlConfig, AutoencoderKlDecoder, AutoencoderKlEncoder};

use crate::config::{creativity_timestep, DitConfig, PipelineConfig};
use crate::image::{pad_to_min, resize_bicubic, tile_positions, window, Planar};
use crate::transformer::KandinskyDit;
use crate::{KandinskySrError, Result};

/// Замеры прогона, мс.
#[derive(Debug, Default, Clone)]
pub struct SrStats {
    pub tiles: usize,
    pub resize_ms: f64,
    pub encode_ms: f64,
    pub dit_ms: f64,
    pub decode_ms: f64,
    pub total_ms: f64,
}

pub struct KandinskySr {
    pub dit: KandinskyDit,
    pub pipe: PipelineConfig,
    encoder: AutoencoderKlEncoder,
    decoder: AutoencoderKlDecoder,
    scaling: f32,
    device: Device,
    vae_dtype: DType,
}

fn vae_config(bytes: Option<Vec<u8>>) -> AutoencoderKlConfig {
    let mut c = AutoencoderKlConfig::flux();
    if let Some(v) = bytes.and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok()) {
        if let Some(s) = v.get("scaling_factor").and_then(|x| x.as_f64()) {
            c.scaling_factor = s as f32;
        }
    }
    c
}

fn sync(dev: Device) {
    if let Device::Cuda(o) = dev {
        let _ = synaptix_core::device::cuda::synchronize_all(o);
    }
}

impl KandinskySr {
    /// Бандл `.syn` или каталог diffusers. DiT и VAE — в `dtype` (BF16).
    pub fn load(path: impl AsRef<Path>, device: Device, dtype: DType) -> Result<Self> {
        let src = QwenImageSource::open(path)?;
        let cfg = DitConfig::from_json(&src.read("transformer/config.json")?)?;
        let pipe = PipelineConfig::from_json(&src.read("model_index.json")?)?;
        if pipe.tile_size != cfg.baked_latent_size * 8 {
            return Err(KandinskySrError::Config(format!(
                "плитка {} не совпадает с запечённым латентом {}",
                pipe.tile_size, cfg.baked_latent_size
            )));
        }
        let vc = vae_config(src.read_opt("vae/config.json"));
        let tw = src.weights("transformer")?;
        let vw = src.weights("vae")?;
        let _g = memory::weights_guard(device);
        let dit = KandinskyDit::load(&tw, &cfg, device, dtype)?;
        // VAE — в типе DiT, как у оригинала (pipeline целиком в BF16): на карте
        // в 2,4 раза быстрее F32 при той же разнице с точным счётом, что у
        // оригинала. `KSR_VAE_DTYPE=f32` — точнее (ближе к F32-эталону).
        let vae_dtype = match std::env::var("KSR_VAE_DTYPE").as_deref() {
            Ok("f32") => DType::F32,
            Ok("bf16") => DType::BF16,
            _ if device.is_cuda() => dtype,
            _ => DType::F32,
        };
        let getv = |n: &str| vw.get(n, device, vae_dtype);
        let encoder = AutoencoderKlEncoder::load(&vc, &getv)?;
        let decoder = AutoencoderKlDecoder::load(&vc, &getv)?;
        Ok(Self { dit, pipe, encoder, decoder, scaling: vc.scaling_factor, device, vae_dtype })
    }

    pub fn device(&self) -> Device {
        self.device
    }

    /// `t` по множителю и креативности 0..8.
    pub fn timestep(&self, factor: usize, creativity: u8) -> Result<f32> {
        creativity_timestep(&self.pipe, factor, creativity)
    }

    /// Плитка `[3, T, T]` в [0, 1] → латент `[1, 16, T/8, T/8]` (`mode()·scaling`).
    pub fn encode(&self, tile: &Planar) -> Result<Tensor> {
        let x = Tensor::from_vec(tile.data.clone(), vec![1, 3, tile.h, tile.w], self.device)?.affine(2.0, -1.0)?.to_dtype(self.vae_dtype)?;
        let moments = self.encoder.encode(&x)?;
        let (mean, _) = self.encoder.split_moments(&moments)?;
        Ok(mean.contiguous()?.to_dtype(DType::F32)?.mul_scalar(self.scaling)?)
    }

    /// Латент → плитка в [0, 1].
    pub fn decode(&self, latent: &Tensor) -> Result<Planar> {
        let img = self.decoder.decode(&latent.mul_scalar(1.0 / self.scaling)?.to_dtype(self.vae_dtype)?)?;
        let img = img.to_dtype(DType::F32)?.clamp(-1.0, 1.0)?.affine(0.5, 0.5)?;
        let d = img.dims().to_vec();
        let data = img.to_device(Device::Cpu)?.flatten_all()?.to_vec1::<f32>()?;
        Ok(Planar { w: d[3], h: d[2], data })
    }

    /// Один шаг: латент плитки → исправленный латент `lq − t·v`.
    pub fn correct(&self, lq: &Tensor, t: f32) -> Result<Tensor> {
        let ti = self.dit.config().timestep_index(t)?;
        let v = self.dit.forward(lq, ti)?;
        Ok(lq.sub(&v.mul_scalar(t)?)?)
    }

    /// Улучшить/увеличить картинку. `progress(готово, всего)` — по плиткам.
    pub fn upscale(
        &self,
        img: &Planar,
        factor: usize,
        t: f32,
        progress: &mut dyn FnMut(usize, usize),
    ) -> Result<(Planar, SrStats)> {
        if !self.pipe.upscale_factors.contains(&factor) {
            return Err(KandinskySrError::Config(format!("множитель ×{factor} не поддержан: {:?}", self.pipe.upscale_factors)));
        }
        let tile = self.pipe.tile_size;
        if tile % factor != 0 {
            return Err(KandinskySrError::Config(format!("плитка {tile} не делится на ×{factor}")));
        }
        self.dit.config().timestep_index(t)?;
        let t_all = Instant::now();
        let mut st = SrStats::default();
        let lq_tile = tile / factor;
        let stride = ((lq_tile as f64 * (1.0 - self.pipe.overlap as f64)) as usize).max(1);
        let padded = pad_to_min(img, lq_tile);
        let tops = tile_positions(padded.h, lq_tile, stride);
        let lefts = tile_positions(padded.w, lq_tile, stride);
        let (ow, oh) = (padded.w * factor, padded.h * factor);
        let mut acc = Planar::zeros(ow, oh);
        let mut wsum = vec![0f32; ow * oh];
        let total = tops.len() * lefts.len();
        st.tiles = total;
        let mut done = 0;
        for (r, &top) in tops.iter().enumerate() {
            for (c, &left) in lefts.iter().enumerate() {
                let t0 = Instant::now();
                let mut lq = padded.crop(left, top, lq_tile, lq_tile);
                if factor != 1 {
                    lq = resize_bicubic(&lq, tile, tile);
                } else {
                    lq.data.iter_mut().for_each(|v| *v = v.clamp(0.0, 1.0));
                }
                st.resize_ms += t0.elapsed().as_secs_f64() * 1e3;
                let out = no_grad(|| -> Result<Planar> {
                    let t1 = Instant::now();
                    let z = self.encode(&lq)?;
                    sync(self.device);
                    st.encode_ms += t1.elapsed().as_secs_f64() * 1e3;
                    let t2 = Instant::now();
                    let zc = self.correct(&z, t)?;
                    drop(z);
                    sync(self.device);
                    st.dit_ms += t2.elapsed().as_secs_f64() * 1e3;
                    let t3 = Instant::now();
                    let p = self.decode(&zc)?;
                    st.decode_ms += t3.elapsed().as_secs_f64() * 1e3;
                    Ok(p)
                })?;
                let win = window(tile, tile, r == 0, r == tops.len() - 1, c == 0, c == lefts.len() - 1);
                let (y0, x0) = (top * factor, left * factor);
                for y in 0..tile {
                    for x in 0..tile {
                        let wv = win[y * tile + x];
                        let o = (y0 + y) * ow + x0 + x;
                        wsum[o] += wv;
                        for ch in 0..3 {
                            acc.data[ch * ow * oh + o] += out.data[ch * tile * tile + y * tile + x] * wv;
                        }
                    }
                }
                done += 1;
                progress(done, total);
            }
        }
        for ch in 0..3 {
            for (i, w) in wsum.iter().enumerate() {
                acc.data[ch * ow * oh + i] /= w.max(1e-6);
            }
        }
        let result = acc.crop(0, 0, img.w * factor, img.h * factor);
        st.total_ms = t_all.elapsed().as_secs_f64() * 1e3;
        Ok((result, st))
    }
}
