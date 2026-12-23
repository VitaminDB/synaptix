//! VAE FLUX.2 (`AutoencoderKLFlux2`): обычный diffusers-энкодер/декодер на
//! 32 латентных канала с `quant_conv`/`post_quant_conv`, плюс то, что делает
//! пайплайн: пакет 2×2 → 128 каналов и нормировка статистикой BatchNorm VAE
//! (`bn.running_mean/var`). Считается в F32 — в F16/BF16 декодер
//! переполняется.

use synaptix_core::{device::Device, dtype::DType, error::Result, tensor::Tensor};
use synaptix_nn::vae::{AutoencoderKlConfig, AutoencoderKlDecoder, AutoencoderKlEncoder};

use crate::config::Flux2VaeConfig;
use crate::memory;
use crate::source::Weights;

pub fn kl_config(c: &Flux2VaeConfig) -> AutoencoderKlConfig {
    AutoencoderKlConfig {
        in_channels: 3,
        out_channels: 3,
        latent_channels: c.latent_channels,
        block_out_channels: c.block_out_channels.clone(),
        layers_per_block: c.layers_per_block,
        norm_num_groups: c.norm_num_groups,
        norm_eps: 1e-6,
        scaling_factor: 1.0,
        shift_factor: None,
        use_quant_conv: c.use_quant_conv && c.use_post_quant_conv,
    }
}

/// `(mean, std)` BatchNorm-статистики `[1, 4·latent, 1, 1]` в F32.
fn bn_stats(w: &Weights, c: &Flux2VaeConfig, dev: Device) -> Result<(Tensor, Tensor)> {
    let ch = 4 * c.latent_channels;
    let mean = w.get("bn.running_mean", dev, DType::F32)?.reshape((1, ch, 1, 1))?;
    let var = w.get("bn.running_var", dev, DType::F32)?.reshape((1, ch, 1, 1))?;
    let std = var.add_scalar(c.batch_norm_eps as f32)?.sqrt()?;
    Ok((mean, std))
}

/// `[B, C, H, W]` → `[B, 4C, H/2, W/2]` (порядок `permute(0,1,3,5,2,4)`).
pub fn patchify(x: &Tensor) -> Result<Tensor> {
    let d = x.dims();
    let (b, c, h, w) = (d[0], d[1], d[2], d[3]);
    x.reshape(vec![b, c, h / 2, 2, w / 2, 2])?
        .permute([0, 1, 3, 5, 2, 4])?
        .contiguous()?
        .reshape((b, c * 4, h / 2, w / 2))
}

/// Обратное к [`patchify`] (`permute(0,1,4,2,5,3)`).
pub fn unpatchify(x: &Tensor) -> Result<Tensor> {
    let d = x.dims();
    let (b, c4, h, w) = (d[0], d[1], d[2], d[3]);
    let c = c4 / 4;
    x.reshape(vec![b, c, 2, 2, h, w])?
        .permute([0, 1, 4, 2, 5, 3])?
        .contiguous()?
        .reshape((b, c, h * 2, w * 2))
}

pub struct Flux2VaeDecoder {
    dec: AutoencoderKlDecoder,
    mean: Tensor,
    std: Tensor,
    dev: Device,
}

impl Flux2VaeDecoder {
    pub fn load(w: &Weights, c: &Flux2VaeConfig, dev: Device) -> Result<Self> {
        let (mean, std) = bn_stats(w, c, dev)?;
        let dec = {
            let _g = memory::weights_guard(dev);
            AutoencoderKlDecoder::load(&kl_config(c), &|n| w.get(n, dev, DType::F32))?
        };
        Ok(Self { dec, mean, std, dev })
    }

    pub fn decode(&self, latent: &Tensor) -> Result<Tensor> {
        let d = latent.dims();
        let (lh, lw) = (d[2], d[3]);
        const TILE_CAP: usize = 68;
        const OVERLAP: usize = 8;
        if lh <= TILE_CAP && lw <= TILE_CAP {
            return self.decode_single(latent);
        }
        let ys = tile_starts(lh, TILE_CAP, OVERLAP);
        let xs = tile_starts(lw, TILE_CAP, OVERLAP);
        let out_h = lh * 16;
        let out_w = lw * 16;
        let ov_px = OVERLAP * 16;
        let mut acc = vec![0.0f32; 3 * out_h * out_w];
        let mut wsum = vec![0.0f32; out_h * out_w];

        for &ty in &ys {
            let th = TILE_CAP.min(lh - ty);
            let y0 = ty * 16;
            let py_h = th * 16;
            let y1 = y0 + py_h;
            for &tx in &xs {
                let tw = TILE_CAP.min(lw - tx);
                let x0 = tx * 16;
                let px_w = tw * 16;
                let x1 = x0 + px_w;
                let sub = latent
                    .narrow(2, ty, th)?
                    .narrow(3, tx, tw)?
                    .contiguous()?;
                let tile_img = self.decode_single(&sub)?;
                drop(sub);
                let raw = tile_img.flatten_all()?.to_vec1::<f32>()?;
                drop(tile_img);

                for py in 0..py_h {
                    let wy = feather_weight(py, py_h, y0 > 0, y1 < out_h, ov_px);
                    let gy = y0 + py;
                    for px in 0..px_w {
                        let wx = feather_weight(px, px_w, x0 > 0, x1 < out_w, ov_px);
                        let w = wy * wx;
                        let gx = x0 + px;
                        let gi = gy * out_w + gx;
                        let li = py * px_w + px;
                        wsum[gi] += w;
                        acc[gi] += raw[li] * w;
                        acc[out_h * out_w + gi] += raw[py_h * px_w + li] * w;
                        acc[2 * out_h * out_w + gi] += raw[2 * py_h * px_w + li] * w;
                    }
                }
            }
        }
        let hw = out_h * out_w;
        for i in 0..hw {
            let inv = 1.0 / wsum[i].max(1e-6);
            acc[i] *= inv;
            acc[hw + i] *= inv;
            acc[2 * hw + i] *= inv;
        }
        Tensor::from_vec(acc, (3, out_h, out_w), Device::Cpu)
    }

    fn decode_single(&self, latent: &Tensor) -> Result<Tensor> {
        let lat = latent
            .to_device(self.dev)?
            .to_dtype(DType::F32)?
            .broadcast_mul(&self.std)?
            .broadcast_add(&self.mean)?;
        let z = unpatchify(&lat)?;
        drop(lat);
        let image = self.dec.decode(&z)?;
        drop(z);
        let image = image.affine(0.5, 0.5)?.clamp(0.0, 1.0)?;
        let d = image.dims().to_vec();
        let out = image
            .reshape(vec![d[1], d[2], d[3]])?
            .contiguous()?
            .to_device(Device::Cpu)?;
        drop(image);
        Ok(out)
    }
}

fn tile_starts(len: usize, cap: usize, overlap: usize) -> Vec<usize> {
    if len <= cap {
        return vec![0];
    }
    let stride = cap.saturating_sub(overlap).max(1);
    let mut starts = Vec::new();
    let mut pos = 0usize;
    while pos + cap < len {
        starts.push(pos);
        pos += stride;
    }
    let last = len - cap;
    if starts.last().copied() != Some(last) {
        starts.push(last);
    }
    starts
}

fn feather_weight(pos: usize, len: usize, blend_lo: bool, blend_hi: bool, ov: usize) -> f32 {
    let mut w = 1.0f32;
    if blend_lo && pos < ov {
        w = w.min((pos as f32 + 0.5) / ov as f32);
    }
    if blend_hi && pos + ov >= len {
        let dist = len - 1 - pos;
        w = w.min((dist as f32 + 0.5) / ov as f32);
    }
    w.max(1e-4)
}

pub struct Flux2VaeEncoder {
    enc: AutoencoderKlEncoder,
    mean: Tensor,
    std: Tensor,
    dev: Device,
}

impl Flux2VaeEncoder {
    pub fn load(w: &Weights, c: &Flux2VaeConfig, dev: Device) -> Result<Self> {
        let (mean, std) = bn_stats(w, c, dev)?;
        let enc = {
            let _g = memory::weights_guard(dev);
            AutoencoderKlEncoder::load(&kl_config(c), &|n| w.get(n, dev, DType::F32))?
        };
        Ok(Self { enc, mean, std, dev })
    }

    pub fn encode(&self, image: &Tensor) -> Result<Tensor> {
        let d = image.dims().to_vec();
        let x = image
            .to_device(self.dev)?
            .to_dtype(DType::F32)?
            .reshape(vec![1, d[0], d[1], d[2]])?
            .affine(2.0, -1.0)?;
        let moments = self.enc.encode(&x)?;
        drop(x);
        let (mean_z, _logvar) = self.enc.split_moments(&moments)?;
        let p = patchify(&mean_z.contiguous()?)?;
        let out = p.broadcast_sub(&self.mean)?.broadcast_div(&self.std)?;
        drop((moments, mean_z, p));
        Ok(out)
    }
}

pub fn decode(w: &Weights, c: &Flux2VaeConfig, dev: Device, latent: &Tensor) -> Result<Tensor> {
    let dec = Flux2VaeDecoder::load(w, c, dev)?;
    let out = dec.decode(latent)?;
    drop(dec);
    memory::release_pools(dev);
    Ok(out)
}

pub fn encode(w: &Weights, c: &Flux2VaeConfig, dev: Device, image: &Tensor) -> Result<Tensor> {
    let enc = Flux2VaeEncoder::load(w, c, dev)?;
    let out = enc.encode(image)?;
    drop(enc);
    memory::release_pools(dev);
    Ok(out)
}
