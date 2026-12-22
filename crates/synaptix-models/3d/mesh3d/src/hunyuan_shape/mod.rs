pub mod dit;
pub mod vae;

use self::dit::HunyuanShapeDit;
use self::vae::ShapeVaeDecoder;
use crate::error::Result;
use crate::hunyuan_paint::dinov2::DinoV2Giant;
use crate::mesh::Mesh3dData;
use crate::ops::randn_seeded;
use image::{imageops::FilterType, Rgb, RgbImage};
use std::path::Path;
use synaptix_bundle::Bundle;
use synaptix_core::device::Device;
use synaptix_core::dtype::DType;
use synaptix_core::tensor::Tensor;

#[derive(Clone, Copy, Debug)]
pub struct HunyuanShapeParams {
    pub steps: usize,
    pub guidance_scale: f32,
    pub octree_resolution: usize,
    pub box_v: f32,
    pub mc_level: f32,
    pub seed: u64,
}

impl Default for HunyuanShapeParams {
    fn default() -> Self {
        Self {
            steps: 30,
            guidance_scale: 5.0,
            octree_resolution: 384,
            box_v: 1.01,
            mc_level: 0.0,
            seed: 42,
        }
    }
}

pub struct HunyuanShapeModel {
    bundle: Bundle,
    device: Device,
    dtype: DType,
}

fn prepare_hunyuan_shape_image(img: &RgbImage, size: u32, border_ratio: f32) -> RgbImage {
    let (w, h) = img.dimensions();
    let corners = [
        img.get_pixel(0, 0).0,
        img.get_pixel(w.saturating_sub(1), 0).0,
        img.get_pixel(0, h.saturating_sub(1)).0,
        img.get_pixel(w.saturating_sub(1), h.saturating_sub(1)).0,
    ];
    let bg = [
        corners.iter().map(|c| c[0] as f32).sum::<f32>() * 0.25,
        corners.iter().map(|c| c[1] as f32).sum::<f32>() * 0.25,
        corners.iter().map(|c| c[2] as f32).sum::<f32>() * 0.25,
    ];
    let mut x0 = w;
    let mut y0 = h;
    let mut x1 = 0u32;
    let mut y1 = 0u32;
    for y in 0..h {
        for x in 0..w {
            let p = img.get_pixel(x, y).0;
            let dist = ((p[0] as f32 - bg[0]).powi(2)
                + (p[1] as f32 - bg[1]).powi(2)
                + (p[2] as f32 - bg[2]).powi(2))
            .sqrt();
            if dist > 26.0 {
                x0 = x0.min(x);
                y0 = y0.min(y);
                x1 = x1.max(x);
                y1 = y1.max(y);
            }
        }
    }
    if x1 <= x0 || y1 <= y0 {
        x0 = 0;
        y0 = 0;
        x1 = w.saturating_sub(1);
        y1 = h.saturating_sub(1);
    }
    let cw = (x1 - x0 + 1).max(1);
    let ch = (y1 - y0 + 1).max(1);
    let mut fg_crop = RgbImage::from_pixel(cw, ch, Rgb([255, 255, 255]));
    for y in 0..ch {
        for x in 0..cw {
            let p = img.get_pixel(x0 + x, y0 + y).0;
            let dist = ((p[0] as f32 - bg[0]).powi(2)
                + (p[1] as f32 - bg[1]).powi(2)
                + (p[2] as f32 - bg[2]).powi(2))
            .sqrt();
            let a = ((dist - 16.0) / 20.0).clamp(0.0, 1.0);
            let r = (255.0 * (1.0 - a) + p[0] as f32 * a).round() as u8;
            let g = (255.0 * (1.0 - a) + p[1] as f32 * a).round() as u8;
            let b = (255.0 * (1.0 - a) + p[2] as f32 * a).round() as u8;
            fg_crop.put_pixel(x, y, Rgb([r, g, b]));
        }
    }

    let desired = ((size as f32) * (1.0 - border_ratio)).round().max(16.0);
    let sc = desired / (cw.max(ch) as f32);
    let nw = ((cw as f32 * sc).round() as u32).clamp(1, size);
    let nh = ((ch as f32 * sc).round() as u32).clamp(1, size);
    let resized = image::imageops::resize(&fg_crop, nw, nh, FilterType::CatmullRom);
    let mut canvas = RgbImage::from_pixel(size, size, Rgb([255, 255, 255]));
    let ox = (size - nw) / 2;
    let oy = (size - nh) / 2;
    for y in 0..nh {
        for x in 0..nw {
            canvas.put_pixel(ox + x, oy + y, *resized.get_pixel(x, y));
        }
    }
    canvas
}

impl HunyuanShapeModel {
    pub fn open(bundle_path: &Path, device: Device, dtype: DType) -> Result<Self> {
        let bundle = Bundle::open(bundle_path)?;
        Ok(Self {
            bundle,
            device,
            dtype,
        })
    }

    pub fn generate_mesh(&self, image: &RgbImage, params: &HunyuanShapeParams) -> Result<Mesh3dData> {
        let _ng = synaptix_core::grad::NoGradGuard::new();
        let prep = prepare_hunyuan_shape_image(image, 512, 0.15);
        let dino = DinoV2Giant::load_from_component(
            &self.bundle,
            "conditioner",
            "",
            self.device,
            self.dtype,
        )?;
        let cond = dino.encode_sized(&prep, 518, None)?;
        let uncond = Tensor::zeros(cond.dims(), self.dtype, self.device)?;
        drop(dino);

        let dit = HunyuanShapeDit::load_from_bundle(&self.bundle, self.device, self.dtype)?;
        let mut latents = randn_seeded(&[1, 4096, 64], params.seed, self.device, self.dtype)?;
        let steps = params.steps.max(1);
        let mut sigmas = Vec::with_capacity(steps + 1);
        for i in 0..steps {
            let s = if steps == 1 {
                0.0
            } else {
                (i as f32) / ((steps - 1) as f32)
            };
            sigmas.push(s);
        }
        sigmas.push(1.0);

        let use_cfg = params.guidance_scale > 1.01;
        let cond_cat = if use_cfg {
            Some(Tensor::cat(&[&cond, &uncond], 0)?)
        } else {
            None
        };

        for i in 0..steps {
            let sigma = sigmas[i];
            let sigma_next = sigmas[i + 1];
            let dt = sigma_next - sigma;
            let pred = if let Some(ref c_cat) = cond_cat {
                let lat_cat = Tensor::cat(&[&latents, &latents], 0)?;
                let out = dit.forward(&lat_cat, sigma, c_cat)?;
                let p_c = out.narrow(0, 0, 1)?.contiguous()?;
                let p_u = out.narrow(0, 1, 1)?.contiguous()?;
                p_u.add(&p_c.sub(&p_u)?.mul_scalar(params.guidance_scale)?)?
            } else {
                dit.forward(&latents, sigma, &cond)?
            };
            let lat_f32 = latents
                .to_dtype(DType::F32)?
                .add(&pred.to_dtype(DType::F32)?.mul_scalar(dt)?)?;
            latents = lat_f32.to_dtype(self.dtype)?;
        }
        drop(dit);

        let vae = ShapeVaeDecoder::load_from_bundle(&self.bundle, self.device, self.dtype)?;
        let decoded = vae.decode_latents(&latents)?;
        vae.latents_to_mesh(&decoded, params.octree_resolution, params.box_v, params.mc_level)
    }
}
