pub mod dit;
pub mod sparse;

use self::dit::StageTransformer;
use self::sparse::{
    calc_window_partition, extract_sparse_sdf_surface_nets, voxelize_mesh_patches, SparseRope3D,
};
use crate::dinov3::DinoV3Encoder;
use crate::error::{Mesh3dError, Result};
use crate::mesh::Mesh3dData;
use crate::ops::randn_seeded;
use image::RgbImage;
use serde::Deserialize;
use std::path::Path;
use synaptix_bundle::Bundle;
use synaptix_core::device::Device;
use synaptix_core::dtype::DType;
use synaptix_core::tensor::Tensor;

#[derive(Clone, Debug, Deserialize)]
pub struct Direct3dV3DenoiserConfig {
    #[serde(default = "def_in_ch")]
    pub in_channels: usize,
    #[serde(default = "def_hidden")]
    pub hidden_size: usize,
    #[serde(default = "def_ctx")]
    pub context_dim: usize,
    #[serde(default = "def_depth")]
    pub depth: usize,
    #[serde(default = "def_heads")]
    pub num_heads: usize,
    #[serde(default = "def_patch")]
    pub patch_size: usize,
    #[serde(default = "def_dec_hidden")]
    pub decoder_hidden_size: usize,
    #[serde(default = "def_dec_blocks")]
    pub num_decoder_blocks: usize,
    #[serde(default = "def_win")]
    pub window_size: usize,
    #[serde(default = "def_shift")]
    pub shift_window: usize,
    #[serde(default = "def_tfac")]
    pub time_factor: f32,
}

fn def_in_ch() -> usize { 1 }
fn def_hidden() -> usize { 1536 }
fn def_ctx() -> usize { 5120 }
fn def_depth() -> usize { 22 }
fn def_heads() -> usize { 16 }
fn def_patch() -> usize { 8 }
fn def_dec_hidden() -> usize { 4 }
fn def_dec_blocks() -> usize { 2 }
fn def_win() -> usize { 32 }
fn def_shift() -> usize { 16 }
fn def_tfac() -> f32 { 1000.0 }

impl Default for Direct3dV3DenoiserConfig {
    fn default() -> Self {
        Self {
            in_channels: 1,
            hidden_size: 1536,
            context_dim: 5120,
            depth: 22,
            num_heads: 16,
            patch_size: 8,
            decoder_hidden_size: 4,
            num_decoder_blocks: 2,
            window_size: 32,
            shift_window: 16,
            time_factor: 1000.0,
        }
    }
}

#[derive(Clone, Debug, Deserialize)]
pub struct Direct3dV3Config {
    #[serde(default = "def_res")]
    pub resolution: usize,
    #[serde(default = "def_mc")]
    pub mc_threshold: f32,
    #[serde(default = "def_img")]
    pub image_size: u32,
    #[serde(default)]
    pub denoiser: Direct3dV3DenoiserConfig,
}

fn def_res() -> usize { 512 }
fn def_mc() -> f32 { 0.1 }
fn def_img() -> u32 { 512 }

impl Default for Direct3dV3Config {
    fn default() -> Self {
        Self {
            resolution: 512,
            mc_threshold: 0.1,
            image_size: 512,
            denoiser: Direct3dV3DenoiserConfig::default(),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Direct3dV3Params {
    pub resolution: usize,
    pub steps: usize,
    pub guidance_scale: f32,
    pub cfg_interval: (f32, f32),
    pub seed: u64,
    pub mc_threshold: f32,
}

impl Default for Direct3dV3Params {
    fn default() -> Self {
        Self {
            resolution: 1024,
            steps: 15,
            guidance_scale: 4.0,
            cfg_interval: (0.1, 0.9),
            seed: 42,
            mc_threshold: 0.1,
        }
    }
}

pub struct Direct3dV3Model {
    bundle: Bundle,
    device: Device,
    dtype: DType,
}

fn prepare_direct3d_image(img: &RgbImage) -> RgbImage {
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
    let cw = x1 - x0 + 1;
    let ch = y1 - y0 + 1;
    let side = cw.max(ch);
    let pad_l = (side - cw) / 2;
    let pad_t = (side - ch) / 2;
    let mut out = RgbImage::from_pixel(side, side, image::Rgb([255, 255, 255]));
    for y in 0..ch {
        for x in 0..cw {
            let p = img.get_pixel(x0 + x, y0 + y).0;
            let dist = ((p[0] as f32 - bg[0]).powi(2)
                + (p[1] as f32 - bg[1]).powi(2)
                + (p[2] as f32 - bg[2]).powi(2))
            .sqrt();
            let a = ((dist - 16.0) / 20.0).clamp(0.0, 1.0);
            let r = (127.0 * (1.0 - a) + p[0] as f32 * a).round() as u8;
            let g = (127.0 * (1.0 - a) + p[1] as f32 * a).round() as u8;
            let b = (127.0 * (1.0 - a) + p[2] as f32 * a).round() as u8;
            out.put_pixel(pad_l + x, pad_t + y, image::Rgb([b, g, r]));
        }
    }
    out
}

impl Direct3dV3Model {
    pub fn open(bundle_path: &Path, device: Device, dtype: DType) -> Result<Self> {
        let bundle = Bundle::open(bundle_path)?;
        Ok(Self {
            bundle,
            device,
            dtype,
        })
    }

    pub fn refine_mesh(
        &self,
        coarse: &Mesh3dData,
        image: &RgbImage,
        params: &Direct3dV3Params,
    ) -> Result<Mesh3dData> {
        let _ng = synaptix_core::grad::NoGradGuard::new();
        let prep_img = prepare_direct3d_image(image);
        let taps = [3usize, 7, 15, 31];

        let stage_list: &[usize] = match params.resolution {
            r if r >= 1536 => &[512, 1024, 1536],
            r if r >= 1024 => &[512, 1024],
            _ => &[512],
        };

        let mut cur_mesh = coarse.clone();
        for &res in stage_list {
            let stage_name = format!("shape_transformers_{res}");
            let stage = StageTransformer::load(&self.bundle, &stage_name, self.device, self.dtype)?;
            let dino = DinoV3Encoder::load_from_bundle(&self.bundle, self.device, self.dtype)?;
            let cond = dino.encode_image_layers(&prep_img, stage.cfg.image_size, &taps)?;
            let uncond = Tensor::zeros(cond.dims(), self.dtype, self.device)?;
            drop(dino);
            let p = stage.cfg.denoiser.patch_size;
            let p3 = p * p * p;
            let hd = stage.cfg.denoiser.hidden_size / stage.cfg.denoiser.num_heads;
            let coords = voxelize_mesh_patches(&cur_mesh, res, p, 90_000);
            if coords.is_empty() {
                return Err(Mesh3dError::Model("Direct3D-V3: no occupied patches".into()));
            }
            let n_tok = coords.len();
            let rope = SparseRope3D::build(&coords, hd, self.device)?;
            let w0 = calc_window_partition(&coords, stage.cfg.denoiser.window_size as i32, 0, self.device)?;
            let w1 = calc_window_partition(
                &coords,
                stage.cfg.denoiser.window_size as i32,
                stage.cfg.denoiser.shift_window as i32,
                self.device,
            )?;

            let cond_kv = stage.precompute_cross_kv(&cond)?;
            let uncond_kv = stage.precompute_cross_kv(&uncond)?;
            drop(cond);
            drop(uncond);

            let mut z = randn_seeded(&[n_tok, p3], params.seed, self.device, self.dtype)?;
            let steps = params.steps.max(1);
            for s in 0..steps {
                let t0 = (s as f32) / (steps as f32);
                let t1 = ((s + 1) as f32) / (steps as f32);
                let x_cond = stage.forward(&z, t0, &cond_kv, &rope, &w0, &w1)?;
                let x0 = if t0 < params.cfg_interval.1
                    && (params.cfg_interval.0 == 0.0 || t0 > params.cfg_interval.0)
                    && params.guidance_scale > 1.01
                {
                    let x_uncond = stage.forward(&z, t0, &uncond_kv, &rope, &w0, &w1)?;
                    x_uncond.add(&x_cond.sub(&x_uncond)?.mul_scalar(params.guidance_scale)?)?
                } else {
                    x_cond
                };
                let x0 = x0.clamp(-1.0, 1.0)?;
                let eps = randn_seeded(
                    &[n_tok, p3],
                    params.seed.wrapping_add((s as u64 + 1) * 131),
                    self.device,
                    self.dtype,
                )?;
                z = x0.mul_scalar(t1)?.add(&eps.mul_scalar(1.0 - t1)?)?;
            }

            let sdf_raw = z
                .to_dtype(DType::F32)?
                .to_device(Device::Cpu)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            cur_mesh = extract_sparse_sdf_surface_nets(
                &sdf_raw,
                &coords,
                res,
                p,
                stage.cfg.mc_threshold,
            );
        }

        cur_mesh.unwrap_triplanar_atlas();
        Ok(cur_mesh)
    }

    pub fn generate_mesh(&self, image: &RgbImage, params: &Direct3dV3Params) -> Result<Mesh3dData> {
        let mut cube = Mesh3dData {
            positions: vec![
                [-0.5, -0.5, -0.5], [0.5, -0.5, -0.5], [0.5, 0.5, -0.5], [-0.5, 0.5, -0.5],
                [-0.5, -0.5, 0.5], [0.5, -0.5, 0.5], [0.5, 0.5, 0.5], [-0.5, 0.5, 0.5],
            ],
            normals: Vec::new(),
            tangents: Vec::new(),
            uvs: Vec::new(),
            indices: vec![
                0, 1, 2, 0, 2, 3, 4, 6, 5, 4, 7, 6,
                0, 4, 5, 0, 5, 1, 2, 6, 7, 2, 7, 3,
                0, 3, 7, 0, 7, 4, 1, 5, 6, 1, 6, 2,
            ],
        };
        cube.recompute_normals();
        self.refine_mesh(&cube, image, params)
    }
}
