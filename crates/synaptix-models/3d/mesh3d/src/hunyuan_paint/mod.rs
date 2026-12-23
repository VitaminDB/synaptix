pub mod dinov2;
pub mod render;
pub mod unet;

use self::dinov2::DinoV2Giant;
use self::render::{
    bake_multiview_albedo_mr, default_six_views, normalize_mesh_for_paint,
    render_view_normal_pos_depth,
};
use self::unet::{attn::build_voxel_rope_table, UNet2p5D};
use crate::error::{Mesh3dError, Result};
use crate::mesh::Mesh3dData;
use crate::ops::{load_st_req, randn_seeded};
use crate::pbr::{synthesize_pbr_maps_gpu, MaterialProfile, PbrMapSet};
use image::{imageops::FilterType, ImageBuffer, Rgb, RgbImage, Rgba};
use safetensors::SafeTensors;
use std::path::Path;
use synaptix_bundle::Bundle;
use synaptix_core::device::Device;
use synaptix_core::dtype::DType;
use synaptix_core::tensor::Tensor;
use synaptix_nn::vae::autoencoder_kl::{
    AutoencoderKlConfig, AutoencoderKlDecoder, AutoencoderKlEncoder,
};

#[derive(Clone, Copy, Debug)]
pub struct HunyuanPaintParams {
    pub view_size: u32,
    pub texture_size: u32,
    pub num_views: usize,
    pub steps: usize,
    pub guidance_scale: f32,
    pub seed: u64,
    pub profile: MaterialProfile,
    pub y_up: bool,
}

impl Default for HunyuanPaintParams {
    fn default() -> Self {
        Self {
            view_size: 512,
            texture_size: 2048,
            num_views: 6,
            steps: 20,
            guidance_scale: 3.0,
            seed: 42,
            profile: MaterialProfile::Gunmetal,
            y_up: true,
        }
    }
}

pub type PbrTextureSet = PbrMapSet;

pub struct HunyuanPaintModel {
    bundle: Bundle,
    device: Device,
    dtype: DType,
}

fn sd21_vae_config() -> AutoencoderKlConfig {
    AutoencoderKlConfig {
        in_channels: 3,
        out_channels: 3,
        latent_channels: 4,
        block_out_channels: vec![128, 256, 512, 512],
        layers_per_block: 2,
        norm_num_groups: 32,
        norm_eps: 1e-6,
        scaling_factor: 0.18215,
        shift_factor: None,
        use_quant_conv: true,
    }
}

fn rgb_images_to_tensor(imgs: &[&RgbImage], dev: Device, dt: DType) -> Result<Tensor> {
    let n = imgs.len();
    let w = imgs[0].width() as usize;
    let h = imgs[0].height() as usize;
    let mut data = vec![0.0f32; n * 3 * h * w];
    for (bi, img) in imgs.iter().enumerate() {
        let base = bi * 3 * h * w;
        for y in 0..h {
            for x in 0..w {
                let p = img.get_pixel(x as u32, y as u32);
                for c in 0..3 {
                    data[base + c * h * w + y * w + x] = (p[c] as f32 / 255.0) * 2.0 - 1.0;
                }
            }
        }
    }
    Ok(Tensor::from_slice(&data, [n, 3, h, w], dev)?.to_dtype(dt)?)
}

fn tensor_to_rgb_images(t: &Tensor) -> Result<Vec<RgbImage>> {
    let d = t.dims();
    let (n, _c, h, w) = (d[0], d[1], d[2], d[3]);
    let raw = t
        .to_dtype(DType::F32)?
        .to_device(Device::Cpu)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let mut out = Vec::with_capacity(n);
    for bi in 0..n {
        let base = bi * 3 * h * w;
        let mut img: RgbImage = ImageBuffer::new(w as u32, h as u32);
        for y in 0..h {
            for x in 0..w {
                let r = ((raw[base + y * w + x] * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0) as u8;
                let g = ((raw[base + h * w + y * w + x] * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0) as u8;
                let b = ((raw[base + 2 * h * w + y * w + x] * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0)
                    as u8;
                img.put_pixel(x as u32, y as u32, Rgb([r, g, b]));
            }
        }
        out.push(img);
    }
    Ok(out)
}

fn zero_snr_alphas_cumprod() -> Vec<f64> {
    let n = 1000usize;
    let b0 = 0.00085f64.sqrt();
    let b1 = 0.012f64.sqrt();
    let mut alphas_bar = Vec::with_capacity(n);
    let mut prod = 1.0f64;
    for i in 0..n {
        let s = b0 + (b1 - b0) * (i as f64 / (n - 1) as f64);
        let beta = s * s;
        prod *= 1.0 - beta;
        alphas_bar.push(prod);
    }
    let s0 = alphas_bar[0].sqrt();
    let st = alphas_bar[n - 1].sqrt();
    for a in &mut alphas_bar {
        let sq = (a.sqrt() - st) * (s0 / (s0 - st));
        *a = (sq * sq).clamp(0.0, 1.0);
    }
    alphas_bar
}

fn trailing_timesteps(steps: usize) -> Vec<usize> {
    let s = steps.max(1);
    let ratio = 1000.0 / s as f64;
    (0..s)
        .map(|k| ((1000.0 - k as f64 * ratio).round() as isize - 1).clamp(0, 999) as usize)
        .collect()
}

fn ddim_step_v_pred(
    x_t: &Tensor,
    v_pred: &Tensor,
    alpha_t: f64,
    alpha_prev: f64,
) -> Result<Tensor> {
    let dt = x_t.dtype();
    let xf = x_t.to_dtype(DType::F32)?;
    let vf = v_pred.to_dtype(DType::F32)?;
    let sa = alpha_t.sqrt() as f32;
    let sb = (1.0 - alpha_t).max(0.0).sqrt() as f32;
    let sap = alpha_prev.sqrt() as f32;
    let sbp = (1.0 - alpha_prev).max(0.0).sqrt() as f32;

    let pred_x0 = xf.mul_scalar(sa)?.sub(&vf.mul_scalar(sb)?)?;
    let pred_eps = vf.mul_scalar(sa)?.add(&xf.mul_scalar(sb)?)?;
    let x_prev = pred_x0.mul_scalar(sap)?.add(&pred_eps.mul_scalar(sbp)?)?;
    Ok(x_prev.to_dtype(dt)?)
}

fn load_vae_tensor(st: &SafeTensors<'_>, name: &str, dev: Device) -> synaptix_core::error::Result<Tensor> {
    let resolved = if st.tensor(name).is_ok() {
        name.to_string()
    } else {
        name.replace(".to_q.", ".query.")
            .replace(".to_k.", ".key.")
            .replace(".to_v.", ".value.")
            .replace(".to_out.0.", ".proj_attn.")
    };
    load_st_req(st, &resolved, dev, DType::F32)
        .map_err(|e| synaptix_core::error::SynaptixError::Other(e.to_string()))
}

impl HunyuanPaintModel {
    pub fn open(bundle_path: &Path, device: Device, dtype: DType) -> Result<Self> {
        let bundle = Bundle::open(bundle_path)?;
        Ok(Self {
            bundle,
            device,
            dtype,
        })
    }

    pub fn bundle(&self) -> &Bundle {
        &self.bundle
    }

    fn vae_encode_mean(&self, imgs: &[&RgbImage], out_dt: DType) -> Result<Tensor> {
        let (slice, _) = self.bundle.tensors_slice_for("vae")?;
        let st = SafeTensors::deserialize(slice)
            .map_err(|e| Mesh3dError::Safetensors(e.to_string()))?;
        let dev = self.device;
        let cfg = sd21_vae_config();
        let enc = AutoencoderKlEncoder::load(&cfg, &|name| load_vae_tensor(&st, name, dev))?;
        let mut latents = Vec::with_capacity(imgs.len());
        for img in imgs {
            let x = rgb_images_to_tensor(&[*img], dev, DType::F32)?;
            let moments = enc.encode(&x)?;
            let (mean, _) = enc.split_moments(&moments)?;
            latents.push(mean.mul_scalar(cfg.scaling_factor)?.to_dtype(out_dt)?);
        }
        let refs: Vec<&Tensor> = latents.iter().collect();
        Ok(Tensor::cat(&refs, 0)?)
    }

    fn vae_decode(&self, latents: &Tensor) -> Result<Vec<RgbImage>> {
        let (slice, _) = self.bundle.tensors_slice_for("vae")?;
        let st = SafeTensors::deserialize(slice)
            .map_err(|e| Mesh3dError::Safetensors(e.to_string()))?;
        let dev = self.device;
        let cfg = sd21_vae_config();
        let dec = AutoencoderKlDecoder::load(&cfg, &|name| load_vae_tensor(&st, name, dev))?;
        let n = latents.dims()[0];
        let mut imgs = Vec::with_capacity(n);
        for i in 0..n {
            let z = latents
                .narrow(0, i, 1)?
                .contiguous()?
                .to_dtype(DType::F32)?
                .mul_scalar(1.0 / cfg.scaling_factor)?;
            let dec_img = dec.decode(&z)?;
            let mut one = tensor_to_rgb_images(&dec_img)?;
            imgs.push(one.remove(0));
        }
        Ok(imgs)
    }

    pub fn paint_mesh(
        &self,
        mesh: &mut Mesh3dData,
        reference: &RgbImage,
        params: &HunyuanPaintParams,
    ) -> Result<PbrTextureSet> {
        let _ng = synaptix_core::grad::NoGradGuard::new();
        if mesh.uvs.len() != mesh.positions.len() {
            mesh.unwrap_triplanar_atlas();
        }
        let vs = (params.view_size.clamp(256, 768) / 64) * 64;
        let lh = (vs / 8) as usize;
        let cameras = default_six_views();
        let n_views = params.num_views.clamp(1, cameras.len());
        let cameras = &cameras[..n_views];

        let nmesh = normalize_mesh_for_paint(mesh, params.y_up);
        let mut norm_views = Vec::with_capacity(n_views);
        let mut pos_views = Vec::with_capacity(n_views);
        let mut depth_views = Vec::with_capacity(n_views);
        let mut pos_cpu = Vec::with_capacity(n_views);

        for cam in cameras {
            let (nm, pm, zb) =
                render_view_normal_pos_depth(&nmesh, &mesh.indices, cam.elev, cam.azim, vs);
            let mut pf = Vec::with_capacity((vs * vs) as usize);
            for p in pm.pixels() {
                pf.push([p[0] as f32 / 255.0, p[1] as f32 / 255.0, p[2] as f32 / 255.0]);
            }
            pos_cpu.push(pf);
            norm_views.push(nm);
            pos_views.push(pm);
            depth_views.push(zb);
        }

        let ref_sq = image::imageops::resize(reference, vs, vs, FilterType::CatmullRom);
        let norm_refs: Vec<&RgbImage> = norm_views.iter().collect();
        let pos_refs: Vec<&RgbImage> = pos_views.iter().collect();

        let ref_latent = self.vae_encode_mean(&[&ref_sq], self.dtype)?;
        let embeds_normal = self.vae_encode_mean(&norm_refs, self.dtype)?;
        let embeds_position = self.vae_encode_mean(&pos_refs, self.dtype)?;

        let dino_feats = {
            let dino = DinoV2Giant::load_from_bundle(&self.bundle, self.device, self.dtype)?;
            dino.encode(&ref_sq)?
        };
        let dino_zeros = Tensor::zeros(dino_feats.dims(), self.dtype, self.device)?;

        let rope_table = build_voxel_rope_table(&pos_cpu, vs as usize, lh, self.device)?;
        let unet = UNet2p5D::load_from_bundle(&self.bundle, self.device, self.dtype)?;
        let cond_cache = unet.extract_ref_features(&ref_latent)?;
        let shading_embeds = unet.shading_embeds(n_views)?;
        let dino_proj_cond = unet.project_dino(&dino_feats)?;
        let dino_proj_uncond = unet.project_dino(&dino_zeros)?;

        let mut latents = randn_seeded(&[2 * n_views, 4, lh, lh], params.seed, self.device, self.dtype)?;
        let alphas_bar = zero_snr_alphas_cumprod();
        let timesteps = trailing_timesteps(params.steps.max(4));
        let gs = params.guidance_scale;

        for (step_i, &t) in timesteps.iter().enumerate() {
            let v_cond = unet.predict_velocity(
                &latents,
                &embeds_normal,
                &embeds_position,
                t as f32,
                &shading_embeds,
                n_views,
                1.0,
                &cond_cache,
                &dino_proj_cond,
                &rope_table,
            )?;
            let v_guided = if gs > 1.001 {
                let v_uncond = unet.predict_velocity(
                    &latents,
                    &embeds_normal,
                    &embeds_position,
                    t as f32,
                    &shading_embeds,
                    n_views,
                    0.0,
                    &cond_cache,
                    &dino_proj_uncond,
                    &rope_table,
                )?;
                let diff = v_cond.sub(&v_uncond)?;
                v_uncond.add(&diff.mul_scalar(gs)?)?
            } else {
                v_cond
            };

            let alpha_t = alphas_bar[t];
            let alpha_prev = if step_i + 1 < timesteps.len() {
                alphas_bar[timesteps[step_i + 1]]
            } else {
                1.0
            };
            latents = ddim_step_v_pred(&latents, &v_guided, alpha_t, alpha_prev)?;
        }

        drop((unet, cond_cache, rope_table, dino_proj_cond, dino_proj_uncond));

        let decoded = self.vae_decode(&latents)?;
        let albedo_views = &decoded[0..n_views];
        let mr_views = &decoded[n_views..2 * n_views];

        let (baked_albedo, baked_mr) = bake_multiview_albedo_mr(
            mesh,
            &nmesh,
            cameras,
            albedo_views,
            mr_views,
            &depth_views,
            params.texture_size,
        );

        let mut pbr = synthesize_pbr_maps_gpu(&baked_albedo, params.profile, self.device)?;
        let (tw, th) = baked_mr.dimensions();
        for y in 0..th {
            for x in 0..tw {
                let mrp = baked_mr.get_pixel(x, y);
                let met = mrp[0];
                let rgh = mrp[1].clamp(18, 245);
                let ao = pbr.ao.get_pixel(x, y)[0];
                pbr.metallic.put_pixel(x, y, Rgb([met, met, met]));
                pbr.roughness.put_pixel(x, y, Rgb([rgh, rgh, rgh]));
                pbr.orm_packed.put_pixel(x, y, Rgba([ao, rgh, met, 255]));
            }
        }
        Ok(pbr)
    }
}
