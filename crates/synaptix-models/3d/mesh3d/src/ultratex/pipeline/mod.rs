use crate::error::{Mesh3dError, Result};
use crate::mesh::Mesh3dData;
use crate::ops::randn_seeded;
use crate::pbr::{synthesize_pbr_maps_gpu, MaterialProfile, PbrMapSet};
use crate::ultratex::render::{
    bake_ultratex_views, canonical_six_cameras, downsample_and_dilate_mask,
    normalize_mesh_ultratex, prepare_reference_square, render_six_canonical_views,
    stitch_atlas_mask, RenderedUltraView, ATLAS_ORDER,
};
use image::{imageops::FilterType, ImageBuffer, Rgb, RgbImage, Rgba};
use std::path::{Path, PathBuf};
use std::time::Instant;
use synaptix_core::device::Device;
use synaptix_core::dtype::DType;
use synaptix_core::precision::{AttentionFp8Guard, AttentionSparseConfig, AttentionSparseGuard};
use synaptix_core::tensor::Tensor;
use synaptix_image_flux2::model::{release_pools, Flux2Model};
use synaptix_image_flux2::text_encoder::MAX_SEQ;
use synaptix_image_flux2::transformer::build_rope;

#[derive(Clone, Debug)]
pub struct UltraTexParams {
    pub view_size: u32,
    pub mr_view_size: u32,
    pub texture_size: u32,
    pub steps: usize,
    pub mr_steps: usize,
    pub max_tokens: usize,
    pub seed: u64,
    pub sparse_keep: f32,
    pub profile: MaterialProfile,
    pub y_up: bool,
    pub save_views_dir: Option<PathBuf>,
}

impl Default for UltraTexParams {
    fn default() -> Self {
        Self {
            view_size: 2048,
            mr_view_size: 1024,
            texture_size: 4096,
            steps: 20,
            mr_steps: 14,
            max_tokens: 48_000,
            seed: 42,
            sparse_keep: 0.15,
            profile: MaterialProfile::Gunmetal,
            y_up: true,
            save_views_dir: None,
        }
    }
}

struct PassInputs {
    ref_cat: Tensor,
    cos: Tensor,
    sin: Tensor,
    fg_idx: Vec<usize>,
    bg_grid_lat: Vec<f32>,
    view_masks: Vec<Vec<u8>>,
    n_ref1: usize,
    n_fg: usize,
    total_tokens: usize,
    lt: usize,
}

pub struct UltraTexModel {
    flux2: Flux2Model,
    device: Device,
}

fn flux_err(e: synaptix_image_flux2::Flux2Error) -> Mesh3dError {
    Mesh3dError::Config(format!("ultratex flux2: {e}"))
}

fn rgb_image_to_chw(img: &RgbImage) -> Result<Tensor> {
    let (w, h) = img.dimensions();
    let (wu, hu) = (w as usize, h as usize);
    let mut data = vec![0.0f32; 3 * hu * wu];
    for y in 0..hu {
        for x in 0..wu {
            let p = img.get_pixel(x as u32, y as u32);
            data[y * wu + x] = p[0] as f32 / 255.0;
            data[hu * wu + y * wu + x] = p[1] as f32 / 255.0;
            data[2 * hu * wu + y * wu + x] = p[2] as f32 / 255.0;
        }
    }
    Ok(Tensor::from_vec(data, (3, hu, wu), Device::Cpu)?)
}

fn chw_01_to_rgb(t: &Tensor) -> Result<RgbImage> {
    let d = t.dims();
    let (h, w) = (d[1], d[2]);
    let raw = t
        .to_dtype(DType::F32)?
        .to_device(Device::Cpu)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let mut img: RgbImage = ImageBuffer::new(w as u32, h as u32);
    for y in 0..h {
        for x in 0..w {
            let r = (raw[y * w + x].clamp(0.0, 1.0) * 255.0) as u8;
            let g = (raw[h * w + y * w + x].clamp(0.0, 1.0) * 255.0) as u8;
            let b = (raw[2 * h * w + y * w + x].clamp(0.0, 1.0) * 255.0) as u8;
            img.put_pixel(x as u32, y as u32, Rgb([r, g, b]));
        }
    }
    Ok(img)
}

fn uno_schedule(num_steps: usize, resolution: usize) -> Vec<f32> {
    let height = resolution * 2;
    let width = resolution * 3;
    let seq_len = (width / 8) * (height / 8) / 256;
    let slope = (1.15f64 - 0.5f64) / (4096.0 - 256.0);
    let intercept = 0.5f64 - slope * 256.0;
    let mu = slope * seq_len as f64 + intercept;
    let emu = mu.exp();
    let n = num_steps.max(1);
    (0..=n)
        .map(|i| {
            let t = 1.0 - (i as f64 / n as f64);
            if t <= 0.0 {
                0.0
            } else if t >= 1.0 {
                1.0
            } else {
                (emu / (emu + (1.0 / t - 1.0))) as f32
            }
        })
        .collect()
}

fn extract_fg_tokens(
    grid: &[f32],
    c: usize,
    gh: usize,
    gw: usize,
    mask: &[bool],
    t_coord: f64,
) -> (Vec<f32>, Vec<[f64; 4]>, Vec<usize>) {
    let mut kept_idx = Vec::new();
    let mut ids = Vec::new();
    for y in 0..gh {
        for x in 0..gw {
            let idx = y * gw + x;
            if mask[idx] {
                kept_idx.push(idx);
                ids.push([t_coord, y as f64, x as f64, 0.0]);
            }
        }
    }
    if kept_idx.is_empty() {
        for y in 0..gh {
            for x in 0..gw {
                kept_idx.push(y * gw + x);
                ids.push([t_coord, y as f64, x as f64, 0.0]);
            }
        }
    }
    let hw = gh * gw;
    let mut out = vec![0.0f32; kept_idx.len() * c];
    for (ti, &pix) in kept_idx.iter().enumerate() {
        let base = ti * c;
        for ch in 0..c {
            out[base + ch] = grid[ch * hw + pix];
        }
    }
    (out, ids, kept_idx)
}

fn stitch_tile_latents(tiles: &[Vec<f32>], c: usize, lt: usize) -> Vec<f32> {
    let gh = lt * 2;
    let gw = lt * 3;
    let mut grid = vec![0.0f32; c * gh * gw];
    for (slot, tile) in tiles.iter().enumerate() {
        let r = slot / 3;
        let col = slot % 3;
        for ch in 0..c {
            let src_c = ch * lt * lt;
            let dst_c = ch * gh * gw;
            for y in 0..lt {
                let src_row = src_c + y * lt;
                let dst_row = dst_c + (r * lt + y) * gw + col * lt;
                grid[dst_row..dst_row + lt].copy_from_slice(&tile[src_row..src_row + lt]);
            }
        }
    }
    grid
}

fn tile_single_latent_2x3(tile: &[f32], c: usize, lt: usize) -> Vec<f32> {
    let gh = lt * 2;
    let gw = lt * 3;
    let mut grid = vec![0.0f32; c * gh * gw];
    for slot in 0..6 {
        let r = slot / 3;
        let col = slot % 3;
        for ch in 0..c {
            let src_c = ch * lt * lt;
            let dst_c = ch * gh * gw;
            for y in 0..lt {
                let src_row = src_c + y * lt;
                let dst_row = dst_c + (r * lt + y) * gw + col * lt;
                grid[dst_row..dst_row + lt].copy_from_slice(&tile[src_row..src_row + lt]);
            }
        }
    }
    grid
}

impl UltraTexModel {
    pub fn open(bundle_path: &Path, device: Device) -> Result<Self> {
        let quant = if device.is_cuda() {
            DType::MXFP8
        } else {
            DType::F32
        };
        let flux2 = Flux2Model::open(bundle_path, device, DType::BF16, quant).map_err(flux_err)?;
        Ok(Self { flux2, device })
    }

    fn prepare_pass_inputs(
        &self,
        rendered: &[RenderedUltraView],
        ref_sq: &RgbImage,
        ref_mask_full: &[u8],
        view_size: u32,
        ch: usize,
    ) -> Result<PassInputs> {
        let vs = view_size as usize;
        let lt = vs / 16;
        let gh = lt * 2;
        let gw = lt * 3;
        let view_masks: Vec<Vec<u8>> = rendered.iter().map(|v| v.mask.clone()).collect();
        let atlas_mask = stitch_atlas_mask(&view_masks, vs, 16);
        let ref_mask = downsample_and_dilate_mask(ref_mask_full, vs, vs, 16);

        let t_enc = Instant::now();
        let (normal_grid_lat, ref_rgb_lat, bg_grid_lat) = {
            let vae_enc = self.flux2.open_vae_encoder().map_err(flux_err)?;
            let mut normal_tiles = Vec::with_capacity(6);
            for &vi in &ATLAS_ORDER {
                let t_img = rgb_image_to_chw(&rendered[vi].normal_world)?;
                let lat = vae_enc
                    .encode(&t_img)?
                    .to_device(Device::Cpu)?
                    .to_dtype(DType::F32)?
                    .flatten_all()?
                    .to_vec1::<f32>()?;
                normal_tiles.push(lat);
            }
            let ref_t = rgb_image_to_chw(ref_sq)?;
            let ref_lat = vae_enc
                .encode(&ref_t)?
                .to_device(Device::Cpu)?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let black: RgbImage = ImageBuffer::from_pixel(view_size, view_size, Rgb([0, 0, 0]));
            let blk_t = rgb_image_to_chw(&black)?;
            let blk_lat = vae_enc
                .encode(&blk_t)?
                .to_device(Device::Cpu)?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            drop(vae_enc);
            release_pools(self.device);
            (
                stitch_tile_latents(&normal_tiles, ch, lt),
                ref_lat,
                tile_single_latent_2x3(&blk_lat, ch, lt),
            )
        };
        eprintln!(
            "[ultratex] VAE encoded 6x {view_size}x{view_size} normals + ref + bg in {:.2} s",
            t_enc.elapsed().as_secs_f64()
        );

        let (ref0_fg_vec, ref0_ids, fg_idx) =
            extract_fg_tokens(&normal_grid_lat, ch, gh, gw, &atlas_mask, 10.0);
        let (ref1_fg_vec, ref1_ids, _) =
            extract_fg_tokens(&ref_rgb_lat, ch, lt, lt, &ref_mask, 20.0);

        let n_fg = fg_idx.len();
        let n_ref1 = ref1_ids.len();
        let total_tokens = MAX_SEQ + n_ref1 + n_fg + n_fg;
        eprintln!(
            "[ultratex] BTD tokens ({view_size}px): target_fg={n_fg}/{}, ref_rgb_fg={n_ref1}/{}, total={total_tokens}",
            gh * gw,
            lt * lt
        );

        let mut all_ids: Vec<[f64; 4]> = Vec::with_capacity(total_tokens);
        for l in 0..MAX_SEQ {
            all_ids.push([0.0, 0.0, 0.0, l as f64]);
        }
        all_ids.extend_from_slice(&ref1_ids);
        all_ids.extend_from_slice(&ref0_ids);
        for &pix in &fg_idx {
            let y = pix / gw;
            let x = pix % gw;
            all_ids.push([0.0, y as f64, x as f64, 0.0]);
        }

        let (cos, sin) = build_rope(
            &all_ids,
            &self.flux2.config().axes_dims,
            self.flux2.config().rope_theta,
            self.device,
        )?;

        let ref1_t = Tensor::from_vec(ref1_fg_vec, (1, n_ref1, ch), self.device)?
            .to_dtype(DType::BF16)?;
        let ref0_t = Tensor::from_vec(ref0_fg_vec, (1, n_fg, ch), self.device)?
            .to_dtype(DType::BF16)?;
        let ref_cat = Tensor::cat(&[&ref1_t, &ref0_t], 1)?;

        Ok(PassInputs {
            ref_cat,
            cos,
            sin,
            fg_idx,
            bg_grid_lat,
            view_masks,
            n_ref1,
            n_fg,
            total_tokens,
            lt,
        })
    }

    pub fn paint_mesh(
        &self,
        mesh: &mut Mesh3dData,
        reference: &RgbImage,
        params: &UltraTexParams,
    ) -> Result<PbrMapSet> {
        let _ng = synaptix_core::grad::NoGradGuard::new();
        let t_total = Instant::now();
        mesh.unwrap_triplanar_atlas();

        let mut view_size = ((params.view_size.clamp(512, 2048)) / 64) * 64;
        let ch = self.flux2.config().in_channels;

        let cameras = canonical_six_cameras();
        let nmesh = normalize_mesh_ultratex(mesh, params.y_up);
        let t_ren = Instant::now();
        let mut rendered = render_six_canonical_views(&nmesh, &mesh.indices, &cameras, view_size);
        let (mut ref_sq, mut ref_mask_full) = prepare_reference_square(reference, view_size);

        if params.max_tokens > MAX_SEQ && view_size > 1024 {
            let vs = view_size as usize;
            let vmasks: Vec<Vec<u8>> = rendered.iter().map(|v| v.mask.clone()).collect();
            let n_fg_est = stitch_atlas_mask(&vmasks, vs, 16)
                .into_iter()
                .filter(|&m| m)
                .count()
                .max(1);
            let n_ref_est = downsample_and_dilate_mask(&ref_mask_full, vs, vs, 16)
                .into_iter()
                .filter(|&m| m)
                .count()
                .max(1);
            let est_total = MAX_SEQ + n_ref_est + 2 * n_fg_est;
            if est_total > params.max_tokens {
                let budget = (params.max_tokens - MAX_SEQ) as f64;
                let cur = (est_total - MAX_SEQ) as f64;
                let ratio = (budget / cur).sqrt();
                let scaled = (((view_size as f64 * ratio) as u32) / 64 * 64)
                    .clamp(1024, view_size);
                if scaled < view_size {
                    eprintln!(
                        "[ultratex] auto-scaling view_size {view_size} -> {scaled} (est tokens {est_total} > {})",
                        params.max_tokens
                    );
                    view_size = scaled;
                    rendered =
                        render_six_canonical_views(&nmesh, &mesh.indices, &cameras, view_size);
                    let (rs, rm) = prepare_reference_square(reference, view_size);
                    ref_sq = rs;
                    ref_mask_full = rm;
                }
            }
        }
        eprintln!(
            "[ultratex] rendered 6x {}x{} canonical normal views in {:.2} s",
            view_size,
            view_size,
            t_ren.elapsed().as_secs_f64()
        );

        let depth_views: Vec<Vec<f32>> = rendered.iter().map(|v| v.depth.clone()).collect();

        let cond = self.flux2.encode_prompt("", false).map_err(flux_err)?;
        let txt = cond
            .embeds
            .to_device(self.device)?
            .to_dtype(DType::BF16)?;

        let albedo_in =
            self.prepare_pass_inputs(&rendered, &ref_sq, &ref_mask_full, view_size, ch)?;
        let timesteps = uno_schedule(params.steps, view_size as usize);

        let albedo_views = self.run_lora_pass(
            "lora_albedo",
            &txt,
            &albedo_in.ref_cat,
            &albedo_in.cos,
            &albedo_in.sin,
            &timesteps,
            &albedo_in.fg_idx,
            &albedo_in.bg_grid_lat,
            &albedo_in.view_masks,
            albedo_in.n_ref1,
            albedo_in.n_fg,
            albedo_in.total_tokens,
            albedo_in.lt,
            ch,
            params.seed,
            params.sparse_keep,
        )?;

        let mr_req = ((params.mr_view_size.clamp(512, 2048)) / 64) * 64;
        let mr_view_size = view_size.min(mr_req);
        let mr_steps = params.mr_steps.max(1).min(params.steps);
        let mr_views = if mr_view_size < view_size {
            drop(albedo_in);
            release_pools(self.device);
            let mr_rendered =
                render_six_canonical_views(&nmesh, &mesh.indices, &cameras, mr_view_size);
            let (mr_ref_sq, mr_ref_mask) = prepare_reference_square(reference, mr_view_size);
            let mr_in = self.prepare_pass_inputs(
                &mr_rendered,
                &mr_ref_sq,
                &mr_ref_mask,
                mr_view_size,
                ch,
            )?;
            let mr_timesteps = uno_schedule(mr_steps, mr_view_size as usize);
            let small_mr = self.run_lora_pass(
                "lora_mr",
                &txt,
                &mr_in.ref_cat,
                &mr_in.cos,
                &mr_in.sin,
                &mr_timesteps,
                &mr_in.fg_idx,
                &mr_in.bg_grid_lat,
                &mr_in.view_masks,
                mr_in.n_ref1,
                mr_in.n_fg,
                mr_in.total_tokens,
                mr_in.lt,
                ch,
                params.seed.wrapping_add(1),
                params.sparse_keep,
            )?;
            small_mr
                .into_iter()
                .map(|img| image::imageops::resize(&img, view_size, view_size, FilterType::Triangle))
                .collect()
        } else {
            let mr_timesteps = uno_schedule(mr_steps, view_size as usize);
            self.run_lora_pass(
                "lora_mr",
                &txt,
                &albedo_in.ref_cat,
                &albedo_in.cos,
                &albedo_in.sin,
                &mr_timesteps,
                &albedo_in.fg_idx,
                &albedo_in.bg_grid_lat,
                &albedo_in.view_masks,
                albedo_in.n_ref1,
                albedo_in.n_fg,
                albedo_in.total_tokens,
                albedo_in.lt,
                ch,
                params.seed.wrapping_add(1),
                params.sparse_keep,
            )?
        };

        if let Some(dir) = &params.save_views_dir {
            let _ = std::fs::create_dir_all(dir);
            let _ = ref_sq.save(dir.join("ref_input.png"));
            for vi in 0..6 {
                let _ = rendered[vi]
                    .normal_world
                    .save(dir.join(format!("normal_{vi}.png")));
                let _ = albedo_views[vi].save(dir.join(format!("albedo_{vi}.png")));
                let _ = mr_views[vi].save(dir.join(format!("mr_{vi}.png")));
            }
        }

        let t_bake = Instant::now();
        let (baked_albedo, baked_mr) = bake_ultratex_views(
            mesh,
            &nmesh,
            &cameras,
            &albedo_views,
            &mr_views,
            &depth_views,
            params.texture_size,
        );
        eprintln!(
            "[ultratex] baked {}x{} UV atlas in {:.2} s",
            params.texture_size,
            params.texture_size,
            t_bake.elapsed().as_secs_f64()
        );

        let pbr = assemble_ultratex_pbr(&baked_albedo, &baked_mr, params.profile, self.device)?;
        eprintln!(
            "[ultratex] total 2K PBR paint finished in {:.1} s",
            t_total.elapsed().as_secs_f64()
        );
        Ok(pbr)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_lora_pass(
        &self,
        lora_name: &str,
        txt: &Tensor,
        ref_cat: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        timesteps: &[f32],
        fg_idx: &[usize],
        bg_grid_lat: &[f32],
        view_masks: &[Vec<u8>],
        n_ref1: usize,
        n_fg: usize,
        total_tokens: usize,
        lt: usize,
        ch: usize,
        seed: u64,
        sparse_keep: f32,
    ) -> Result<Vec<RgbImage>> {
        let t0 = Instant::now();
        let dit = self
            .flux2
            .load_transformer_with_lora(lora_name, 1.0, total_tokens)
            .map_err(flux_err)?;

        let mut x_fg = randn_seeded(&[1, n_fg, ch], seed, self.device, DType::F32)?;
        let ref_off = n_ref1 + n_fg;
        let _fp8 = AttentionFp8Guard::new(self.device.is_cuda());
        let sparse_cfg = if self.device.is_cuda() && sparse_keep < 0.999 {
            Some(AttentionSparseConfig {
                protected_prefix: MAX_SEQ + n_ref1,
                q_offset: 0,
                keep_ratio: sparse_keep.clamp(0.10, 1.0),
                frame_tokens: 0,
                veda_pq: 0,
                veda_pqs: 0,
                veda_pk: 0,
                veda_pks: 0,
            })
        } else {
            None
        };
        let _sp = AttentionSparseGuard::new(sparse_cfg);

        let steps = timesteps.len() - 1;
        for step in 0..steps {
            let t_curr = timesteps[step];
            let t_prev = timesteps[step + 1];
            let x_in = Tensor::cat(&[ref_cat, &x_fg.to_dtype(DType::BF16)?], 1)?;
            let out = dit.forward(&x_in, txt, t_curr, None, cos, sin)?;
            drop(x_in);
            let pred = out
                .narrow(1, ref_off, n_fg)?
                .contiguous()?
                .to_dtype(DType::F32)?;
            drop(out);
            let dt = t_prev - t_curr;
            x_fg = x_fg.add(&pred.mul_scalar(dt)?)?;
            if (step + 1) % 5 == 0 || step + 1 == steps {
                eprintln!(
                    "[ultratex:{lora_name}] step {}/{steps} ({:.1} s)",
                    step + 1,
                    t0.elapsed().as_secs_f64()
                );
            }
        }
        drop(_sp);
        drop(_fp8);
        drop(dit);
        release_pools(self.device);

        let fg_cpu = x_fg
            .to_device(Device::Cpu)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        drop(x_fg);

        let gh = lt * 2;
        let gw = lt * 3;
        let hw = gh * gw;
        let mut full_grid = bg_grid_lat.to_vec();
        for (ti, &pix) in fg_idx.iter().enumerate() {
            let base = ti * ch;
            for c in 0..ch {
                full_grid[c * hw + pix] = fg_cpu[base + c];
            }
        }

        let t_dec = Instant::now();
        let vae_dec = self.flux2.open_vae_decoder().map_err(flux_err)?;
        let mut views_ordered: Vec<Option<RgbImage>> = (0..6).map(|_| None).collect();
        for (slot, &vi) in ATLAS_ORDER.iter().enumerate() {
            let r = slot / 3;
            let col = slot % 3;
            let mut tile = vec![0.0f32; ch * lt * lt];
            for c in 0..ch {
                let dst_c = c * lt * lt;
                let src_c = c * hw;
                for y in 0..lt {
                    let dst_row = dst_c + y * lt;
                    let src_row = src_c + (r * lt + y) * gw + col * lt;
                    tile[dst_row..dst_row + lt].copy_from_slice(&full_grid[src_row..src_row + lt]);
                }
            }
            let tile_t = Tensor::from_vec(tile, (1, ch, lt, lt), Device::Cpu)?;
            let dec_t = vae_dec.decode(&tile_t)?;
            let mut img = chw_01_to_rgb(&dec_t)?;
            let (iw, ih) = img.dimensions();
            let mask = &view_masks[vi];
            for y in 0..ih {
                for x in 0..iw {
                    if mask[(y * iw + x) as usize] == 0 {
                        img.put_pixel(x, y, Rgb([255, 255, 255]));
                    }
                }
            }
            views_ordered[vi] = Some(img);
        }
        drop(vae_dec);
        release_pools(self.device);
        eprintln!(
            "[ultratex:{lora_name}] decoded 6x {}x{} tiles in {:.2} s",
            lt * 16,
            lt * 16,
            t_dec.elapsed().as_secs_f64()
        );
        Ok(views_ordered.into_iter().map(|v| v.unwrap()).collect())
    }
}

fn assemble_ultratex_pbr(
    baked_albedo: &RgbImage,
    baked_mr: &RgbImage,
    profile: MaterialProfile,
    device: Device,
) -> Result<PbrMapSet> {
    let mut pbr = synthesize_pbr_maps_gpu(baked_albedo, profile, device)?;
    let (tw, th) = baked_mr.dimensions();
    for y in 0..th {
        for x in 0..tw {
            let mrp = baked_mr.get_pixel(x, y);
            let rgh = mrp[1].clamp(18, 245);
            let met = mrp[2];
            let ao = pbr.ao.get_pixel(x, y)[0];
            pbr.roughness.put_pixel(x, y, Rgb([rgh, rgh, rgh]));
            pbr.metallic.put_pixel(x, y, Rgb([met, met, met]));
            pbr.orm_packed.put_pixel(x, y, Rgba([ao, rgh, met, 255]));
        }
    }
    Ok(pbr)
}

pub fn rebake_ultratex_views_dir(
    mesh: &mut Mesh3dData,
    views_dir: &Path,
    tex_size: u32,
    profile: MaterialProfile,
    y_up: bool,
    device: Device,
) -> Result<PbrMapSet> {
    mesh.unwrap_triplanar_atlas();
    let mut albedo_views = Vec::with_capacity(6);
    let mut mr_views = Vec::with_capacity(6);
    for vi in 0..6 {
        let a = crate::pbr::load_rgb_file(&views_dir.join(format!("albedo_{vi}.png")))?;
        let m = crate::pbr::load_rgb_file(&views_dir.join(format!("mr_{vi}.png")))?;
        albedo_views.push(a);
        mr_views.push(m);
    }
    let view_size = albedo_views[0].width();
    let cameras = canonical_six_cameras();
    let nmesh = normalize_mesh_ultratex(mesh, y_up);
    let rendered = render_six_canonical_views(&nmesh, &mesh.indices, &cameras, view_size);
    let depth_views: Vec<Vec<f32>> = rendered.into_iter().map(|v| v.depth).collect();
    let (baked_albedo, baked_mr) = bake_ultratex_views(
        mesh,
        &nmesh,
        &cameras,
        &albedo_views,
        &mr_views,
        &depth_views,
        tex_size,
    );
    assemble_ultratex_pbr(&baked_albedo, &baked_mr, profile, device)
}
