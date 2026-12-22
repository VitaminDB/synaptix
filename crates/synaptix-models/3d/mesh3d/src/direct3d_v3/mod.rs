use crate::dinov3::DinoV3Encoder;
use crate::error::{Mesh3dError, Result};
use crate::mesh::{extract_isosurface_surface_nets, Mesh3dData};
use image::RgbImage;
use safetensors::SafeTensors;
use serde::Deserialize;
use std::path::Path;
use synaptix_bundle::Bundle;
use synaptix_core::device::Device;
use synaptix_core::dtype::DType;
use synaptix_core::tensor::Tensor;
use synaptix_ops::{
    activation::{gelu_exact, silu},
    attention::softmax_dim,
    norm::{layer_norm, rms_norm},
};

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
            resolution: 512,
            steps: 15,
            guidance_scale: 4.0,
            cfg_interval: (0.1, 0.9),
            seed: 42,
            mc_threshold: 0.1,
        }
    }
}

struct VoxelDitBlock {
    norm1_w: Tensor,
    norm1_b: Tensor,
    a1_q: Tensor,
    a1_k: Tensor,
    a1_v: Tensor,
    a1_q_norm: Tensor,
    a1_k_norm: Tensor,
    a1_out_w: Tensor,
    a1_out_b: Tensor,
    norm2_w: Tensor,
    norm2_b: Tensor,
    a2_q: Tensor,
    a2_k: Tensor,
    a2_v: Tensor,
    a2_q_norm: Tensor,
    a2_k_norm: Tensor,
    a2_out_w: Tensor,
    a2_out_b: Tensor,
    norm3_w: Tensor,
    norm3_b: Tensor,
    mlp_fc1_w: Tensor,
    mlp_fc1_b: Tensor,
    mlp_fc2_w: Tensor,
    mlp_fc2_b: Tensor,
    mod_w: Tensor,
    mod_b: Tensor,
}

struct VoxelDecoderBlock {
    compact_proj_w: Tensor,
    compact_proj_b: Tensor,
    compact_unproj_w: Tensor,
    compact_unproj_b: Tensor,
    norm1_w: Tensor,
    norm1_b: Tensor,
    a1_q: Tensor,
    a1_k: Tensor,
    a1_v: Tensor,
    a1_q_norm: Tensor,
    a1_k_norm: Tensor,
    a1_out_w: Tensor,
    a1_out_b: Tensor,
    norm2_w: Tensor,
    norm2_b: Tensor,
    mlp_fc1_w: Tensor,
    mlp_fc1_b: Tensor,
    mlp_fc2_w: Tensor,
    mlp_fc2_b: Tensor,
}

struct StageTransformer {
    cfg: Direct3dV3Config,
    x_emb_w: Tensor,
    x_emb_b: Tensor,
    t_fc1_w: Tensor,
    t_fc1_b: Tensor,
    t_fc2_w: Tensor,
    t_fc2_b: Tensor,
    blocks: Vec<VoxelDitBlock>,
    dec_in_w: Tensor,
    dec_in_b: Tensor,
    dec_blocks: Vec<VoxelDecoderBlock>,
    dec_out_w: Tensor,
    dec_out_b: Tensor,
}

pub struct Direct3dV3Model {
    bundle: Bundle,
    device: Device,
    dtype: DType,
}

fn load_req(st: &SafeTensors<'_>, name: &str, dev: Device, dt: DType) -> Result<Tensor> {
    let v = st
        .tensor(name)
        .map_err(|_| Mesh3dError::Safetensors(format!("missing direct3d tensor {name}")))?;
    let src = match v.dtype() {
        safetensors::Dtype::F32 => DType::F32,
        safetensors::Dtype::F16 => DType::F16,
        safetensors::Dtype::BF16 => DType::BF16,
        other => return Err(Mesh3dError::Safetensors(format!("unsupported dtype {other:?}"))),
    };
    Ok(Tensor::from_raw_bytes(v.data().to_vec(), v.shape(), src, Device::Cpu)?
        .to_device(dev)?
        .to_dtype(dt)?)
}

use crate::ops::{linear_proj as linear, randn_seeded};

fn timestep_embed(t: f32, dim: usize, dev: Device, dt: DType) -> Result<Tensor> {
    let half = dim / 2;
    let mut v = Vec::with_capacity(dim);
    for i in 0..half {
        let freq = (-((10000.0f32).ln()) * (i as f32) / (half.max(1) as f32)).exp();
        v.push((t * freq).cos());
    }
    for i in 0..half {
        let freq = (-((10000.0f32).ln()) * (i as f32) / (half.max(1) as f32)).exp();
        v.push((t * freq).sin());
    }
    Ok(Tensor::from_vec(v, (1, dim), dev)?.to_dtype(dt)?)
}

impl StageTransformer {
    fn load(bundle: &Bundle, stage_name: &str, dev: Device, dt: DType) -> Result<Self> {
        let cfg: Direct3dV3Config = match bundle.read_file(&format!("{stage_name}/config.json")) {
            Ok(b) => serde_json::from_slice(b.as_ref())?,
            Err(_) => Direct3dV3Config::default(),
        };
        let (slice, _) = bundle.tensors_slice_for(stage_name)?;
        let st = SafeTensors::deserialize(slice)
            .map_err(|e| Mesh3dError::Safetensors(e.to_string()))?;

        let x_emb_w = load_req(&st, "x_embedder.weight", dev, dt)?;
        let x_emb_b = load_req(&st, "x_embedder.bias", dev, dt)?;
        let t_fc1_w = load_req(&st, "t_embedder.mlp.0.weight", dev, dt)?;
        let t_fc1_b = load_req(&st, "t_embedder.mlp.0.bias", dev, dt)?;
        let t_fc2_w = load_req(&st, "t_embedder.mlp.2.weight", dev, dt)?;
        let t_fc2_b = load_req(&st, "t_embedder.mlp.2.bias", dev, dt)?;

        let mut blocks = Vec::with_capacity(cfg.denoiser.depth);
        for i in 0..cfg.denoiser.depth {
            let p = format!("blocks.{i}");
            blocks.push(VoxelDitBlock {
                norm1_w: load_req(&st, &format!("{p}.norm1.weight"), dev, dt)?,
                norm1_b: load_req(&st, &format!("{p}.norm1.bias"), dev, dt)?,
                a1_q: load_req(&st, &format!("{p}.attn1.to_q.weight"), dev, dt)?,
                a1_k: load_req(&st, &format!("{p}.attn1.to_k.weight"), dev, dt)?,
                a1_v: load_req(&st, &format!("{p}.attn1.to_v.weight"), dev, dt)?,
                a1_q_norm: load_req(&st, &format!("{p}.attn1.q_norm.weight"), dev, dt)?,
                a1_k_norm: load_req(&st, &format!("{p}.attn1.k_norm.weight"), dev, dt)?,
                a1_out_w: load_req(&st, &format!("{p}.attn1.out_proj.weight"), dev, dt)?,
                a1_out_b: load_req(&st, &format!("{p}.attn1.out_proj.bias"), dev, dt)?,
                norm2_w: load_req(&st, &format!("{p}.norm2.weight"), dev, dt)?,
                norm2_b: load_req(&st, &format!("{p}.norm2.bias"), dev, dt)?,
                a2_q: load_req(&st, &format!("{p}.attn2.to_q.weight"), dev, dt)?,
                a2_k: load_req(&st, &format!("{p}.attn2.to_k.weight"), dev, dt)?,
                a2_v: load_req(&st, &format!("{p}.attn2.to_v.weight"), dev, dt)?,
                a2_q_norm: load_req(&st, &format!("{p}.attn2.q_norm.weight"), dev, dt)?,
                a2_k_norm: load_req(&st, &format!("{p}.attn2.k_norm.weight"), dev, dt)?,
                a2_out_w: load_req(&st, &format!("{p}.attn2.out_proj.weight"), dev, dt)?,
                a2_out_b: load_req(&st, &format!("{p}.attn2.out_proj.bias"), dev, dt)?,
                norm3_w: load_req(&st, &format!("{p}.norm3.weight"), dev, dt)?,
                norm3_b: load_req(&st, &format!("{p}.norm3.bias"), dev, dt)?,
                mlp_fc1_w: load_req(&st, &format!("{p}.mlp.fc1.weight"), dev, dt)?,
                mlp_fc1_b: load_req(&st, &format!("{p}.mlp.fc1.bias"), dev, dt)?,
                mlp_fc2_w: load_req(&st, &format!("{p}.mlp.fc2.weight"), dev, dt)?,
                mlp_fc2_b: load_req(&st, &format!("{p}.mlp.fc2.bias"), dev, dt)?,
                mod_w: load_req(&st, &format!("{p}.adaLN_modulation.1.weight"), dev, dt)?,
                mod_b: load_req(&st, &format!("{p}.adaLN_modulation.1.bias"), dev, dt)?,
            });
        }

        let dec_in_w = load_req(&st, "decoder.input_proj.weight", dev, dt)?;
        let dec_in_b = load_req(&st, "decoder.input_proj.bias", dev, dt)?;
        let dec_out_w = load_req(&st, "decoder.final_layer.linear.weight", dev, dt)?;
        let dec_out_b = load_req(&st, "decoder.final_layer.linear.bias", dev, dt)?;

        let mut dec_blocks = Vec::with_capacity(cfg.denoiser.num_decoder_blocks);
        for i in 0..cfg.denoiser.num_decoder_blocks {
            let p = format!("decoder.res_blocks.{i}");
            dec_blocks.push(VoxelDecoderBlock {
                compact_proj_w: load_req(&st, &format!("{p}.compact_proj.weight"), dev, dt)?,
                compact_proj_b: load_req(&st, &format!("{p}.compact_proj.bias"), dev, dt)?,
                compact_unproj_w: load_req(&st, &format!("{p}.compact_unproj.weight"), dev, dt)?,
                compact_unproj_b: load_req(&st, &format!("{p}.compact_unproj.bias"), dev, dt)?,
                norm1_w: load_req(&st, &format!("{p}.norm1.weight"), dev, dt)?,
                norm1_b: load_req(&st, &format!("{p}.norm1.bias"), dev, dt)?,
                a1_q: load_req(&st, &format!("{p}.attn1.to_q.weight"), dev, dt)?,
                a1_k: load_req(&st, &format!("{p}.attn1.to_k.weight"), dev, dt)?,
                a1_v: load_req(&st, &format!("{p}.attn1.to_v.weight"), dev, dt)?,
                a1_q_norm: load_req(&st, &format!("{p}.attn1.q_norm.weight"), dev, dt)?,
                a1_k_norm: load_req(&st, &format!("{p}.attn1.k_norm.weight"), dev, dt)?,
                a1_out_w: load_req(&st, &format!("{p}.attn1.out_proj.weight"), dev, dt)?,
                a1_out_b: load_req(&st, &format!("{p}.attn1.out_proj.bias"), dev, dt)?,
                norm2_w: load_req(&st, &format!("{p}.norm2.weight"), dev, dt)?,
                norm2_b: load_req(&st, &format!("{p}.norm2.bias"), dev, dt)?,
                mlp_fc1_w: load_req(&st, &format!("{p}.mlp.fc1.weight"), dev, dt)?,
                mlp_fc1_b: load_req(&st, &format!("{p}.mlp.fc1.bias"), dev, dt)?,
                mlp_fc2_w: load_req(&st, &format!("{p}.mlp.fc2.weight"), dev, dt)?,
                mlp_fc2_b: load_req(&st, &format!("{p}.mlp.fc2.bias"), dev, dt)?,
            });
        }

        Ok(Self {
            cfg,
            x_emb_w,
            x_emb_b,
            t_fc1_w,
            t_fc1_b,
            t_fc2_w,
            t_fc2_b,
            blocks,
            dec_in_w,
            dec_in_b,
            dec_blocks,
            dec_out_w,
            dec_out_b,
        })
    }

    fn forward(&self, x_tokens: &Tensor, t_val: f32, cond: &Tensor) -> Result<Tensor> {
        let dev = x_tokens.device();
        let dt = x_tokens.dtype();
        let h_dim = self.cfg.denoiser.hidden_size;
        let heads = self.cfg.denoiser.num_heads;
        let hd = h_dim / heads;
        let scale = (hd as f32).sqrt().recip();

        let te = timestep_embed(t_val * self.cfg.denoiser.time_factor, h_dim, dev, dt)?;
        let te = silu(&linear(&te, &self.t_fc1_w, Some(&self.t_fc1_b))?)?;
        let te = linear(&te, &self.t_fc2_w, Some(&self.t_fc2_b))?;
        let te_act = silu(&te)?;

        let mut x = linear(x_tokens, &self.x_emb_w, Some(&self.x_emb_b))?;
        let seq = x.dims()[1];
        let c_seq = cond.dims()[1];

        for blk in &self.blocks {
            let m = linear(&te_act, &blk.mod_w, Some(&blk.mod_b))?;
            let sh_msa = m.narrow(1, 0, h_dim)?.contiguous()?.reshape((1, 1, h_dim))?;
            let sc_msa = m.narrow(1, h_dim, h_dim)?.contiguous()?.reshape((1, 1, h_dim))?;
            let gt_msa = m.narrow(1, h_dim * 2, h_dim)?.contiguous()?.reshape((1, 1, h_dim))?;
            let sh_mlp = m.narrow(1, h_dim * 3, h_dim)?.contiguous()?.reshape((1, 1, h_dim))?;
            let sc_mlp = m.narrow(1, h_dim * 4, h_dim)?.contiguous()?.reshape((1, 1, h_dim))?;
            let gt_mlp = m.narrow(1, h_dim * 5, h_dim)?.contiguous()?.reshape((1, 1, h_dim))?;

            let h1 = layer_norm(&x, Some(&blk.norm1_w), Some(&blk.norm1_b), 1e-6)?
                .broadcast_mul(&sc_msa.add_scalar(1.0)?)?
                .broadcast_add(&sh_msa)?;
            let q = rms_norm(&linear(&h1, &blk.a1_q, None)?.reshape((1, seq, heads, hd))?, &blk.a1_q_norm, 1e-6)?
                .transpose(1, 2)?
                .contiguous()?;
            let k = rms_norm(&linear(&h1, &blk.a1_k, None)?.reshape((1, seq, heads, hd))?, &blk.a1_k_norm, 1e-6)?
                .transpose(1, 2)?
                .contiguous()?;
            let v = linear(&h1, &blk.a1_v, None)?
                .reshape((1, seq, heads, hd))?
                .transpose(1, 2)?
                .contiguous()?;
            let sa = softmax_dim(&q.matmul(&k.transpose(2, 3)?)?.mul_scalar(scale)?, 3)?
                .matmul(&v)?
                .transpose(1, 2)?
                .contiguous()?
                .reshape((1, seq, h_dim))?;
            x = x.add(&linear(&sa, &blk.a1_out_w, Some(&blk.a1_out_b))?.broadcast_mul(&gt_msa)?)?;

            let h2 = layer_norm(&x, Some(&blk.norm2_w), Some(&blk.norm2_b), 1e-6)?;
            let cq = rms_norm(&linear(&h2, &blk.a2_q, None)?.reshape((1, seq, heads, hd))?, &blk.a2_q_norm, 1e-6)?
                .transpose(1, 2)?
                .contiguous()?;
            let ck = rms_norm(&linear(cond, &blk.a2_k, None)?.reshape((1, c_seq, heads, hd))?, &blk.a2_k_norm, 1e-6)?
                .transpose(1, 2)?
                .contiguous()?;
            let cv = linear(cond, &blk.a2_v, None)?
                .reshape((1, c_seq, heads, hd))?
                .transpose(1, 2)?
                .contiguous()?;
            let ca = softmax_dim(&cq.matmul(&ck.transpose(2, 3)?)?.mul_scalar(scale)?, 3)?
                .matmul(&cv)?
                .transpose(1, 2)?
                .contiguous()?
                .reshape((1, seq, h_dim))?;
            x = x.add(&linear(&ca, &blk.a2_out_w, Some(&blk.a2_out_b))?)?;

            let h3 = layer_norm(&x, Some(&blk.norm3_w), Some(&blk.norm3_b), 1e-6)?
                .broadcast_mul(&sc_mlp.add_scalar(1.0)?)?
                .broadcast_add(&sh_mlp)?;
            let mh = gelu_exact(&linear(&h3, &blk.mlp_fc1_w, Some(&blk.mlp_fc1_b))?)?;
            let mo = linear(&mh, &blk.mlp_fc2_w, Some(&blk.mlp_fc2_b))?.broadcast_mul(&gt_mlp)?;
            x = x.add(&mo)?;
        }

        let p3 = x_tokens.dims()[2];
        let dh = self.cfg.denoiser.decoder_hidden_size;
        let mut vox = linear(&x_tokens.reshape((1, seq * p3, 1))?, &self.dec_in_w, Some(&self.dec_in_b))?;
        for db in &self.dec_blocks {
            let vn = layer_norm(&vox, Some(&db.norm1_w), Some(&db.norm1_b), 1e-6)?;
            let comp = linear(&vn.reshape((1, seq, p3 * dh))?, &db.compact_proj_w, Some(&db.compact_proj_b))?
                .add(&x)?;
            let dq = rms_norm(&linear(&comp, &db.a1_q, None)?.reshape((1, seq, heads, hd))?, &db.a1_q_norm, 1e-6)?
                .transpose(1, 2)?
                .contiguous()?;
            let dk = rms_norm(&linear(&comp, &db.a1_k, None)?.reshape((1, seq, heads, hd))?, &db.a1_k_norm, 1e-6)?
                .transpose(1, 2)?
                .contiguous()?;
            let dv = linear(&comp, &db.a1_v, None)?
                .reshape((1, seq, heads, hd))?
                .transpose(1, 2)?
                .contiguous()?;
            let da = softmax_dim(&dq.matmul(&dk.transpose(2, 3)?)?.mul_scalar(scale)?, 3)?
                .matmul(&dv)?
                .transpose(1, 2)?
                .contiguous()?
                .reshape((1, seq, h_dim))?;
            let da = linear(&da, &db.a1_out_w, Some(&db.a1_out_b))?;
            let unp = linear(&da, &db.compact_unproj_w, Some(&db.compact_unproj_b))?
                .reshape((1, seq * p3, dh))?;
            vox = vox.add(&unp)?;

            let vn2 = layer_norm(&vox, Some(&db.norm2_w), Some(&db.norm2_b), 1e-6)?;
            let vm = gelu_exact(&linear(&vn2, &db.mlp_fc1_w, Some(&db.mlp_fc1_b))?)?;
            vox = vox.add(&linear(&vm, &db.mlp_fc2_w, Some(&db.mlp_fc2_b))?)?;
        }

        let out = linear(&vox, &self.dec_out_w, Some(&self.dec_out_b))?;
        Ok(out.reshape((1, seq, p3))?)
    }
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

    pub fn generate_mesh(&self, image: &RgbImage, params: &Direct3dV3Params) -> Result<Mesh3dData> {
        let _ng = synaptix_core::grad::NoGradGuard::new();
        let dino = DinoV3Encoder::load_from_bundle(&self.bundle, self.device, self.dtype)?;
        let n_layers = dino.config.num_hidden_layers;
        let taps = [
            n_layers / 4 - 1,
            n_layers / 2 - 1,
            (3 * n_layers) / 4 - 1,
            n_layers - 1,
        ];
        let cond = dino.encode_image_layers(image, 512, &taps)?;
        let uncond = Tensor::zeros(cond.dims(), self.dtype, self.device)?;
        drop(dino);

        let stage_name = match params.resolution {
            r if r >= 1536 => "shape_transformers_1536",
            r if r >= 1024 => "shape_transformers_1024",
            _ => "shape_transformers_512",
        };
        let stage = StageTransformer::load(&self.bundle, stage_name, self.device, self.dtype)?;

        let p = stage.cfg.denoiser.patch_size;
        let grid_blocks = (params.resolution / p).clamp(4, 16);
        let token_dim = p * p * p;
        let active_tokens = (grid_blocks * grid_blocks * grid_blocks).min(512);

        let mut z = randn_seeded(&[1, active_tokens, token_dim], params.seed, self.device, self.dtype)?;
        let steps = params.steps.max(1);
        for s in 0..steps {
            let t0 = 1.0 - (s as f32) / (steps as f32);
            let t1 = 1.0 - ((s + 1) as f32) / (steps as f32);
            let dt_step = t1 - t0;
            let v_cond = stage.forward(&z, t0, &cond)?;
            let v = if t0 >= params.cfg_interval.0 && t0 <= params.cfg_interval.1 && params.guidance_scale > 1.01 {
                let v_uncond = stage.forward(&z, t0, &uncond)?;
                v_uncond.add(&v_cond.sub(&v_uncond)?.mul_scalar(params.guidance_scale)?)?
            } else {
                v_cond
            };
            z = z.add(&v.mul_scalar(dt_step)?)?;
        }

        let sdf_raw = z.to_dtype(DType::F32)?.to_device(Device::Cpu)?.flatten_all()?.to_vec1::<f32>()?;
        let side = ((sdf_raw.len() as f32).cbrt().floor() as usize).clamp(16, 128);
        let need = side * side * side;
        let sdf = if sdf_raw.len() >= need {
            sdf_raw[..need].to_vec()
        } else {
            let mut pad = sdf_raw;
            pad.resize(need, 1.0);
            pad
        };
        Ok(extract_isosurface_surface_nets(
            &sdf,
            [side, side, side],
            params.mc_threshold,
            [-1.0, -1.0, -1.0],
            [1.0, 1.0, 1.0],
        ))
    }
}
