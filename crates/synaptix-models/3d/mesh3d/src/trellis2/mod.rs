pub mod slat_dec;
pub mod ss_dec;

use crate::dinov3::DinoV3Encoder;
use crate::error::{Mesh3dError, Result};
use crate::mesh::Mesh3dData;
use crate::ops::{linear_proj as lin, randn_seeded};
use crate::pbr::PbrMapSet;
use image::{ImageBuffer, Rgb, RgbImage};
use safetensors::SafeTensors;
use serde::Deserialize;
use slat_dec::{bake_voxel_pbr_to_mesh, decode_flexi_dual_grid_mesh, SparseUnetVaeDecoder};
use ss_dec::SparseStructureDecoder;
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
pub struct TrellisFlowArgs {
    #[serde(default = "def_res")]
    pub resolution: usize,
    #[serde(default = "def_ch")]
    pub in_channels: usize,
    #[serde(default = "def_ch")]
    pub out_channels: usize,
    #[serde(default = "def_mch")]
    pub model_channels: usize,
    #[serde(default = "def_cch")]
    pub cond_channels: usize,
    #[serde(default = "def_blocks")]
    pub num_blocks: usize,
    #[serde(default = "def_heads")]
    pub num_heads: usize,
}

fn def_res() -> usize { 16 }
fn def_ch() -> usize { 8 }
fn def_mch() -> usize { 1536 }
fn def_cch() -> usize { 1024 }
fn def_blocks() -> usize { 30 }
fn def_heads() -> usize { 12 }

impl Default for TrellisFlowArgs {
    fn default() -> Self {
        Self {
            resolution: 16,
            in_channels: 8,
            out_channels: 8,
            model_channels: 1536,
            cond_channels: 1024,
            num_blocks: 30,
            num_heads: 12,
        }
    }
}

#[derive(Clone, Debug, Deserialize)]
struct TrellisFlowJson {
    #[serde(default)]
    args: TrellisFlowArgs,
}

#[derive(Clone, Copy, Debug)]
pub struct Trellis2Params {
    pub resolution: usize,
    pub steps: usize,
    pub guidance_strength: f32,
    pub guidance_interval: (f32, f32),
    pub rescale_t: f32,
    pub texture_size: u32,
    pub seed: u64,
}

impl Default for Trellis2Params {
    fn default() -> Self {
        Self {
            resolution: 512,
            steps: 12,
            guidance_strength: 7.5,
            guidance_interval: (0.6, 1.0),
            rescale_t: 5.0,
            texture_size: 2048,
            seed: 42,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Trellis2Result {
    pub mesh: Mesh3dData,
    pub pbr: PbrMapSet,
}

struct SlatBlock {
    modulation: Tensor,
    self_qkv_w: Tensor,
    self_qkv_b: Option<Tensor>,
    self_q_rms: Tensor,
    self_k_rms: Tensor,
    self_out_w: Tensor,
    self_out_b: Option<Tensor>,
    norm2_w: Tensor,
    norm2_b: Tensor,
    cross_q_w: Tensor,
    cross_q_b: Option<Tensor>,
    cross_kv_w: Tensor,
    cross_kv_b: Option<Tensor>,
    cross_q_rms: Tensor,
    cross_k_rms: Tensor,
    cross_out_w: Tensor,
    cross_out_b: Option<Tensor>,
    mlp0_w: Tensor,
    mlp0_b: Option<Tensor>,
    mlp2_w: Tensor,
    mlp2_b: Option<Tensor>,
}

struct SlatFlowNet {
    args: TrellisFlowArgs,
    in_w: Tensor,
    in_b: Option<Tensor>,
    t_mlp0_w: Tensor,
    t_mlp0_b: Option<Tensor>,
    t_mlp2_w: Tensor,
    t_mlp2_b: Option<Tensor>,
    shared_mod_w: Tensor,
    shared_mod_b: Tensor,
    blocks: Vec<SlatBlock>,
    out_w: Tensor,
    out_b: Option<Tensor>,
}

fn load_opt(st: &SafeTensors<'_>, name: &str, dev: Device, dt: DType) -> Result<Option<Tensor>> {
    if let Ok(v) = st.tensor(name) {
        let src = match v.dtype() {
            safetensors::Dtype::F32 => DType::F32,
            safetensors::Dtype::F16 => DType::F16,
            safetensors::Dtype::BF16 => DType::BF16,
            other => return Err(Mesh3dError::Safetensors(format!("unsupported dtype {other:?}"))),
        };
        let t = Tensor::from_raw_bytes(v.data().to_vec(), v.shape(), src, Device::Cpu)?
            .to_device(dev)?
            .to_dtype(dt)?;
        return Ok(Some(t));
    }
    Ok(None)
}

fn load_req(st: &SafeTensors<'_>, name: &str, dev: Device, dt: DType) -> Result<Tensor> {
    load_opt(st, name, dev, dt)?
        .ok_or_else(|| Mesh3dError::Safetensors(format!("missing trellis2 tensor {name}")))
}

fn build_3d_rope(
    coords: &[[f32; 3]],
    head_dim: usize,
    dev: Device,
    dt: DType,
) -> Result<(Tensor, Tensor)> {
    let seq = coords.len();
    let half = head_dim / 2;
    let axis_pairs = half / 3;
    let mut cos_v = Vec::with_capacity(seq * half);
    let mut sin_v = Vec::with_capacity(seq * half);
    let freqs: Vec<f32> = (0..axis_pairs)
        .map(|i| 1.0 / (10000.0f32).powf((i as f32) / (axis_pairs.max(1) as f32)))
        .collect();
    for &[cx, cy, cz] in coords {
        let mut p = 0usize;
        for &val in &[cx, cy, cz] {
            for &f in &freqs {
                let a = val * f;
                cos_v.push(a.cos());
                sin_v.push(a.sin());
                p += 1;
            }
        }
        while p < half {
            cos_v.push(1.0);
            sin_v.push(0.0);
            p += 1;
        }
    }
    let cos = Tensor::from_vec(cos_v, (1, 1, seq, half), dev)?.to_dtype(dt)?;
    let sin = Tensor::from_vec(sin_v, (1, 1, seq, half), dev)?.to_dtype(dt)?;
    Ok((cos, sin))
}

fn apply_rope_pairs(x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
    let dims = x.dims();
    let (b, h, s, hd) = (dims[0], dims[1], dims[2], dims[3]);
    let half = hd / 2;
    let xr = x.reshape(&[b, h, s, half, 2])?;
    let x0 = xr.narrow(4, 0, 1)?.contiguous()?.reshape(&[b, h, s, half])?;
    let x1 = xr.narrow(4, 1, 1)?.contiguous()?.reshape(&[b, h, s, half])?;
    let y0 = x0.broadcast_mul(cos)?.sub(&x1.broadcast_mul(sin)?)?;
    let y1 = x0.broadcast_mul(sin)?.add(&x1.broadcast_mul(cos)?)?;
    let y0 = y0.reshape(&[b, h, s, half, 1])?;
    let y1 = y1.reshape(&[b, h, s, half, 1])?;
    Ok(Tensor::cat(&[&y0, &y1], 4)?.contiguous()?.reshape(&[b, h, s, hd])?)
}

fn unit_layer_norm(x: &Tensor) -> Result<Tensor> {
    Ok(layer_norm(x, None, None, 1e-6)?)
}

fn time_sin_embed(t: f32, dim: usize, dev: Device, dt: DType) -> Result<Tensor> {
    let half = dim / 2;
    let mut v = Vec::with_capacity(dim);
    for i in 0..half {
        let freq = (-((10000.0f32).ln()) * (i as f32) / (half.max(1) as f32)).exp();
        v.push((t * 1000.0 * freq).cos());
    }
    for i in 0..half {
        let freq = (-((10000.0f32).ln()) * (i as f32) / (half.max(1) as f32)).exp();
        v.push((t * 1000.0 * freq).sin());
    }
    Ok(Tensor::from_vec(v, (1, dim), dev)?.to_dtype(dt)?)
}

impl SlatFlowNet {
    fn load(bundle: &Bundle, comp: &str, json_path: &str, dev: Device, dt: DType) -> Result<Self> {
        let args = match bundle.read_file(json_path) {
            Ok(b) => serde_json::from_slice::<TrellisFlowJson>(b.as_ref())?.args,
            Err(_) => TrellisFlowArgs::default(),
        };
        let (slice, _) = bundle.tensors_slice_for(comp)?;
        let st = SafeTensors::deserialize(slice)
            .map_err(|e| Mesh3dError::Safetensors(e.to_string()))?;

        let in_w = load_req(&st, "input_layer.weight", dev, dt)?;
        let in_b = load_opt(&st, "input_layer.bias", dev, dt)?;
        let t_mlp0_w = load_req(&st, "t_embedder.mlp.0.weight", dev, dt)?;
        let t_mlp0_b = load_opt(&st, "t_embedder.mlp.0.bias", dev, dt)?;
        let t_mlp2_w = load_req(&st, "t_embedder.mlp.2.weight", dev, dt)?;
        let t_mlp2_b = load_opt(&st, "t_embedder.mlp.2.bias", dev, dt)?;
        let shared_mod_w = load_req(&st, "adaLN_modulation.1.weight", dev, dt)?;
        let shared_mod_b = load_req(&st, "adaLN_modulation.1.bias", dev, dt)?;
        let out_w = load_req(&st, "out_layer.weight", dev, dt)?;
        let out_b = load_opt(&st, "out_layer.bias", dev, dt)?;

        let mut blocks = Vec::with_capacity(args.num_blocks);
        for i in 0..args.num_blocks {
            let p = format!("blocks.{i}");
            blocks.push(SlatBlock {
                modulation: load_req(&st, &format!("{p}.modulation"), dev, dt)?,
                self_qkv_w: load_req(&st, &format!("{p}.self_attn.to_qkv.weight"), dev, dt)?,
                self_qkv_b: load_opt(&st, &format!("{p}.self_attn.to_qkv.bias"), dev, dt)?,
                self_q_rms: load_req(&st, &format!("{p}.self_attn.q_rms_norm.gamma"), dev, dt)?,
                self_k_rms: load_req(&st, &format!("{p}.self_attn.k_rms_norm.gamma"), dev, dt)?,
                self_out_w: load_req(&st, &format!("{p}.self_attn.to_out.weight"), dev, dt)?,
                self_out_b: load_opt(&st, &format!("{p}.self_attn.to_out.bias"), dev, dt)?,
                norm2_w: load_req(&st, &format!("{p}.norm2.weight"), dev, dt)?,
                norm2_b: load_req(&st, &format!("{p}.norm2.bias"), dev, dt)?,
                cross_q_w: load_req(&st, &format!("{p}.cross_attn.to_q.weight"), dev, dt)?,
                cross_q_b: load_opt(&st, &format!("{p}.cross_attn.to_q.bias"), dev, dt)?,
                cross_kv_w: load_req(&st, &format!("{p}.cross_attn.to_kv.weight"), dev, dt)?,
                cross_kv_b: load_opt(&st, &format!("{p}.cross_attn.to_kv.bias"), dev, dt)?,
                cross_q_rms: load_req(&st, &format!("{p}.cross_attn.q_rms_norm.gamma"), dev, dt)?,
                cross_k_rms: load_req(&st, &format!("{p}.cross_attn.k_rms_norm.gamma"), dev, dt)?,
                cross_out_w: load_req(&st, &format!("{p}.cross_attn.to_out.weight"), dev, dt)?,
                cross_out_b: load_opt(&st, &format!("{p}.cross_attn.to_out.bias"), dev, dt)?,
                mlp0_w: load_req(&st, &format!("{p}.mlp.mlp.0.weight"), dev, dt)?,
                mlp0_b: load_opt(&st, &format!("{p}.mlp.mlp.0.bias"), dev, dt)?,
                mlp2_w: load_req(&st, &format!("{p}.mlp.mlp.2.weight"), dev, dt)?,
                mlp2_b: load_opt(&st, &format!("{p}.mlp.mlp.2.bias"), dev, dt)?,
            });
        }

        Ok(Self {
            args,
            in_w,
            in_b,
            t_mlp0_w,
            t_mlp0_b,
            t_mlp2_w,
            t_mlp2_b,
            shared_mod_w,
            shared_mod_b,
            blocks,
            out_w,
            out_b,
        })
    }

    fn forward(
        &self,
        x_in: &Tensor,
        t: f32,
        cond: &Tensor,
        rope: Option<&(Tensor, Tensor)>,
    ) -> Result<Tensor> {
        let dev = x_in.device();
        let dt = x_in.dtype();
        let c = self.args.model_channels;
        let heads = self.args.num_heads;
        let hd = c / heads;
        let scale = (hd as f32).sqrt().recip();

        let te0 = time_sin_embed(t, 256, dev, dt)?;
        let te = silu(&lin(&te0, &self.t_mlp0_w, self.t_mlp0_b.as_ref())?)?;
        let te = lin(&te, &self.t_mlp2_w, self.t_mlp2_b.as_ref())?;
        let shared_mod = lin(&silu(&te)?, &self.shared_mod_w, Some(&self.shared_mod_b))?;

        let mut x = lin(x_in, &self.in_w, self.in_b.as_ref())?;
        let seq = x.dims()[1];
        let c_seq = cond.dims()[1];

        for blk in &self.blocks {
            let m = shared_mod.broadcast_add(&blk.modulation)?;
            let sh_msa = m.narrow(1, 0, c)?.contiguous()?.reshape((1, 1, c))?;
            let sc_msa = m.narrow(1, c, c)?.contiguous()?.reshape((1, 1, c))?;
            let gt_msa = m.narrow(1, c * 2, c)?.contiguous()?.reshape((1, 1, c))?;
            let sh_mlp = m.narrow(1, c * 3, c)?.contiguous()?.reshape((1, 1, c))?;
            let sc_mlp = m.narrow(1, c * 4, c)?.contiguous()?.reshape((1, 1, c))?;
            let gt_mlp = m.narrow(1, c * 5, c)?.contiguous()?.reshape((1, 1, c))?;

            let h1 = unit_layer_norm(&x)?
                .broadcast_mul(&sc_msa.add_scalar(1.0)?)?
                .broadcast_add(&sh_msa)?;
            let qkv = lin(&h1, &blk.self_qkv_w, blk.self_qkv_b.as_ref())?;
            let q = qkv.narrow(2, 0, c)?.contiguous()?.reshape((1, seq, heads, hd))?;
            let k = qkv.narrow(2, c, c)?.contiguous()?.reshape((1, seq, heads, hd))?;
            let v = qkv.narrow(2, c * 2, c)?.contiguous()?.reshape((1, seq, heads, hd))?.transpose(1, 2)?.contiguous()?;
            let q = rms_norm(&q, &blk.self_q_rms.reshape((1, 1, heads, hd))?, 1e-6)?.transpose(1, 2)?.contiguous()?;
            let k = rms_norm(&k, &blk.self_k_rms.reshape((1, 1, heads, hd))?, 1e-6)?.transpose(1, 2)?.contiguous()?;
            let (q, k) = if let Some((rc, rs)) = rope {
                (apply_rope_pairs(&q, rc, rs)?, apply_rope_pairs(&k, rc, rs)?)
            } else {
                (q, k)
            };
            let sa = softmax_dim(&q.matmul(&k.transpose(2, 3)?)?.mul_scalar(scale)?, 3)?
                .matmul(&v)?
                .transpose(1, 2)?
                .contiguous()?
                .reshape((1, seq, c))?;
            x = x.add(&lin(&sa, &blk.self_out_w, blk.self_out_b.as_ref())?.broadcast_mul(&gt_msa)?)?;

            let h2 = layer_norm(&x, Some(&blk.norm2_w), Some(&blk.norm2_b), 1e-6)?;
            let cq = lin(&h2, &blk.cross_q_w, blk.cross_q_b.as_ref())?.reshape((1, seq, heads, hd))?;
            let ckv = lin(cond, &blk.cross_kv_w, blk.cross_kv_b.as_ref())?;
            let ck = ckv.narrow(2, 0, c)?.contiguous()?.reshape((1, c_seq, heads, hd))?;
            let cv = ckv.narrow(2, c, c)?.contiguous()?.reshape((1, c_seq, heads, hd))?.transpose(1, 2)?.contiguous()?;
            let cq = rms_norm(&cq, &blk.cross_q_rms.reshape((1, 1, heads, hd))?, 1e-6)?.transpose(1, 2)?.contiguous()?;
            let ck = rms_norm(&ck, &blk.cross_k_rms.reshape((1, 1, heads, hd))?, 1e-6)?.transpose(1, 2)?.contiguous()?;
            let ca = softmax_dim(&cq.matmul(&ck.transpose(2, 3)?)?.mul_scalar(scale)?, 3)?
                .matmul(&cv)?
                .transpose(1, 2)?
                .contiguous()?
                .reshape((1, seq, c))?;
            x = x.add(&lin(&ca, &blk.cross_out_w, blk.cross_out_b.as_ref())?)?;

            let h3 = unit_layer_norm(&x)?
                .broadcast_mul(&sc_mlp.add_scalar(1.0)?)?
                .broadcast_add(&sh_mlp)?;
            let mh = gelu_exact(&lin(&h3, &blk.mlp0_w, blk.mlp0_b.as_ref())?)?;
            let mo = lin(&mh, &blk.mlp2_w, blk.mlp2_b.as_ref())?.broadcast_mul(&gt_mlp)?;
            x = x.add(&mo)?;
        }

        lin(&unit_layer_norm(&x)?, &self.out_w, self.out_b.as_ref())
    }
}



fn tensor_std_scalar(t: &Tensor) -> Result<f32> {
    let v = t.to_dtype(DType::F32)?.to_device(Device::Cpu)?.flatten_all()?.to_vec1::<f32>()?;
    if v.is_empty() {
        return Ok(1.0);
    }
    let n = v.len() as f64;
    let mean = v.iter().map(|&x| x as f64).sum::<f64>() / n;
    let var = v.iter().map(|&x| {
        let d = x as f64 - mean;
        d * d
    }).sum::<f64>() / (n - 1.0).max(1.0);
    Ok((var.sqrt() as f32).max(1e-6))
}

fn flow_euler_sample_cond(
    net: &SlatFlowNet,
    init_noise: Tensor,
    extra_cond_ch: Option<&Tensor>,
    cond: &Tensor,
    uncond: &Tensor,
    rope: Option<&(Tensor, Tensor)>,
    steps: usize,
    cfg: f32,
    cfg_rescale: f32,
    cfg_interval: (f32, f32),
    rescale_t: f32,
) -> Result<Tensor> {
    let mut x = init_noise;
    let steps = steps.max(1);
    let sigma_min = 1e-5f32;
    let warp = |u: f32| -> f32 { (rescale_t * u) / (1.0 + (rescale_t - 1.0) * u) };
    for s in 0..steps {
        let t_cur = warp(1.0 - (s as f32) / (steps as f32));
        let t_next = warp(1.0 - ((s + 1) as f32) / (steps as f32));
        let dt = t_next - t_cur;
        let inp = if let Some(ec) = extra_cond_ch {
            Tensor::cat(&[&x, ec], 2)?.contiguous()?
        } else {
            x.clone()
        };
        let vc = net.forward(&inp, t_cur, cond, rope)?;
        let v = if t_cur >= cfg_interval.0 && t_cur <= cfg_interval.1 && cfg > 1.01 {
            let vu = net.forward(&inp, t_cur, uncond, rope)?;
            let v_cfg = vu.add(&vc.sub(&vu)?.mul_scalar(cfg)?)?;
            if cfg_rescale > 1e-4 {
                let s_t = sigma_min + (1.0 - sigma_min) * t_cur;
                let x_s = x.mul_scalar(1.0 - sigma_min)?;
                let x0_pos = x_s.sub(&vc.mul_scalar(s_t)?)?;
                let x0_cfg = x_s.sub(&v_cfg.mul_scalar(s_t)?)?;
                let ratio = tensor_std_scalar(&x0_pos)? / tensor_std_scalar(&x0_cfg)?;
                let x0_rescaled = x0_cfg.mul_scalar(ratio)?;
                let x0 = x0_rescaled
                    .mul_scalar(cfg_rescale)?
                    .add(&x0_cfg.mul_scalar(1.0 - cfg_rescale)?)?;
                x_s.sub(&x0)?.mul_scalar(1.0 / s_t.max(1e-6))?
            } else {
                v_cfg
            }
        } else {
            vc
        };
        x = x.add(&v.mul_scalar(dt)?)?;
    }
    Ok(x)
}

fn flow_euler_sample(
    net: &SlatFlowNet,
    init_noise: Tensor,
    cond: &Tensor,
    uncond: &Tensor,
    rope: Option<&(Tensor, Tensor)>,
    steps: usize,
    cfg: f32,
    cfg_rescale: f32,
    cfg_interval: (f32, f32),
    rescale_t: f32,
) -> Result<Tensor> {
    flow_euler_sample_cond(
        net,
        init_noise,
        None,
        cond,
        uncond,
        rope,
        steps,
        cfg,
        cfg_rescale,
        cfg_interval,
        rescale_t,
    )
}

pub struct Trellis2Model {
    bundle: Bundle,
    device: Device,
    dtype: DType,
}

#[derive(Clone, Debug, Deserialize)]
struct NormStats {
    mean: Vec<f32>,
    std: Vec<f32>,
}

#[derive(Clone, Debug, Deserialize)]
struct PipelineNormArgs {
    shape_slat_normalization: NormStats,
    tex_slat_normalization: NormStats,
}

#[derive(Clone, Debug, Deserialize)]
struct PipelineNormJson {
    args: PipelineNormArgs,
}

fn preprocess_image_for_trellis2(image: &RgbImage) -> RgbImage {
    let (w, h) = image.dimensions();
    let n = (w as usize) * (h as usize);
    let mut is_bg = vec![false; n];
    let mut stack = Vec::new();
    let is_white = |p: &Rgb<u8>| p[0] > 238 && p[1] > 238 && p[2] > 238;
    for x in 0..w {
        for &y in &[0u32, h.saturating_sub(1)] {
            let idx = (y * w + x) as usize;
            if !is_bg[idx] && is_white(image.get_pixel(x, y)) {
                is_bg[idx] = true;
                stack.push((x, y));
            }
        }
    }
    for y in 0..h {
        for &x in &[0u32, w.saturating_sub(1)] {
            let idx = (y * w + x) as usize;
            if !is_bg[idx] && is_white(image.get_pixel(x, y)) {
                is_bg[idx] = true;
                stack.push((x, y));
            }
        }
    }
    while let Some((x, y)) = stack.pop() {
        for (nx, ny) in [
            (x.wrapping_sub(1), y),
            (x + 1, y),
            (x, y.wrapping_sub(1)),
            (x, y + 1),
        ] {
            if nx < w && ny < h {
                let idx = (ny * w + nx) as usize;
                if !is_bg[idx] && is_white(image.get_pixel(nx, ny)) {
                    is_bg[idx] = true;
                    stack.push((nx, ny));
                }
            }
        }
    }
    let (mut min_x, mut min_y, mut max_x, mut max_y) = (w, h, 0u32, 0u32);
    for y in 0..h {
        for x in 0..w {
            if !is_bg[(y * w + x) as usize] {
                min_x = min_x.min(x);
                min_y = min_y.min(y);
                max_x = max_x.max(x);
                max_y = max_y.max(y);
            }
        }
    }
    if max_x <= min_x || max_y <= min_y {
        return image.clone();
    }
    let bw = max_x - min_x + 1;
    let bh = max_y - min_y + 1;
    let side = ((bw.max(bh) as f32) * 1.06).ceil() as u32;
    let cx = (min_x + max_x) as i32 / 2;
    let cy = (min_y + max_y) as i32 / 2;
    let x0 = cx - (side as i32) / 2;
    let y0 = cy - (side as i32) / 2;
    let mut out: RgbImage = ImageBuffer::from_pixel(side, side, Rgb([0, 0, 0]));
    for y in 0..side {
        let sy = y0 + y as i32;
        if sy < 0 || sy >= h as i32 {
            continue;
        }
        for x in 0..side {
            let sx = x0 + x as i32;
            if sx < 0 || sx >= w as i32 {
                continue;
            }
            let idx = (sy as u32 * w + sx as u32) as usize;
            if !is_bg[idx] {
                out.put_pixel(x, y, *image.get_pixel(sx as u32, sy as u32));
            }
        }
    }
    out
}

fn denormalize_slat(slat: &Tensor, stats: &NormStats, dev: Device) -> Result<Tensor> {
    let c = stats.mean.len();
    let mean = Tensor::from_vec(stats.mean.clone(), (1, c), dev)?;
    let std = Tensor::from_vec(stats.std.clone(), (1, c), dev)?;
    let x = slat.to_dtype(DType::F32)?;
    Ok(x.broadcast_mul(&std)?.broadcast_add(&mean)?)
}

impl Trellis2Model {
    pub fn open(bundle_path: &Path, device: Device, dtype: DType) -> Result<Self> {
        let bundle = Bundle::open(bundle_path)?;
        Ok(Self {
            bundle,
            device,
            dtype,
        })
    }

    pub fn generate(&self, image: &RgbImage, params: &Trellis2Params) -> Result<Trellis2Result> {
        let _ng = synaptix_core::grad::NoGradGuard::new();
        let norm_cfg: PipelineNormJson = serde_json::from_slice(
            self.bundle.read_file("pipeline.json")?.as_ref(),
        )?;
        let prep_img = preprocess_image_for_trellis2(image);

        let dino = DinoV3Encoder::load_from_bundle(&self.bundle, self.device, self.dtype)?;
        let cond = dino.encode_image_layers(&prep_img, 512, &[])?;
        let uncond = Tensor::zeros(cond.dims(), self.dtype, self.device)?;
        drop(dino);

        let ss_flow = SlatFlowNet::load(
            &self.bundle,
            "ss_flow",
            "ckpts/ss_flow_img_dit_1_3B_64_bf16.json",
            self.device,
            self.dtype,
        )?;
        let ss_res = ss_flow.args.resolution;
        let ss_tokens = ss_res * ss_res * ss_res;
        let mut ss_coords = Vec::with_capacity(ss_tokens);
        for i in 0..ss_res {
            for j in 0..ss_res {
                for k in 0..ss_res {
                    ss_coords.push([i as f32, j as f32, k as f32]);
                }
            }
        }
        let ss_hd = ss_flow.args.model_channels / ss_flow.args.num_heads;
        let ss_rope = build_3d_rope(&ss_coords, ss_hd, self.device, self.dtype)?;
        let z_ss = randn_seeded(&[1, ss_tokens, ss_flow.args.in_channels], params.seed, self.device, self.dtype)?;
        let lat_ss = flow_euler_sample(
            &ss_flow,
            z_ss,
            &cond,
            &uncond,
            Some(&ss_rope),
            params.steps,
            params.guidance_strength,
            0.7,
            params.guidance_interval,
            params.rescale_t,
        )?;
        drop(ss_flow);
        drop(ss_rope);

        let ss_dec = SparseStructureDecoder::load(&self.bundle, self.device, self.dtype)?;
        let occ_t = ss_dec.decode(&lat_ss, ss_res)?;
        drop(ss_dec);
        let occ_res = occ_t.dims()[2];
        let occ_vals = occ_t
            .to_dtype(DType::F32)?
            .to_device(Device::Cpu)?
            .flatten_all()?
            .to_vec1::<f32>()?;

        let slat_res = 32usize;
        let ratio = (occ_res / slat_res).max(1);
        let mut active_i32: Vec<[i32; 3]> = Vec::new();
        let mut active_f32: Vec<[f32; 3]> = Vec::new();
        for x in 0..slat_res {
            for y in 0..slat_res {
                for z in 0..slat_res {
                    let mut hit = false;
                    'pool: for dx in 0..ratio {
                        for dy in 0..ratio {
                            for dz in 0..ratio {
                                let ox = x * ratio + dx;
                                let oy = y * ratio + dy;
                                let oz = z * ratio + dz;
                                if occ_vals[(ox * occ_res + oy) * occ_res + oz] > 0.0 {
                                    hit = true;
                                    break 'pool;
                                }
                            }
                        }
                    }
                    if hit {
                        active_i32.push([x as i32, y as i32, z as i32]);
                        active_f32.push([x as f32, y as f32, z as f32]);
                    }
                }
            }
        }
        if active_i32.is_empty() {
            active_i32.push([16, 16, 16]);
            active_f32.push([16.0, 16.0, 16.0]);
        }
        let n_sparse = active_i32.len();

        let shape_flow = SlatFlowNet::load(
            &self.bundle,
            "shape_flow_512",
            "ckpts/slat_flow_img2shape_dit_1_3B_512_bf16.json",
            self.device,
            self.dtype,
        )?;
        let sp_hd = shape_flow.args.model_channels / shape_flow.args.num_heads;
        let sp_rope = build_3d_rope(&active_f32, sp_hd, self.device, self.dtype)?;
        let z_shape = randn_seeded(
            &[1, n_sparse, shape_flow.args.in_channels],
            params.seed + 1,
            self.device,
            self.dtype,
        )?;
        let shape_slat_norm = flow_euler_sample(
            &shape_flow,
            z_shape,
            &cond,
            &uncond,
            Some(&sp_rope),
            params.steps,
            params.guidance_strength,
            0.5,
            params.guidance_interval,
            3.0,
        )?;
        drop(shape_flow);

        let tex_flow = SlatFlowNet::load(
            &self.bundle,
            "tex_flow_512",
            "ckpts/slat_flow_imgshape2tex_dit_1_3B_512_bf16.json",
            self.device,
            self.dtype,
        )?;
        let tex_out_ch = tex_flow.args.out_channels;
        let z_tex = randn_seeded(
            &[1, n_sparse, tex_out_ch],
            params.seed + 2,
            self.device,
            self.dtype,
        )?;
        let tex_slat_norm = flow_euler_sample_cond(
            &tex_flow,
            z_tex,
            Some(&shape_slat_norm),
            &cond,
            &uncond,
            Some(&sp_rope),
            params.steps,
            1.0,
            0.0,
            (0.6, 0.9),
            3.0,
        )?;
        drop(tex_flow);
        drop(sp_rope);

        let shape_slat_2d = shape_slat_norm.reshape(&[n_sparse, 32])?;
        let shape_slat = denormalize_slat(
            &shape_slat_2d,
            &norm_cfg.args.shape_slat_normalization,
            self.device,
        )?;
        let tex_slat_2d = tex_slat_norm.reshape(&[n_sparse, 32])?;
        let tex_slat = denormalize_slat(
            &tex_slat_2d,
            &norm_cfg.args.tex_slat_normalization,
            self.device,
        )?;

        let shape_dec = SparseUnetVaeDecoder::load(
            &self.bundle,
            "shape_dec",
            true,
            self.device,
            self.dtype,
        )?;
        let (shape_out, hr_coords, subs) = shape_dec.decode(&shape_slat, &active_i32, None)?;
        drop(shape_dec);

        let out_res = slat_res * 16;
        let (mut mesh, vert_vox) = decode_flexi_dual_grid_mesh(&shape_out, &hr_coords, out_res)?;
        drop(shape_out);

        let tex_dec = SparseUnetVaeDecoder::load(
            &self.bundle,
            "tex_dec",
            false,
            self.device,
            self.dtype,
        )?;
        let (tex_out, _, _) = tex_dec.decode(&tex_slat, &active_i32, Some(&subs))?;
        drop(tex_dec);

        let ts = params.texture_size.clamp(256, 4096);
        let pbr = bake_voxel_pbr_to_mesh(&mut mesh, &vert_vox, &tex_out, ts, self.device)?;
        Ok(Trellis2Result { mesh, pbr })
    }
}
