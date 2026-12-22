use crate::error::{Mesh3dError, Result};
use crate::ops::{linear_proj, load_st_req};
use image::{imageops::FilterType, RgbImage};
use safetensors::SafeTensors;
use synaptix_bundle::Bundle;
use synaptix_core::device::Device;
use synaptix_core::dtype::DType;
use synaptix_core::tensor::Tensor;
use synaptix_ops::{activation::silu, conv::conv2d, norm::layer_norm};

struct DinoV2Layer {
    norm1_w: Tensor,
    norm1_b: Tensor,
    q_w: Tensor,
    q_b: Tensor,
    k_w: Tensor,
    k_b: Tensor,
    v_w: Tensor,
    v_b: Tensor,
    o_w: Tensor,
    o_b: Tensor,
    ls1: Tensor,
    norm2_w: Tensor,
    norm2_b: Tensor,
    mlp_in_w: Tensor,
    mlp_in_b: Tensor,
    mlp_out_w: Tensor,
    mlp_out_b: Tensor,
    ls2: Tensor,
}

pub struct DinoV2Giant {
    cls_token: Tensor,
    patch_w: Tensor,
    patch_b: Tensor,
    pos_embed: Tensor,
    layers: Vec<DinoV2Layer>,
    final_norm_w: Tensor,
    final_norm_b: Tensor,
    num_heads: usize,
    hidden: usize,
    patch_size: usize,
    device: Device,
    dtype: DType,
}

impl DinoV2Giant {
    pub fn load_from_bundle(bundle: &Bundle, device: Device, dtype: DType) -> Result<Self> {
        let (slice, _) = bundle.tensors_slice_for("dinov2")?;
        let st = SafeTensors::deserialize(slice)
            .map_err(|e| Mesh3dError::Safetensors(e.to_string()))?;

        let cls_token = load_st_req(&st, "embeddings.cls_token", device, dtype)?;
        let patch_w = load_st_req(
            &st,
            "embeddings.patch_embeddings.projection.weight",
            device,
            dtype,
        )?;
        let patch_b = load_st_req(
            &st,
            "embeddings.patch_embeddings.projection.bias",
            device,
            dtype,
        )?;
        let pos_embed = load_st_req(&st, "embeddings.position_embeddings", device, DType::F32)?;
        let final_norm_w = load_st_req(&st, "layernorm.weight", device, dtype)?;
        let final_norm_b = load_st_req(&st, "layernorm.bias", device, dtype)?;

        let hidden = cls_token.dims()[2];
        let patch_size = patch_w.dims()[2];
        let num_heads = hidden / 64;

        let mut layers = Vec::with_capacity(40);
        for i in 0..40 {
            let p = format!("encoder.layer.{i}");
            if st.tensor(&format!("{p}.norm1.weight")).is_err() {
                break;
            }
            layers.push(DinoV2Layer {
                norm1_w: load_st_req(&st, &format!("{p}.norm1.weight"), device, dtype)?,
                norm1_b: load_st_req(&st, &format!("{p}.norm1.bias"), device, dtype)?,
                q_w: load_st_req(&st, &format!("{p}.attention.attention.query.weight"), device, dtype)?,
                q_b: load_st_req(&st, &format!("{p}.attention.attention.query.bias"), device, dtype)?,
                k_w: load_st_req(&st, &format!("{p}.attention.attention.key.weight"), device, dtype)?,
                k_b: load_st_req(&st, &format!("{p}.attention.attention.key.bias"), device, dtype)?,
                v_w: load_st_req(&st, &format!("{p}.attention.attention.value.weight"), device, dtype)?,
                v_b: load_st_req(&st, &format!("{p}.attention.attention.value.bias"), device, dtype)?,
                o_w: load_st_req(&st, &format!("{p}.attention.output.dense.weight"), device, dtype)?,
                o_b: load_st_req(&st, &format!("{p}.attention.output.dense.bias"), device, dtype)?,
                ls1: load_st_req(&st, &format!("{p}.layer_scale1.lambda1"), device, dtype)?,
                norm2_w: load_st_req(&st, &format!("{p}.norm2.weight"), device, dtype)?,
                norm2_b: load_st_req(&st, &format!("{p}.norm2.bias"), device, dtype)?,
                mlp_in_w: load_st_req(&st, &format!("{p}.mlp.weights_in.weight"), device, dtype)?,
                mlp_in_b: load_st_req(&st, &format!("{p}.mlp.weights_in.bias"), device, dtype)?,
                mlp_out_w: load_st_req(&st, &format!("{p}.mlp.weights_out.weight"), device, dtype)?,
                mlp_out_b: load_st_req(&st, &format!("{p}.mlp.weights_out.bias"), device, dtype)?,
                ls2: load_st_req(&st, &format!("{p}.layer_scale2.lambda1"), device, dtype)?,
            });
        }

        Ok(Self {
            cls_token,
            patch_w,
            patch_b,
            pos_embed,
            layers,
            final_norm_w,
            final_norm_b,
            num_heads,
            hidden,
            patch_size,
            device,
            dtype,
        })
    }

    fn interpolate_pos_embed(&self, gh: usize, gw: usize) -> Result<Tensor> {
        let pe_cpu = self
            .pos_embed
            .to_device(Device::Cpu)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let d = self.hidden;
        let total = pe_cpu.len() / d;
        let src_g = ((total - 1) as f64).sqrt().round() as usize;
        if src_g == gh && src_g == gw {
            return Ok(self.pos_embed.to_dtype(self.dtype)?);
        }
        let mut out = vec![0.0f32; (1 + gh * gw) * d];
        out[..d].copy_from_slice(&pe_cpu[..d]);

        let patch_base = d;
        for y in 0..gh {
            let fy = (y as f32 + 0.5) * (src_g as f32) / (gh as f32) - 0.5;
            let y0 = (fy.floor() as isize).clamp(0, (src_g - 1) as isize) as usize;
            let y1 = (y0 + 1).min(src_g - 1);
            let wy = (fy - y0 as f32).clamp(0.0, 1.0);
            for x in 0..gw {
                let fx = (x as f32 + 0.5) * (src_g as f32) / (gw as f32) - 0.5;
                let x0 = (fx.floor() as isize).clamp(0, (src_g - 1) as isize) as usize;
                let x1 = (x0 + 1).min(src_g - 1);
                let wx = (fx - x0 as f32).clamp(0.0, 1.0);

                let i00 = patch_base + (y0 * src_g + x0) * d;
                let i01 = patch_base + (y0 * src_g + x1) * d;
                let i10 = patch_base + (y1 * src_g + x0) * d;
                let i11 = patch_base + (y1 * src_g + x1) * d;
                let dst = d + (y * gw + x) * d;

                let w00 = (1.0 - wy) * (1.0 - wx);
                let w01 = (1.0 - wy) * wx;
                let w10 = wy * (1.0 - wx);
                let w11 = wy * wx;
                for c in 0..d {
                    out[dst + c] = pe_cpu[i00 + c] * w00
                        + pe_cpu[i01 + c] * w01
                        + pe_cpu[i10 + c] * w10
                        + pe_cpu[i11 + c] * w11;
                }
            }
        }
        Ok(Tensor::from_slice(&out, [1, 1 + gh * gw, d], self.device)?.to_dtype(self.dtype)?)
    }

    pub fn encode(&self, image: &RgbImage) -> Result<Tensor> {
        let resized = image::imageops::resize(image, 256, 256, FilterType::CatmullRom);
        let cropped = image::imageops::crop_imm(&resized, 16, 16, 224, 224).to_image();

        let mean = [0.485f32, 0.456, 0.406];
        let std = [0.229f32, 0.224, 0.225];
        let sz = 224usize;
        let mut chw = vec![0.0f32; 3 * sz * sz];
        for y in 0..sz {
            for x in 0..sz {
                let p = cropped.get_pixel(x as u32, y as u32);
                for c in 0..3 {
                    chw[c * sz * sz + y * sz + x] = (p[c] as f32 / 255.0 - mean[c]) / std[c];
                }
            }
        }
        let img_t = Tensor::from_slice(&chw, [1, 3, sz, sz], self.device)?.to_dtype(self.dtype)?;
        let patches = conv2d(
            &img_t,
            &self.patch_w,
            Some(&self.patch_b),
            (self.patch_size, self.patch_size),
            (0, 0),
            (1, 1),
        )?;
        let gh = patches.dims()[2];
        let gw = patches.dims()[3];
        let patches = patches
            .reshape([1, self.hidden, gh * gw])?
            .transpose(1, 2)?
            .contiguous()?;
        let pos = self.interpolate_pos_embed(gh, gw)?;
        let mut x = Tensor::cat(&[&self.cls_token, &patches], 1)?.add(&pos)?;

        let seq = x.dims()[1];
        let nh = self.num_heads;
        let hd = self.hidden / nh;
        let scale = (hd as f32).powf(-0.5);

        for blk in &self.layers {
            let h = layer_norm(&x, Some(&blk.norm1_w), Some(&blk.norm1_b), 1e-6)?;
            let q = linear_proj(&h, &blk.q_w, Some(&blk.q_b))?
                .reshape([1, seq, nh, hd])?
                .transpose(1, 2)?
                .contiguous()?;
            let k = linear_proj(&h, &blk.k_w, Some(&blk.k_b))?
                .reshape([1, seq, nh, hd])?
                .transpose(1, 2)?
                .contiguous()?;
            let v = linear_proj(&h, &blk.v_w, Some(&blk.v_b))?
                .reshape([1, seq, nh, hd])?
                .transpose(1, 2)?
                .contiguous()?;

            let out = q
                .flash_attention(&k, &v, scale, false)?
                .transpose(1, 2)?
                .contiguous()?
                .reshape([1, seq, self.hidden])?;
            let out = linear_proj(&out, &blk.o_w, Some(&blk.o_b))?;
            let ls1 = blk.ls1.reshape([1, 1, self.hidden])?;
            x = x.add(&out.broadcast_mul(&ls1)?)?;

            let h2 = layer_norm(&x, Some(&blk.norm2_w), Some(&blk.norm2_b), 1e-6)?;
            let gate_up = linear_proj(&h2, &blk.mlp_in_w, Some(&blk.mlp_in_b))?;
            let half = gate_up.dims()[2] / 2;
            let x1 = gate_up.narrow(2, 0, half)?.contiguous()?;
            let x2 = gate_up.narrow(2, half, half)?.contiguous()?;
            let mlp = linear_proj(&silu(&x1)?.mul(&x2)?, &blk.mlp_out_w, Some(&blk.mlp_out_b))?;
            let ls2 = blk.ls2.reshape([1, 1, self.hidden])?;
            x = x.add(&mlp.broadcast_mul(&ls2)?)?;
        }

        Ok(layer_norm(&x, Some(&self.final_norm_w), Some(&self.final_norm_b), 1e-6)?)
    }
}
