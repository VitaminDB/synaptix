pub mod attn;

use self::attn::{TransformerBlock2p5D, VoxelRopeLevel};
use crate::error::{Mesh3dError, Result};
use crate::ops::{linear_proj, load_st_opt, load_st_req};
use safetensors::SafeTensors;
use std::collections::HashMap;
use synaptix_bundle::Bundle;
use synaptix_core::device::Device;
use synaptix_core::dtype::DType;
use synaptix_core::tensor::Tensor;
use synaptix_ops::{
    activation::silu,
    conv::conv2d,
    norm::{group_norm, group_norm_silu, layer_norm},
};

struct Resnet2D {
    norm1_w: Tensor,
    norm1_b: Tensor,
    conv1_w: Tensor,
    conv1_b: Tensor,
    t_w: Tensor,
    t_b: Tensor,
    norm2_w: Tensor,
    norm2_b: Tensor,
    conv2_w: Tensor,
    conv2_b: Tensor,
    skip_w: Option<Tensor>,
    skip_b: Option<Tensor>,
}

impl Resnet2D {
    fn load(st: &SafeTensors<'_>, p: &str, dev: Device, dt: DType) -> Result<Self> {
        Ok(Self {
            norm1_w: load_st_req(st, &format!("{p}.norm1.weight"), dev, dt)?,
            norm1_b: load_st_req(st, &format!("{p}.norm1.bias"), dev, dt)?,
            conv1_w: load_st_req(st, &format!("{p}.conv1.weight"), dev, dt)?,
            conv1_b: load_st_req(st, &format!("{p}.conv1.bias"), dev, dt)?,
            t_w: load_st_req(st, &format!("{p}.time_emb_proj.weight"), dev, dt)?,
            t_b: load_st_req(st, &format!("{p}.time_emb_proj.bias"), dev, dt)?,
            norm2_w: load_st_req(st, &format!("{p}.norm2.weight"), dev, dt)?,
            norm2_b: load_st_req(st, &format!("{p}.norm2.bias"), dev, dt)?,
            conv2_w: load_st_req(st, &format!("{p}.conv2.weight"), dev, dt)?,
            conv2_b: load_st_req(st, &format!("{p}.conv2.bias"), dev, dt)?,
            skip_w: load_st_opt(st, &format!("{p}.conv_shortcut.weight"), dev, dt)?,
            skip_b: load_st_opt(st, &format!("{p}.conv_shortcut.bias"), dev, dt)?,
        })
    }

    fn forward(&self, x: &Tensor, temb: &Tensor) -> Result<Tensor> {
        let h = group_norm_silu(x, Some(&self.norm1_w), Some(&self.norm1_b), 32, 1e-5)?;
        let h = conv2d(&h, &self.conv1_w, Some(&self.conv1_b), (1, 1), (1, 1), (1, 1))?;
        let t = linear_proj(&silu(temb)?, &self.t_w, Some(&self.t_b))?;
        let (b, c) = (t.dims()[0], t.dims()[1]);
        let h = h.broadcast_add(&t.reshape([b, c, 1, 1])?)?;
        let h = group_norm_silu(&h, Some(&self.norm2_w), Some(&self.norm2_b), 32, 1e-5)?;
        let h = conv2d(&h, &self.conv2_w, Some(&self.conv2_b), (1, 1), (1, 1), (1, 1))?;
        let res = match &self.skip_w {
            Some(sw) => conv2d(x, sw, self.skip_b.as_ref(), (1, 1), (0, 0), (1, 1))?,
            None => x.clone(),
        };
        Ok(h.add(&res)?)
    }
}

struct SpatialTransformer2p5D {
    norm_w: Tensor,
    norm_b: Tensor,
    proj_in_w: Tensor,
    proj_in_b: Tensor,
    block: TransformerBlock2p5D,
    proj_out_w: Tensor,
    proj_out_b: Tensor,
}

impl SpatialTransformer2p5D {
    fn load(
        st: &SafeTensors<'_>,
        p: &str,
        layer_name: String,
        heads: usize,
        is_main: bool,
        dev: Device,
        dt: DType,
    ) -> Result<Self> {
        Ok(Self {
            norm_w: load_st_req(st, &format!("{p}.norm.weight"), dev, dt)?,
            norm_b: load_st_req(st, &format!("{p}.norm.bias"), dev, dt)?,
            proj_in_w: load_st_req(st, &format!("{p}.proj_in.weight"), dev, dt)?,
            proj_in_b: load_st_req(st, &format!("{p}.proj_in.bias"), dev, dt)?,
            block: TransformerBlock2p5D::load(
                st,
                &format!("{p}.transformer_blocks.0"),
                layer_name,
                heads,
                is_main,
                dev,
                dt,
            )?,
            proj_out_w: load_st_req(st, &format!("{p}.proj_out.weight"), dev, dt)?,
            proj_out_b: load_st_req(st, &format!("{p}.proj_out.bias"), dev, dt)?,
        })
    }

    fn forward_with<F>(&self, x: &Tensor, run_block: F) -> Result<Tensor>
    where
        F: FnOnce(&TransformerBlock2p5D, &Tensor) -> Result<Tensor>,
    {
        let d = x.dims();
        let (b, c, hh, ww) = (d[0], d[1], d[2], d[3]);
        let h = group_norm(x, Some(&self.norm_w), Some(&self.norm_b), 32, 1e-6)?;
        let h = h.reshape([b, c, hh * ww])?.transpose(1, 2)?.contiguous()?;
        let h = linear_proj(&h, &self.proj_in_w, Some(&self.proj_in_b))?;
        let h = run_block(&self.block, &h)?;
        let h = linear_proj(&h, &self.proj_out_w, Some(&self.proj_out_b))?;
        let h = h.transpose(1, 2)?.contiguous()?.reshape([b, c, hh, ww])?;
        Ok(h.add(x)?)
    }

    fn forward_ref(
        &self,
        x: &Tensor,
        enc: &Tensor,
        cond_cache: &mut HashMap<String, Tensor>,
    ) -> Result<Tensor> {
        self.forward_with(x, |blk, h| blk.forward_ref(h, enc, cond_cache))
    }

    fn forward_main(
        &self,
        x: &Tensor,
        enc: &Tensor,
        n_views: usize,
        ref_scale: f32,
        cond_cache: &HashMap<String, Tensor>,
        dino_proj: &Tensor,
        rope_table: &HashMap<usize, VoxelRopeLevel>,
    ) -> Result<Tensor> {
        self.forward_with(x, |blk, h| {
            blk.forward_main(h, enc, n_views, ref_scale, cond_cache, dino_proj, rope_table)
        })
    }
}

struct DownBlock {
    resnets: Vec<Resnet2D>,
    attentions: Vec<SpatialTransformer2p5D>,
    down_w: Option<Tensor>,
    down_b: Option<Tensor>,
}

struct UpBlock {
    resnets: Vec<Resnet2D>,
    attentions: Vec<SpatialTransformer2p5D>,
    up_w: Option<Tensor>,
    up_b: Option<Tensor>,
}

struct SubUNet {
    conv_in_w: Tensor,
    conv_in_b: Tensor,
    t_lin1_w: Tensor,
    t_lin1_b: Tensor,
    t_lin2_w: Tensor,
    t_lin2_b: Tensor,
    down_blocks: Vec<DownBlock>,
    mid_res0: Resnet2D,
    mid_attn: SpatialTransformer2p5D,
    mid_res1: Resnet2D,
    up_blocks: Vec<UpBlock>,
    norm_out_w: Tensor,
    norm_out_b: Tensor,
    conv_out_w: Tensor,
    conv_out_b: Tensor,
}

fn upsample_nearest_2x(x: &Tensor) -> Result<Tensor> {
    let d = x.dims();
    let (b, c, h, w) = (d[0], d[1], d[2], d[3]);
    Ok(x.reshape([b, c, h, 1, w, 1])?
        .broadcast_as([b, c, h, 2, w, 2])?
        .contiguous()?
        .reshape([b, c, h * 2, w * 2])?)
}

fn sinusoidal_t_embed(t: f32, dim: usize, dev: Device, dt: DType) -> Result<Tensor> {
    let half = dim / 2;
    let mut out = vec![0.0f32; dim];
    let log_max = 10000.0f32.ln();
    for i in 0..half {
        let freq = (-log_max * i as f32 / half as f32).exp();
        let ang = t * freq;
        out[i] = ang.cos();
        out[half + i] = ang.sin();
    }
    Ok(Tensor::from_slice(&out, [1, dim], dev)?.to_dtype(dt)?)
}

impl SubUNet {
    fn load(st: &SafeTensors<'_>, root: &str, is_main: bool, dev: Device, dt: DType) -> Result<Self> {
        let down_heads = [Some(5usize), Some(10), Some(20), None];
        let mut down_blocks = Vec::with_capacity(4);
        for (bi, &hd) in down_heads.iter().enumerate() {
            let bp = format!("{root}.down_blocks.{bi}");
            let resnets = vec![
                Resnet2D::load(st, &format!("{bp}.resnets.0"), dev, dt)?,
                Resnet2D::load(st, &format!("{bp}.resnets.1"), dev, dt)?,
            ];
            let attentions = if let Some(h) = hd {
                vec![
                    SpatialTransformer2p5D::load(
                        st,
                        &format!("{bp}.attentions.0"),
                        format!("down_{bi}_0_0"),
                        h,
                        is_main,
                        dev,
                        dt,
                    )?,
                    SpatialTransformer2p5D::load(
                        st,
                        &format!("{bp}.attentions.1"),
                        format!("down_{bi}_1_0"),
                        h,
                        is_main,
                        dev,
                        dt,
                    )?,
                ]
            } else {
                Vec::new()
            };
            let down_w = load_st_opt(st, &format!("{bp}.downsamplers.0.conv.weight"), dev, dt)?;
            let down_b = load_st_opt(st, &format!("{bp}.downsamplers.0.conv.bias"), dev, dt)?;
            down_blocks.push(DownBlock {
                resnets,
                attentions,
                down_w,
                down_b,
            });
        }

        let mp = format!("{root}.mid_block");
        let mid_res0 = Resnet2D::load(st, &format!("{mp}.resnets.0"), dev, dt)?;
        let mid_attn = SpatialTransformer2p5D::load(
            st,
            &format!("{mp}.attentions.0"),
            "mid_0_0".into(),
            20,
            is_main,
            dev,
            dt,
        )?;
        let mid_res1 = Resnet2D::load(st, &format!("{mp}.resnets.1"), dev, dt)?;

        let up_heads = [None, Some(20usize), Some(10), Some(5)];
        let mut up_blocks = Vec::with_capacity(4);
        for (bi, &hd) in up_heads.iter().enumerate() {
            let bp = format!("{root}.up_blocks.{bi}");
            let resnets = vec![
                Resnet2D::load(st, &format!("{bp}.resnets.0"), dev, dt)?,
                Resnet2D::load(st, &format!("{bp}.resnets.1"), dev, dt)?,
                Resnet2D::load(st, &format!("{bp}.resnets.2"), dev, dt)?,
            ];
            let attentions = if let Some(h) = hd {
                vec![
                    SpatialTransformer2p5D::load(
                        st,
                        &format!("{bp}.attentions.0"),
                        format!("up_{bi}_0_0"),
                        h,
                        is_main,
                        dev,
                        dt,
                    )?,
                    SpatialTransformer2p5D::load(
                        st,
                        &format!("{bp}.attentions.1"),
                        format!("up_{bi}_1_0"),
                        h,
                        is_main,
                        dev,
                        dt,
                    )?,
                    SpatialTransformer2p5D::load(
                        st,
                        &format!("{bp}.attentions.2"),
                        format!("up_{bi}_2_0"),
                        h,
                        is_main,
                        dev,
                        dt,
                    )?,
                ]
            } else {
                Vec::new()
            };
            let up_w = load_st_opt(st, &format!("{bp}.upsamplers.0.conv.weight"), dev, dt)?;
            let up_b = load_st_opt(st, &format!("{bp}.upsamplers.0.conv.bias"), dev, dt)?;
            up_blocks.push(UpBlock {
                resnets,
                attentions,
                up_w,
                up_b,
            });
        }

        Ok(Self {
            conv_in_w: load_st_req(st, &format!("{root}.conv_in.weight"), dev, dt)?,
            conv_in_b: load_st_req(st, &format!("{root}.conv_in.bias"), dev, dt)?,
            t_lin1_w: load_st_req(st, &format!("{root}.time_embedding.linear_1.weight"), dev, dt)?,
            t_lin1_b: load_st_req(st, &format!("{root}.time_embedding.linear_1.bias"), dev, dt)?,
            t_lin2_w: load_st_req(st, &format!("{root}.time_embedding.linear_2.weight"), dev, dt)?,
            t_lin2_b: load_st_req(st, &format!("{root}.time_embedding.linear_2.bias"), dev, dt)?,
            down_blocks,
            mid_res0,
            mid_attn,
            mid_res1,
            up_blocks,
            norm_out_w: load_st_req(st, &format!("{root}.conv_norm_out.weight"), dev, dt)?,
            norm_out_b: load_st_req(st, &format!("{root}.conv_norm_out.bias"), dev, dt)?,
            conv_out_w: load_st_req(st, &format!("{root}.conv_out.weight"), dev, dt)?,
            conv_out_b: load_st_req(st, &format!("{root}.conv_out.bias"), dev, dt)?,
        })
    }

    fn time_embed(&self, t: f32, batch: usize, dev: Device, dt: DType) -> Result<Tensor> {
        let sin_t = sinusoidal_t_embed(t, 320, dev, dt)?;
        let h = silu(&linear_proj(&sin_t, &self.t_lin1_w, Some(&self.t_lin1_b))?)?;
        let emb = linear_proj(&h, &self.t_lin2_w, Some(&self.t_lin2_b))?;
        Ok(emb.broadcast_as([batch, 1280])?.contiguous()?)
    }

    fn forward_ref(
        &self,
        ref_latent: &Tensor,
        enc_ref: &Tensor,
        cond_cache: &mut HashMap<String, Tensor>,
    ) -> Result<()> {
        let dev = ref_latent.device();
        let dt = ref_latent.dtype();
        let temb = self.time_embed(0.0, ref_latent.dims()[0], dev, dt)?;
        let mut h = conv2d(
            ref_latent,
            &self.conv_in_w,
            Some(&self.conv_in_b),
            (1, 1),
            (1, 1),
            (1, 1),
        )?;
        let mut skips = vec![h.clone()];

        for db in &self.down_blocks {
            for (ri, r) in db.resnets.iter().enumerate() {
                h = r.forward(&h, &temb)?;
                if let Some(a) = db.attentions.get(ri) {
                    h = a.forward_ref(&h, enc_ref, cond_cache)?;
                }
                skips.push(h.clone());
            }
            if let Some(dw) = &db.down_w {
                h = conv2d(&h, dw, db.down_b.as_ref(), (2, 2), (1, 1), (1, 1))?;
                skips.push(h.clone());
            }
        }

        h = self.mid_res0.forward(&h, &temb)?;
        h = self.mid_attn.forward_ref(&h, enc_ref, cond_cache)?;
        h = self.mid_res1.forward(&h, &temb)?;

        for ub in &self.up_blocks {
            for (ri, r) in ub.resnets.iter().enumerate() {
                let sk = skips.pop().unwrap();
                h = Tensor::cat(&[&h, &sk], 1)?;
                h = r.forward(&h, &temb)?;
                if let Some(a) = ub.attentions.get(ri) {
                    h = a.forward_ref(&h, enc_ref, cond_cache)?;
                }
            }
            if let Some(uw) = &ub.up_w {
                h = upsample_nearest_2x(&h)?;
                h = conv2d(&h, uw, ub.up_b.as_ref(), (1, 1), (1, 1), (1, 1))?;
            }
        }
        Ok(())
    }

    fn forward_main(
        &self,
        sample12: &Tensor,
        timestep: f32,
        enc: &Tensor,
        n_views: usize,
        ref_scale: f32,
        cond_cache: &HashMap<String, Tensor>,
        dino_proj: &Tensor,
        rope_table: &HashMap<usize, VoxelRopeLevel>,
    ) -> Result<Tensor> {
        let dev = sample12.device();
        let dt = sample12.dtype();
        let temb = self.time_embed(timestep, sample12.dims()[0], dev, dt)?;
        let mut h = conv2d(
            sample12,
            &self.conv_in_w,
            Some(&self.conv_in_b),
            (1, 1),
            (1, 1),
            (1, 1),
        )?;
        let mut skips = vec![h.clone()];

        for db in &self.down_blocks {
            for (ri, r) in db.resnets.iter().enumerate() {
                h = r.forward(&h, &temb)?;
                if let Some(a) = db.attentions.get(ri) {
                    h = a.forward_main(
                        &h, enc, n_views, ref_scale, cond_cache, dino_proj, rope_table,
                    )?;
                }
                skips.push(h.clone());
            }
            if let Some(dw) = &db.down_w {
                h = conv2d(&h, dw, db.down_b.as_ref(), (2, 2), (1, 1), (1, 1))?;
                skips.push(h.clone());
            }
        }

        h = self.mid_res0.forward(&h, &temb)?;
        h = self.mid_attn.forward_main(
            &h, enc, n_views, ref_scale, cond_cache, dino_proj, rope_table,
        )?;
        h = self.mid_res1.forward(&h, &temb)?;

        for ub in &self.up_blocks {
            for (ri, r) in ub.resnets.iter().enumerate() {
                let sk = skips.pop().unwrap();
                h = Tensor::cat(&[&h, &sk], 1)?;
                h = r.forward(&h, &temb)?;
                if let Some(a) = ub.attentions.get(ri) {
                    h = a.forward_main(
                        &h, enc, n_views, ref_scale, cond_cache, dino_proj, rope_table,
                    )?;
                }
            }
            if let Some(uw) = &ub.up_w {
                h = upsample_nearest_2x(&h)?;
                h = conv2d(&h, uw, ub.up_b.as_ref(), (1, 1), (1, 1), (1, 1))?;
            }
        }

        let h = group_norm_silu(&h, Some(&self.norm_out_w), Some(&self.norm_out_b), 32, 1e-5)?;
        Ok(conv2d(
            &h,
            &self.conv_out_w,
            Some(&self.conv_out_b),
            (1, 1),
            (1, 1),
            (1, 1),
        )?)
    }
}

pub struct UNet2p5D {
    main: SubUNet,
    dual: SubUNet,
    text_albedo: Tensor,
    text_mr: Tensor,
    text_ref: Tensor,
    dino_proj_w: Tensor,
    dino_proj_b: Tensor,
    dino_norm_w: Tensor,
    dino_norm_b: Tensor,
}

impl UNet2p5D {
    pub fn load_from_bundle(bundle: &Bundle, dev: Device, dt: DType) -> Result<Self> {
        let (slice, _) = bundle.tensors_slice_for("unet")?;
        let st = SafeTensors::deserialize(slice)
            .map_err(|e| Mesh3dError::Safetensors(e.to_string()))?;

        let main = SubUNet::load(&st, "unet", true, dev, dt)?;
        let dual = SubUNet::load(&st, "unet_dual", false, dev, dt)?;
        let text_albedo = load_st_req(&st, "unet.learned_text_clip_albedo", dev, dt)?;
        let text_mr = load_st_req(&st, "unet.learned_text_clip_mr", dev, dt)?;
        let text_ref = load_st_req(&st, "unet.learned_text_clip_ref", dev, dt)?;
        let dino_proj_w = load_st_req(&st, "unet.image_proj_model_dino.proj.weight", dev, dt)?;
        let dino_proj_b = load_st_req(&st, "unet.image_proj_model_dino.proj.bias", dev, dt)?;
        let dino_norm_w = load_st_req(&st, "unet.image_proj_model_dino.norm.weight", dev, dt)?;
        let dino_norm_b = load_st_req(&st, "unet.image_proj_model_dino.norm.bias", dev, dt)?;

        Ok(Self {
            main,
            dual,
            text_albedo,
            text_mr,
            text_ref,
            dino_proj_w,
            dino_proj_b,
            dino_norm_w,
            dino_norm_b,
        })
    }

    pub fn project_dino(&self, dino_feats: &Tensor) -> Result<Tensor> {
        let n_tok = dino_feats.dims()[1];
        let p = linear_proj(dino_feats, &self.dino_proj_w, Some(&self.dino_proj_b))?;
        let p = p.reshape([1, n_tok * 4, 1024])?;
        Ok(layer_norm(&p, Some(&self.dino_norm_w), Some(&self.dino_norm_b), 1e-5)?)
    }

    pub fn extract_ref_features(&self, ref_latent: &Tensor) -> Result<HashMap<String, Tensor>> {
        let mut cache = HashMap::new();
        let enc_ref = self.text_ref.reshape([1, 77, 1024])?;
        self.dual.forward_ref(ref_latent, &enc_ref, &mut cache)?;
        Ok(cache)
    }

    pub fn shading_embeds(&self, n_views: usize) -> Result<Tensor> {
        let alb = self
            .text_albedo
            .reshape([1, 77, 1024])?
            .broadcast_as([n_views, 77, 1024])?
            .contiguous()?;
        let mr = self
            .text_mr
            .reshape([1, 77, 1024])?
            .broadcast_as([n_views, 77, 1024])?
            .contiguous()?;
        Ok(Tensor::cat(&[&alb, &mr], 0)?)
    }

    pub fn predict_velocity(
        &self,
        latents: &Tensor,
        embeds_normal: &Tensor,
        embeds_position: &Tensor,
        timestep: f32,
        shading_embeds: &Tensor,
        n_views: usize,
        ref_scale: f32,
        cond_cache: &HashMap<String, Tensor>,
        dino_proj: &Tensor,
        rope_table: &HashMap<usize, VoxelRopeLevel>,
    ) -> Result<Tensor> {
        let n_rep = Tensor::cat(&[embeds_normal, embeds_normal], 0)?;
        let p_rep = Tensor::cat(&[embeds_position, embeds_position], 0)?;
        let sample12 = Tensor::cat(&[latents, &n_rep, &p_rep], 1)?;
        self.main.forward_main(
            &sample12,
            timestep,
            shading_embeds,
            n_views,
            ref_scale,
            cond_cache,
            dino_proj,
            rope_table,
        )
    }
}
