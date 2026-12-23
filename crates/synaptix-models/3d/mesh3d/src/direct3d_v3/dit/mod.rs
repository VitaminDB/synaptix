use super::sparse::{pad_head_dim_for_fa4, windowed_flash_attn, SparseRope3D, WindowPartition};
use super::Direct3dV3Config;
use crate::error::{Mesh3dError, Result};
use crate::ops::{
    linear_proj as linear, linear_proj_res, load_st_opt, load_st_req as load_req,
    timestep_embed_sin_cos,
};
use safetensors::SafeTensors;
use synaptix_bundle::Bundle;
use synaptix_core::device::Device;
use synaptix_core::dtype::DType;
use synaptix_core::tensor::Tensor;
use synaptix_ops::{
    activation::{gelu_exact, silu},
    norm::{layer_norm, rms_norm},
};

struct VoxelDitBlock {
    skip_w: Option<Tensor>,
    skip_b: Option<Tensor>,
    skip_nw: Option<Tensor>,
    skip_nb: Option<Tensor>,
    norm1_w: Tensor,
    norm1_b: Tensor,
    a1_qkv: Tensor,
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
    a1_qkv: Tensor,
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
    mod1_w: Tensor,
    mod1_b: Tensor,
    mod2_w: Tensor,
    mod2_b: Tensor,
}

pub(crate) struct StageTransformer {
    pub(crate) cfg: Direct3dV3Config,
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

fn split_mod_weights(
    mod_w: &Tensor,
    mod_b: &Tensor,
    p3: usize,
    dh: usize,
    dev: Device,
) -> Result<(Tensor, Tensor, Tensor, Tensor)> {
    let mut idx1 = Vec::with_capacity(p3 * 2 * dh);
    let mut idx2 = Vec::with_capacity(p3 * 4 * dh);
    for p in 0..p3 {
        let base = (p * 6 * dh) as u32;
        for c in 0..(2 * dh) as u32 {
            idx1.push(base + c);
        }
        for c in (2 * dh) as u32..(6 * dh) as u32 {
            idx2.push(base + c);
        }
    }
    let i1 = Tensor::from_slice(&idx1, [idx1.len()], dev)?;
    let i2 = Tensor::from_slice(&idx2, [idx2.len()], dev)?;
    let m1_w = mod_w.embed_gather(&i1)?;
    let m2_w = mod_w.embed_gather(&i2)?;
    let b_col = mod_b.reshape([mod_b.numel(), 1])?;
    let m1_b = b_col.embed_gather(&i1)?.reshape([idx1.len()])?;
    let m2_b = b_col.embed_gather(&i2)?.reshape([idx2.len()])?;
    Ok((m1_w, m1_b, m2_w, m2_b))
}

fn split_window_self_attn(
    x: &Tensor,
    qkv_w: &Tensor,
    q_norm: &Tensor,
    k_norm: &Tensor,
    out_w: &Tensor,
    out_b: &Tensor,
    heads: usize,
    rope: &SparseRope3D,
    w0: &WindowPartition,
    w1: &WindowPartition,
) -> Result<Tensor> {
    let (n, dim) = (x.dims()[0], x.dims()[1]);
    let hd = dim / heads;
    let half_h = heads / 2;

    let qkv = linear(x, qkv_w, None)?;
    let q = qkv.narrow(1, 0, dim)?.contiguous()?.reshape([n, heads, hd])?;
    let k = qkv.narrow(1, dim, dim)?.contiguous()?.reshape([n, heads, hd])?;
    let v = qkv.narrow(1, dim * 2, dim)?.contiguous()?.reshape([n, heads, hd])?;
    drop(qkv);

    let q = rms_norm(&rope.apply(&q)?, q_norm, 1e-6)?;
    let k = rms_norm(&rope.apply(&k)?, k_norm, 1e-6)?;

    let q0 = q.narrow(1, 0, half_h)?.contiguous()?;
    let k0 = k.narrow(1, 0, half_h)?.contiguous()?;
    let v0 = v.narrow(1, 0, half_h)?.contiguous()?;
    let o0 = windowed_flash_attn(&q0, &k0, &v0, w0)?;
    drop(q0);
    drop(k0);
    drop(v0);

    let q1 = q.narrow(1, half_h, half_h)?.contiguous()?;
    let k1 = k.narrow(1, half_h, half_h)?.contiguous()?;
    let v1 = v.narrow(1, half_h, half_h)?.contiguous()?;
    drop(q);
    drop(k);
    drop(v);
    let o1 = windowed_flash_attn(&q1, &k1, &v1, w1)?;
    drop(q1);
    drop(k1);
    drop(v1);

    let o = Tensor::cat(&[&o0, &o1], 1)?.contiguous()?.reshape([n, dim])?;
    drop(o0);
    drop(o1);
    linear(&o, out_w, Some(out_b))
}

impl StageTransformer {
    pub(crate) fn load(bundle: &Bundle, stage_name: &str, dev: Device, dt: DType) -> Result<Self> {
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
            let a1_q = load_req(&st, &format!("{p}.attn1.to_q.weight"), dev, dt)?;
            let a1_k = load_req(&st, &format!("{p}.attn1.to_k.weight"), dev, dt)?;
            let a1_v = load_req(&st, &format!("{p}.attn1.to_v.weight"), dev, dt)?;
            let a1_qkv = Tensor::cat(&[&a1_q, &a1_k, &a1_v], 0)?.contiguous()?;
            blocks.push(VoxelDitBlock {
                skip_w: load_st_opt(&st, &format!("{p}.skip_linear.weight"), dev, dt)?,
                skip_b: load_st_opt(&st, &format!("{p}.skip_linear.bias"), dev, dt)?,
                skip_nw: load_st_opt(&st, &format!("{p}.skip_norm.weight"), dev, dt)?,
                skip_nb: load_st_opt(&st, &format!("{p}.skip_norm.bias"), dev, dt)?,
                norm1_w: load_req(&st, &format!("{p}.norm1.weight"), dev, dt)?,
                norm1_b: load_req(&st, &format!("{p}.norm1.bias"), dev, dt)?,
                a1_qkv,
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

        let p = cfg.denoiser.patch_size;
        let p3 = p * p * p;
        let dh = cfg.denoiser.decoder_hidden_size;
        let mut dec_blocks = Vec::with_capacity(cfg.denoiser.num_decoder_blocks);
        for i in 0..cfg.denoiser.num_decoder_blocks {
            let dp = format!("decoder.res_blocks.{i}");
            let a1_q = load_req(&st, &format!("{dp}.attn1.to_q.weight"), dev, dt)?;
            let a1_k = load_req(&st, &format!("{dp}.attn1.to_k.weight"), dev, dt)?;
            let a1_v = load_req(&st, &format!("{dp}.attn1.to_v.weight"), dev, dt)?;
            let a1_qkv = Tensor::cat(&[&a1_q, &a1_k, &a1_v], 0)?.contiguous()?;
            let mod_w = load_req(&st, &format!("{dp}.adaLN_modulation.1.weight"), dev, dt)?;
            let mod_b = load_req(&st, &format!("{dp}.adaLN_modulation.1.bias"), dev, dt)?;
            let (mod1_w, mod1_b, mod2_w, mod2_b) = split_mod_weights(&mod_w, &mod_b, p3, dh, dev)?;
            dec_blocks.push(VoxelDecoderBlock {
                compact_proj_w: load_req(&st, &format!("{dp}.compact_proj.weight"), dev, dt)?,
                compact_proj_b: load_req(&st, &format!("{dp}.compact_proj.bias"), dev, dt)?,
                compact_unproj_w: load_req(&st, &format!("{dp}.compact_unproj.weight"), dev, dt)?,
                compact_unproj_b: load_req(&st, &format!("{dp}.compact_unproj.bias"), dev, dt)?,
                norm1_w: load_req(&st, &format!("{dp}.norm1.weight"), dev, dt)?,
                norm1_b: load_req(&st, &format!("{dp}.norm1.bias"), dev, dt)?,
                a1_qkv,
                a1_q_norm: load_req(&st, &format!("{dp}.attn1.q_norm.weight"), dev, dt)?,
                a1_k_norm: load_req(&st, &format!("{dp}.attn1.k_norm.weight"), dev, dt)?,
                a1_out_w: load_req(&st, &format!("{dp}.attn1.out_proj.weight"), dev, dt)?,
                a1_out_b: load_req(&st, &format!("{dp}.attn1.out_proj.bias"), dev, dt)?,
                norm2_w: load_req(&st, &format!("{dp}.norm2.weight"), dev, dt)?,
                norm2_b: load_req(&st, &format!("{dp}.norm2.bias"), dev, dt)?,
                mlp_fc1_w: load_req(&st, &format!("{dp}.mlp.fc1.weight"), dev, dt)?,
                mlp_fc1_b: load_req(&st, &format!("{dp}.mlp.fc1.bias"), dev, dt)?,
                mlp_fc2_w: load_req(&st, &format!("{dp}.mlp.fc2.weight"), dev, dt)?,
                mlp_fc2_b: load_req(&st, &format!("{dp}.mlp.fc2.bias"), dev, dt)?,
                mod1_w,
                mod1_b,
                mod2_w,
                mod2_b,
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

    pub(crate) fn precompute_cross_kv(&self, cond: &Tensor) -> Result<Vec<(Tensor, Tensor)>> {
        let h_dim = self.cfg.denoiser.hidden_size;
        let heads = self.cfg.denoiser.num_heads;
        let hd = h_dim / heads;
        let c_seq = cond.dims()[1];
        let mut out = Vec::with_capacity(self.blocks.len());
        for blk in &self.blocks {
            let ck = rms_norm(
                &linear(cond, &blk.a2_k, None)?.reshape([1, c_seq, heads, hd])?,
                &blk.a2_k_norm,
                1e-6,
            )?;
            let cv = linear(cond, &blk.a2_v, None)?.reshape([1, c_seq, heads, hd])?;
            let (ckp, _) = pad_head_dim_for_fa4(&ck)?;
            let (cvp, _) = pad_head_dim_for_fa4(&cv)?;
            out.push((ckp, cvp));
        }
        Ok(out)
    }

    pub(crate) fn forward(
        &self,
        x_tokens: &Tensor,
        t_val: f32,
        cross_kv: &[(Tensor, Tensor)],
        rope: &SparseRope3D,
        w0: &WindowPartition,
        w1: &WindowPartition,
    ) -> Result<Tensor> {
        let dev = x_tokens.device();
        let dt = x_tokens.dtype();
        let h_dim = self.cfg.denoiser.hidden_size;
        let heads = self.cfg.denoiser.num_heads;
        let hd = h_dim / heads;
        let scale = (hd as f32).sqrt().recip();
        let seq = x_tokens.dims()[0];
        let p3 = x_tokens.dims()[1];

        let te = timestep_embed_sin_cos(t_val * self.cfg.denoiser.time_factor, h_dim, dev, dt)?;
        let te = gelu_exact(&linear(&te, &self.t_fc1_w, Some(&self.t_fc1_b))?)?;
        let te = linear(&te, &self.t_fc2_w, Some(&self.t_fc2_b))?;
        let te_act = silu(&te)?;

        let mut s = linear(x_tokens, &self.x_emb_w, Some(&self.x_emb_b))?;
        let half_depth = self.blocks.len() / 2;
        let mut skips: Vec<Tensor> = Vec::with_capacity(half_depth);

        for (li, blk) in self.blocks.iter().enumerate() {
            if li > half_depth {
                if let (Some(sw), Some(sk)) = (&blk.skip_w, skips.pop()) {
                    let cat = Tensor::cat(&[&sk, &s], 1)?;
                    let proj = linear(&cat, sw, blk.skip_b.as_ref())?;
                    s = layer_norm(&proj, blk.skip_nw.as_ref(), blk.skip_nb.as_ref(), 1e-6)?;
                }
            }

            let m = linear(&te_act, &blk.mod_w, Some(&blk.mod_b))?;
            let sh_msa = m.narrow(1, 0, h_dim)?.contiguous()?;
            let sc_msa = m.narrow(1, h_dim, h_dim)?.contiguous()?;
            let gt_msa = m.narrow(1, h_dim * 2, h_dim)?.contiguous()?;
            let sh_mlp = m.narrow(1, h_dim * 3, h_dim)?.contiguous()?;
            let sc_mlp = m.narrow(1, h_dim * 4, h_dim)?.contiguous()?;
            let gt_mlp = m.narrow(1, h_dim * 5, h_dim)?.contiguous()?;

            let h1 = layer_norm(&s, Some(&blk.norm1_w), Some(&blk.norm1_b), 1e-6)?
                .broadcast_mul(&sc_msa.add_scalar(1.0)?)?
                .broadcast_add(&sh_msa)?;
            let sa = split_window_self_attn(
                &h1,
                &blk.a1_qkv,
                &blk.a1_q_norm,
                &blk.a1_k_norm,
                &blk.a1_out_w,
                &blk.a1_out_b,
                heads,
                rope,
                w0,
                w1,
            )?;
            s = s.add(&sa.broadcast_mul(&gt_msa)?)?;

            let h2 = layer_norm(&s, Some(&blk.norm2_w), Some(&blk.norm2_b), 1e-6)?;
            let cq = rms_norm(
                &linear(&h2, &blk.a2_q, None)?.reshape([1, seq, heads, hd])?,
                &blk.a2_q_norm,
                1e-6,
            )?;
            let (cqp, phd) = pad_head_dim_for_fa4(&cq)?;
            drop(cq);
            let (ckp, cvp) = &cross_kv[li];
            let ca = cqp.flash_attention_bshd(ckp, cvp, scale, false)?;
            drop(cqp);
            let ca = if phd != hd {
                ca.narrow(3, 0, hd)?.contiguous()?
            } else {
                ca
            };
            let ca = ca.reshape([seq, h_dim])?;
            s = linear_proj_res(&ca, &blk.a2_out_w, Some(&blk.a2_out_b), &s)?;

            let h3 = layer_norm(&s, Some(&blk.norm3_w), Some(&blk.norm3_b), 1e-6)?
                .broadcast_mul(&sc_mlp.add_scalar(1.0)?)?
                .broadcast_add(&sh_mlp)?;
            let mh = gelu_exact(&linear(&h3, &blk.mlp_fc1_w, Some(&blk.mlp_fc1_b))?)?;
            let mo = linear(&mh, &blk.mlp_fc2_w, Some(&blk.mlp_fc2_b))?.broadcast_mul(&gt_mlp)?;
            s = s.add(&mo)?;

            if li < half_depth {
                skips.push(s.clone());
            }
        }
        drop(skips);

        let dh = self.cfg.denoiser.decoder_hidden_size;
        let s_act = silu(&s)?;
        drop(s);
        let chunk_sz = 8_192usize;
        let mut vox_parts = Vec::with_capacity(seq.div_ceil(chunk_sz));
        let mut start = 0usize;
        while start < seq {
            let len = (seq - start).min(chunk_sz);
            let xc = x_tokens.narrow(0, start, len)?.contiguous()?.reshape([len * p3, 1])?;
            let vc = linear(&xc, &self.dec_in_w, Some(&self.dec_in_b))?.reshape([len, p3, dh])?;
            vox_parts.push(vc);
            start += len;
        }
        let vox_refs: Vec<&Tensor> = vox_parts.iter().collect();
        let mut vox = Tensor::cat(&vox_refs, 0)?;
        drop(vox_parts);

        for db in &self.dec_blocks {
            let mut comp_parts = Vec::with_capacity(seq.div_ceil(chunk_sz));
            let mut st = 0usize;
            while st < seq {
                let len = (seq - st).min(chunk_sz);
                let sc = s_act.narrow(0, st, len)?.contiguous()?;
                let vc = vox.narrow(0, st, len)?.contiguous()?;
                let m1 = linear(&sc, &db.mod1_w, Some(&db.mod1_b))?.reshape([len, p3, 2, dh])?;
                let sh1 = m1.narrow(2, 0, 1)?.contiguous()?.reshape([len, p3, dh])?;
                let sc1 = m1.narrow(2, 1, 1)?.contiguous()?.reshape([len, p3, dh])?;
                let vn1 = layer_norm(&vc, Some(&db.norm1_w), Some(&db.norm1_b), 1e-6)?
                    .mul(&sc1.add_scalar(1.0)?)?
                    .add(&sh1)?;
                let cc = linear(
                    &vn1.reshape([len, p3 * dh])?,
                    &db.compact_proj_w,
                    Some(&db.compact_proj_b),
                )?;
                comp_parts.push(cc);
                st += len;
            }
            let comp_refs: Vec<&Tensor> = comp_parts.iter().collect();
            let comp = Tensor::cat(&comp_refs, 0)?;
            drop(comp_parts);

            let att = split_window_self_attn(
                &comp,
                &db.a1_qkv,
                &db.a1_q_norm,
                &db.a1_k_norm,
                &db.a1_out_w,
                &db.a1_out_b,
                heads,
                rope,
                w0,
                w1,
            )?;
            drop(comp);

            let mut out_parts = Vec::with_capacity(seq.div_ceil(chunk_sz));
            let mut st = 0usize;
            while st < seq {
                let len = (seq - st).min(chunk_sz);
                let sc = s_act.narrow(0, st, len)?.contiguous()?;
                let vc = vox.narrow(0, st, len)?.contiguous()?;
                let ac = att.narrow(0, st, len)?.contiguous()?;
                let m2 = linear(&sc, &db.mod2_w, Some(&db.mod2_b))?.reshape([len, p3, 4, dh])?;
                let gt1 = m2.narrow(2, 0, 1)?.contiguous()?.reshape([len, p3, dh])?;
                let sh2 = m2.narrow(2, 1, 1)?.contiguous()?.reshape([len, p3, dh])?;
                let sc2 = m2.narrow(2, 2, 1)?.contiguous()?.reshape([len, p3, dh])?;
                let gt2 = m2.narrow(2, 3, 1)?.contiguous()?.reshape([len, p3, dh])?;
                let unp = linear(&ac, &db.compact_unproj_w, Some(&db.compact_unproj_b))?
                    .reshape([len, p3, dh])?;
                let res = vc.add(&unp.mul(&gt1)?)?;
                let vn2 = layer_norm(&res, Some(&db.norm2_w), Some(&db.norm2_b), 1e-6)?
                    .mul(&sc2.add_scalar(1.0)?)?
                    .add(&sh2)?;
                let vm = gelu_exact(&linear(
                    &vn2.reshape([len * p3, dh])?,
                    &db.mlp_fc1_w,
                    Some(&db.mlp_fc1_b),
                )?)?;
                let vo = linear(&vm, &db.mlp_fc2_w, Some(&db.mlp_fc2_b))?.reshape([len, p3, dh])?;
                out_parts.push(res.add(&vo.mul(&gt2)?)?);
                st += len;
            }
            let out_refs: Vec<&Tensor> = out_parts.iter().collect();
            vox = Tensor::cat(&out_refs, 0)?;
        }

        let mut final_parts = Vec::with_capacity(seq.div_ceil(chunk_sz));
        let mut st = 0usize;
        while st < seq {
            let len = (seq - st).min(chunk_sz);
            let vc = vox.narrow(0, st, len)?.contiguous()?;
            let vf = layer_norm(&vc, None, None, 1e-6)?.reshape([len * p3, dh])?;
            let oc = linear(&vf, &self.dec_out_w, Some(&self.dec_out_b))?
                .reshape([len, p3])?
                .clamp(-1.0, 1.0)?;
            final_parts.push(oc);
            st += len;
        }
        let f_refs: Vec<&Tensor> = final_parts.iter().collect();
        Ok(Tensor::cat(&f_refs, 0)?)
    }
}
