use crate::error::{Mesh3dError, Result};
use crate::mesh::Mesh3dData;
use crate::ops::{linear_proj as linear, load_st_opt, load_st_req as load_req};
use safetensors::SafeTensors;
use std::collections::{HashMap, HashSet};
use synaptix_bundle::Bundle;
use synaptix_core::device::Device;
use synaptix_core::dtype::DType;
use synaptix_core::tensor::Tensor;
use synaptix_ops::{activation::gelu_exact, norm::layer_norm};

struct VaeResBlock {
    ln1_w: Tensor,
    ln1_b: Tensor,
    qkv_w: Tensor,
    qkv_b: Option<Tensor>,
    q_norm_w: Option<Tensor>,
    q_norm_b: Option<Tensor>,
    k_norm_w: Option<Tensor>,
    k_norm_b: Option<Tensor>,
    proj_w: Tensor,
    proj_b: Tensor,
    ln2_w: Tensor,
    ln2_b: Tensor,
    fc_w: Tensor,
    fc_b: Tensor,
    mlp_proj_w: Tensor,
    mlp_proj_b: Tensor,
}

struct GeoCrossBlock {
    ln1_w: Tensor,
    ln1_b: Tensor,
    ln2_w: Tensor,
    ln2_b: Tensor,
    ln3_w: Tensor,
    ln3_b: Tensor,
    q_w: Tensor,
    q_b: Option<Tensor>,
    kv_w: Tensor,
    kv_b: Option<Tensor>,
    q_norm_w: Option<Tensor>,
    q_norm_b: Option<Tensor>,
    k_norm_w: Option<Tensor>,
    k_norm_b: Option<Tensor>,
    proj_w: Tensor,
    proj_b: Tensor,
    fc_w: Tensor,
    fc_b: Tensor,
    mlp_proj_w: Tensor,
    mlp_proj_b: Tensor,
}

pub struct ShapeVaeDecoder {
    post_kl_w: Tensor,
    post_kl_b: Tensor,
    blocks: Vec<VaeResBlock>,
    query_proj_w: Tensor,
    query_proj_b: Tensor,
    cross: GeoCrossBlock,
    ln_post_w: Option<Tensor>,
    ln_post_b: Option<Tensor>,
    out_proj_w: Tensor,
    out_proj_b: Tensor,
    width: usize,
    heads: usize,
    num_freqs: usize,
    include_pi: bool,
    pub scale_factor: f32,
    device: Device,
    dtype: DType,
}

impl ShapeVaeDecoder {
    pub fn load_from_bundle(bundle: &Bundle, device: Device, dtype: DType) -> Result<Self> {
        let (slice, _) = bundle.tensors_slice_for("vae")?;
        let st = SafeTensors::deserialize(slice)
            .map_err(|e| Mesh3dError::Safetensors(e.to_string()))?;

        let is_vecshape = st.tensor("x_embedder.weight").is_ok();
        let (post_kl_w, post_kl_b) = if is_vecshape {
            (
                load_req(&st, "x_embedder.weight", device, dtype)?,
                load_req(&st, "x_embedder.bias", device, dtype)?,
            )
        } else {
            (
                load_req(&st, "post_kl.weight", device, dtype)?,
                load_req(&st, "post_kl.bias", device, dtype)?,
            )
        };
        let width = post_kl_w.dims()[0];

        let mut blocks = Vec::with_capacity(20);
        for i in 0..32 {
            if is_vecshape {
                let p = format!("transformer.{i}");
                if st.tensor(&format!("{p}.attention_norm.weight")).is_err() {
                    break;
                }
                blocks.push(VaeResBlock {
                    ln1_w: load_req(&st, &format!("{p}.attention_norm.weight"), device, dtype)?,
                    ln1_b: load_req(&st, &format!("{p}.attention_norm.bias"), device, dtype)?,
                    qkv_w: load_req(&st, &format!("{p}.packed.weight"), device, dtype)?,
                    qkv_b: load_st_opt(&st, &format!("{p}.packed.bias"), device, dtype)?,
                    q_norm_w: load_st_opt(&st, &format!("{p}.query_norm.weight"), device, dtype)?,
                    q_norm_b: load_st_opt(&st, &format!("{p}.query_norm.bias"), device, dtype)?,
                    k_norm_w: load_st_opt(&st, &format!("{p}.key_norm.weight"), device, dtype)?,
                    k_norm_b: load_st_opt(&st, &format!("{p}.key_norm.bias"), device, dtype)?,
                    proj_w: load_req(&st, &format!("{p}.output.weight"), device, dtype)?,
                    proj_b: load_req(&st, &format!("{p}.output.bias"), device, dtype)?,
                    ln2_w: load_req(&st, &format!("{p}.ff_norm.weight"), device, dtype)?,
                    ln2_b: load_req(&st, &format!("{p}.ff_norm.bias"), device, dtype)?,
                    fc_w: load_req(&st, &format!("{p}.ff.0.weight"), device, dtype)?,
                    fc_b: load_req(&st, &format!("{p}.ff.0.bias"), device, dtype)?,
                    mlp_proj_w: load_req(&st, &format!("{p}.ff.2.weight"), device, dtype)?,
                    mlp_proj_b: load_req(&st, &format!("{p}.ff.2.bias"), device, dtype)?,
                });
            } else {
                let p = format!("transformer.resblocks.{i}");
                if st.tensor(&format!("{p}.ln_1.weight")).is_err() {
                    break;
                }
                blocks.push(VaeResBlock {
                    ln1_w: load_req(&st, &format!("{p}.ln_1.weight"), device, dtype)?,
                    ln1_b: load_req(&st, &format!("{p}.ln_1.bias"), device, dtype)?,
                    qkv_w: load_req(&st, &format!("{p}.attn.c_qkv.weight"), device, dtype)?,
                    qkv_b: load_st_opt(&st, &format!("{p}.attn.c_qkv.bias"), device, dtype)?,
                    q_norm_w: load_st_opt(&st, &format!("{p}.attn.attention.q_norm.weight"), device, dtype)?,
                    q_norm_b: load_st_opt(&st, &format!("{p}.attn.attention.q_norm.bias"), device, dtype)?,
                    k_norm_w: load_st_opt(&st, &format!("{p}.attn.attention.k_norm.weight"), device, dtype)?,
                    k_norm_b: load_st_opt(&st, &format!("{p}.attn.attention.k_norm.bias"), device, dtype)?,
                    proj_w: load_req(&st, &format!("{p}.attn.c_proj.weight"), device, dtype)?,
                    proj_b: load_req(&st, &format!("{p}.attn.c_proj.bias"), device, dtype)?,
                    ln2_w: load_req(&st, &format!("{p}.ln_2.weight"), device, dtype)?,
                    ln2_b: load_req(&st, &format!("{p}.ln_2.bias"), device, dtype)?,
                    fc_w: load_req(&st, &format!("{p}.mlp.c_fc.weight"), device, dtype)?,
                    fc_b: load_req(&st, &format!("{p}.mlp.c_fc.bias"), device, dtype)?,
                    mlp_proj_w: load_req(&st, &format!("{p}.mlp.c_proj.weight"), device, dtype)?,
                    mlp_proj_b: load_req(&st, &format!("{p}.mlp.c_proj.bias"), device, dtype)?,
                });
            }
        }

        let head_dim = blocks
            .first()
            .and_then(|b| b.q_norm_w.as_ref().map(|t| t.dims()[0]))
            .unwrap_or(64)
            .max(1);
        let heads = (width / head_dim).max(1);

        let (query_proj_w, query_proj_b, cross, ln_post_w, ln_post_b, out_proj_w, out_proj_b) =
            if is_vecshape {
                let fp = "field";
                (
                    load_req(&st, &format!("{fp}.coordinate_input.weight"), device, dtype)?,
                    load_req(&st, &format!("{fp}.coordinate_input.bias"), device, dtype)?,
                    GeoCrossBlock {
                        ln1_w: load_req(&st, &format!("{fp}.coordinate_norm.weight"), device, dtype)?,
                        ln1_b: load_req(&st, &format!("{fp}.coordinate_norm.bias"), device, dtype)?,
                        ln2_w: load_req(&st, &format!("{fp}.norm0.weight"), device, dtype)?,
                        ln2_b: load_req(&st, &format!("{fp}.norm0.bias"), device, dtype)?,
                        ln3_w: load_req(&st, &format!("{fp}.norm1.weight"), device, dtype)?,
                        ln3_b: load_req(&st, &format!("{fp}.norm1.bias"), device, dtype)?,
                        q_w: load_req(&st, &format!("{fp}.query.weight"), device, dtype)?,
                        q_b: load_st_opt(&st, &format!("{fp}.query.bias"), device, dtype)?,
                        kv_w: load_req(&st, &format!("{fp}.key_value.weight"), device, dtype)?,
                        kv_b: load_st_opt(&st, &format!("{fp}.key_value.bias"), device, dtype)?,
                        q_norm_w: load_st_opt(&st, &format!("{fp}.query_norm.weight"), device, dtype)?,
                        q_norm_b: load_st_opt(&st, &format!("{fp}.query_norm.bias"), device, dtype)?,
                        k_norm_w: load_st_opt(&st, &format!("{fp}.key_norm.weight"), device, dtype)?,
                        k_norm_b: load_st_opt(&st, &format!("{fp}.key_norm.bias"), device, dtype)?,
                        proj_w: load_req(&st, &format!("{fp}.output.weight"), device, dtype)?,
                        proj_b: load_req(&st, &format!("{fp}.output.bias"), device, dtype)?,
                        fc_w: load_req(&st, &format!("{fp}.ff.0.weight"), device, dtype)?,
                        fc_b: load_req(&st, &format!("{fp}.ff.0.bias"), device, dtype)?,
                        mlp_proj_w: load_req(&st, &format!("{fp}.ff.2.weight"), device, dtype)?,
                        mlp_proj_b: load_req(&st, &format!("{fp}.ff.2.bias"), device, dtype)?,
                    },
                    load_st_opt(&st, &format!("{fp}.outlayer.0.weight"), device, dtype)?,
                    load_st_opt(&st, &format!("{fp}.outlayer.0.bias"), device, dtype)?,
                    load_req(&st, &format!("{fp}.outlayer.1.weight"), device, dtype)?,
                    load_req(&st, &format!("{fp}.outlayer.1.bias"), device, dtype)?,
                )
            } else {
                let cp = "geo_decoder.cross_attn_decoder";
                (
                    load_req(&st, "geo_decoder.query_proj.weight", device, dtype)?,
                    load_req(&st, "geo_decoder.query_proj.bias", device, dtype)?,
                    GeoCrossBlock {
                        ln1_w: load_req(&st, &format!("{cp}.ln_1.weight"), device, dtype)?,
                        ln1_b: load_req(&st, &format!("{cp}.ln_1.bias"), device, dtype)?,
                        ln2_w: load_req(&st, &format!("{cp}.ln_2.weight"), device, dtype)?,
                        ln2_b: load_req(&st, &format!("{cp}.ln_2.bias"), device, dtype)?,
                        ln3_w: load_req(&st, &format!("{cp}.ln_3.weight"), device, dtype)?,
                        ln3_b: load_req(&st, &format!("{cp}.ln_3.bias"), device, dtype)?,
                        q_w: load_req(&st, &format!("{cp}.attn.c_q.weight"), device, dtype)?,
                        q_b: load_st_opt(&st, &format!("{cp}.attn.c_q.bias"), device, dtype)?,
                        kv_w: load_req(&st, &format!("{cp}.attn.c_kv.weight"), device, dtype)?,
                        kv_b: load_st_opt(&st, &format!("{cp}.attn.c_kv.bias"), device, dtype)?,
                        q_norm_w: load_st_opt(&st, &format!("{cp}.attn.attention.q_norm.weight"), device, dtype)?,
                        q_norm_b: load_st_opt(&st, &format!("{cp}.attn.attention.q_norm.bias"), device, dtype)?,
                        k_norm_w: load_st_opt(&st, &format!("{cp}.attn.attention.k_norm.weight"), device, dtype)?,
                        k_norm_b: load_st_opt(&st, &format!("{cp}.attn.attention.k_norm.bias"), device, dtype)?,
                        proj_w: load_req(&st, &format!("{cp}.attn.c_proj.weight"), device, dtype)?,
                        proj_b: load_req(&st, &format!("{cp}.attn.c_proj.bias"), device, dtype)?,
                        fc_w: load_req(&st, &format!("{cp}.mlp.c_fc.weight"), device, dtype)?,
                        fc_b: load_req(&st, &format!("{cp}.mlp.c_fc.bias"), device, dtype)?,
                        mlp_proj_w: load_req(&st, &format!("{cp}.mlp.c_proj.weight"), device, dtype)?,
                        mlp_proj_b: load_req(&st, &format!("{cp}.mlp.c_proj.bias"), device, dtype)?,
                    },
                    load_st_opt(&st, "geo_decoder.ln_post.weight", device, dtype)?,
                    load_st_opt(&st, "geo_decoder.ln_post.bias", device, dtype)?,
                    load_req(&st, "geo_decoder.output_proj.weight", device, dtype)?,
                    load_req(&st, "geo_decoder.output_proj.bias", device, dtype)?,
                )
            };

        let q_in_dim = query_proj_w.dims()[1];
        let num_freqs = (q_in_dim / 3 - 1) / 2;
        let scale_factor = if is_vecshape {
            bundle
                .read_file("vae/config.json")
                .ok()
                .and_then(|bytes| serde_json::from_slice::<serde_json::Value>(&bytes).ok())
                .and_then(|v| v.get("latent_scale").and_then(|s| s.as_f64()))
                .map(|s| s as f32)
                .unwrap_or(0.76)
        } else {
            1.0039506
        };

        Ok(Self {
            post_kl_w,
            post_kl_b,
            blocks,
            query_proj_w,
            query_proj_b,
            cross,
            ln_post_w,
            ln_post_b,
            out_proj_w,
            out_proj_b,
            width,
            heads,
            num_freqs,
            include_pi: false,
            scale_factor,
            device,
            dtype,
        })
    }

    pub fn decode_latents(&self, latents: &Tensor) -> Result<Tensor> {
        let mut x = linear(&latents.mul_scalar(1.0 / self.scale_factor)?, &self.post_kl_w, Some(&self.post_kl_b))?;
        let n = x.dims()[1];
        let nh = self.heads;
        let hd = self.width / nh;
        let scale = (hd as f32).powf(-0.5);

        for blk in &self.blocks {
            let h1 = layer_norm(&x, Some(&blk.ln1_w), Some(&blk.ln1_b), 1e-6)?;
            let qkv = linear(&h1, &blk.qkv_w, blk.qkv_b.as_ref())?.reshape([1, n, nh, 3 * hd])?;
            let mut q = qkv.narrow(3, 0, hd)?.contiguous()?;
            let mut k = qkv.narrow(3, hd, hd)?.contiguous()?;
            let v = qkv.narrow(3, 2 * hd, hd)?.contiguous()?.transpose(1, 2)?.contiguous()?;
            if let (Some(qw), Some(qb)) = (&blk.q_norm_w, &blk.q_norm_b) {
                q = layer_norm(&q, Some(qw), Some(qb), 1e-6)?;
            }
            if let (Some(kw), Some(kb)) = (&blk.k_norm_w, &blk.k_norm_b) {
                k = layer_norm(&k, Some(kw), Some(kb), 1e-6)?;
            }
            let q = q.transpose(1, 2)?.contiguous()?;
            let k = k.transpose(1, 2)?.contiguous()?;
            let attn = q
                .flash_attention(&k, &v, scale, false)?
                .transpose(1, 2)?
                .contiguous()?
                .reshape([1, n, self.width])?;
            x = x.add(&linear(&attn, &blk.proj_w, Some(&blk.proj_b))?)?;

            let h2 = layer_norm(&x, Some(&blk.ln2_w), Some(&blk.ln2_b), 1e-6)?;
            let mh = gelu_exact(&linear(&h2, &blk.fc_w, Some(&blk.fc_b))?)?;
            x = x.add(&linear(&mh, &blk.mlp_proj_w, Some(&blk.mlp_proj_b))?)?;
        }
        Ok(x)
    }

    fn fourier_embed(&self, pts: &[[f32; 3]]) -> Result<Tensor> {
        let nf = self.num_freqs;
        let dim = 3 * (2 * nf + 1);
        let pi_scale = if self.include_pi { std::f32::consts::PI } else { 1.0 };
        let freqs: Vec<f32> = (0..nf).map(|i| (1u32 << i) as f32 * pi_scale).collect();
        let mut out = Vec::with_capacity(pts.len() * dim);
        for &[x, y, z] in pts {
            out.push(x);
            out.push(y);
            out.push(z);
            for &coord in &[x, y, z] {
                for &f in &freqs {
                    out.push((coord * f).sin());
                }
            }
            for &coord in &[x, y, z] {
                for &f in &freqs {
                    out.push((coord * f).cos());
                }
            }
        }
        Ok(Tensor::from_vec(out, [1, pts.len(), dim], self.device)?.to_dtype(self.dtype)?)
    }

    fn query_logits_chunked(
        &self,
        pts: &[[f32; 3]],
        k_cached: &Tensor,
        v_cached: &Tensor,
        chunk: usize,
    ) -> Result<Vec<f32>> {
        let nh = self.heads;
        let hd = self.width / nh;
        let scale = (hd as f32).powf(-0.5);
        let mut out = Vec::with_capacity(pts.len());
        for sl in pts.chunks(chunk) {
            let m = sl.len();
            let emb = self.fourier_embed(sl)?;
            let qx = linear(&emb, &self.query_proj_w, Some(&self.query_proj_b))?;
            let qn = layer_norm(&qx, Some(&self.cross.ln1_w), Some(&self.cross.ln1_b), 1e-6)?;
            let mut q = linear(&qn, &self.cross.q_w, self.cross.q_b.as_ref())?.reshape([1, m, nh, hd])?;
            if let (Some(qw), Some(qb)) = (&self.cross.q_norm_w, &self.cross.q_norm_b) {
                q = layer_norm(&q, Some(qw), Some(qb), 1e-6)?;
            }
            let q = q.transpose(1, 2)?.contiguous()?;
            let attn = q
                .flash_attention(k_cached, v_cached, scale, false)?
                .transpose(1, 2)?
                .contiguous()?
                .reshape([1, m, self.width])?;
            let x = qx.add(&linear(&attn, &self.cross.proj_w, Some(&self.cross.proj_b))?)?;
            let h3 = layer_norm(&x, Some(&self.cross.ln3_w), Some(&self.cross.ln3_b), 1e-6)?;
            let mh = gelu_exact(&linear(&h3, &self.cross.fc_w, Some(&self.cross.fc_b))?)?;
            let mut x = x.add(&linear(&mh, &self.cross.mlp_proj_w, Some(&self.cross.mlp_proj_b))?)?;
            if let (Some(lw), Some(lb)) = (&self.ln_post_w, &self.ln_post_b) {
                x = layer_norm(&x, Some(lw), Some(lb), 1e-5)?;
            }
            let occ = linear(&x, &self.out_proj_w, Some(&self.out_proj_b))?
                .to_dtype(DType::F32)?
                .to_device(Device::Cpu)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            out.extend_from_slice(&occ);
        }
        Ok(out)
    }

    pub fn latents_to_mesh(
        &self,
        decoded_latents: &Tensor,
        octree_resolution: usize,
        box_v: f32,
        mc_level: f32,
    ) -> Result<Mesh3dData> {
        let n_lat = decoded_latents.dims()[1];
        let nh = self.heads;
        let hd = self.width / nh;
        let dn = layer_norm(
            decoded_latents,
            Some(&self.cross.ln2_w),
            Some(&self.cross.ln2_b),
            1e-6,
        )?;
        let kv = linear(&dn, &self.cross.kv_w, self.cross.kv_b.as_ref())?.reshape([1, n_lat, nh, 2 * hd])?;
        let mut k = kv.narrow(3, 0, hd)?.contiguous()?;
        let v = kv.narrow(3, hd, hd)?.contiguous()?.transpose(1, 2)?.contiguous()?;
        if let (Some(kw), Some(kb)) = (&self.cross.k_norm_w, &self.cross.k_norm_b) {
            k = layer_norm(&k, Some(kw), Some(kb), 1e-6)?;
        }
        let k = k.transpose(1, 2)?.contiguous()?;

        let mut stages = Vec::new();
        let mut r = octree_resolution.max(64);
        while r >= 64 {
            stages.push(r);
            if r < 128 {
                break;
            }
            r /= 2;
        }
        stages.reverse();

        let r0 = stages[0];
        let n0 = r0 + 1;
        let step0 = (2.0 * box_v) / (r0 as f32);
        let mut pts0 = Vec::with_capacity(n0 * n0 * n0);
        for ix in 0..n0 {
            let x = -box_v + ix as f32 * step0;
            for iy in 0..n0 {
                let y = -box_v + iy as f32 * step0;
                for iz in 0..n0 {
                    let z = -box_v + iz as f32 * step0;
                    pts0.push([x, y, z]);
                }
            }
        }
        let vals0 = self.query_logits_chunked(&pts0, &k, &v, 16_384)?;
        let mut cur_res = r0;
        let mut cur_map: HashMap<(i32, i32, i32), f32> = HashMap::with_capacity(vals0.len());
        let mut idx = 0usize;
        for ix in 0..n0 as i32 {
            for iy in 0..n0 as i32 {
                for iz in 0..n0 as i32 {
                    cur_map.insert((ix, iy, iz), vals0[idx]);
                    idx += 1;
                }
            }
        }

        for &next_res in &stages[1..] {
            let mut active: HashSet<(i32, i32, i32)> = HashSet::new();
            for (&(ix, iy, iz), &val) in &cur_map {
                let s0 = (val - mc_level) >= 0.0;
                let mut near = (val - mc_level).tanh().abs() < 0.95;
                if !near {
                    for (dx, dy, dz) in [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)] {
                        if let Some(&nv) = cur_map.get(&(ix + dx, iy + dy, iz + dz)) {
                            if ((nv - mc_level) >= 0.0) != s0 {
                                near = true;
                                break;
                            }
                        }
                    }
                }
                if near {
                    let bx = ix * 2;
                    let by = iy * 2;
                    let bz = iz * 2;
                    let lim = next_res as i32;
                    for dx in -2..=2 {
                        let nx = (bx + dx).clamp(0, lim);
                        for dy in -2..=2 {
                            let ny = (by + dy).clamp(0, lim);
                            for dz in -2..=2 {
                                let nz = (bz + dz).clamp(0, lim);
                                active.insert((nx, ny, nz));
                            }
                        }
                    }
                }
            }

            let step = (2.0 * box_v) / (next_res as f32);
            let coords: Vec<(i32, i32, i32)> = active.into_iter().collect();
            let pts: Vec<[f32; 3]> = coords
                .iter()
                .map(|&(ix, iy, iz)| [
                    -box_v + ix as f32 * step,
                    -box_v + iy as f32 * step,
                    -box_v + iz as f32 * step,
                ])
                .collect();
            let vals = self.query_logits_chunked(&pts, &k, &v, 16_384)?;
            cur_map = HashMap::with_capacity(coords.len());
            for (c, val) in coords.into_iter().zip(vals.into_iter()) {
                cur_map.insert(c, val);
            }
            cur_res = next_res;
        }

        let step = (2.0 * box_v) / (cur_res as f32);
        Ok(crate::mesh::extract_grid_surface_nets(
            &cur_map,
            [-box_v, -box_v, -box_v],
            step,
            mc_level,
        ))
    }
}
