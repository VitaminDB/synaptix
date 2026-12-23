use crate::error::{Mesh3dError, Result};
use crate::mesh::{build_surface_nets_mesh, surface_net_cell_pos, Mesh3dData};
use crate::ops::{linear_proj as linear, linear_proj_res, load_st_opt, load_st_req as load_req};
use rayon::prelude::*;
use safetensors::SafeTensors;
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
    freqs_t: Tensor,
    width: usize,
    heads: usize,
    num_freqs: usize,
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
        let freqs: Vec<f32> = (0..num_freqs).map(|i| (1u32 << i) as f32).collect();
        let freqs_t = Tensor::from_slice(&freqs, [1, 1, 1, num_freqs], device)?;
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
            freqs_t,
            width,
            heads,
            num_freqs,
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
            let v = qkv.narrow(3, 2 * hd, hd)?.contiguous()?;
            drop(qkv);
            if let (Some(qw), Some(qb)) = (&blk.q_norm_w, &blk.q_norm_b) {
                q = layer_norm(&q, Some(qw), Some(qb), 1e-6)?;
            }
            if let (Some(kw), Some(kb)) = (&blk.k_norm_w, &blk.k_norm_b) {
                k = layer_norm(&k, Some(kw), Some(kb), 1e-6)?;
            }
            let attn = q
                .flash_attention_bshd(&k, &v, scale, false)?
                .reshape([1, n, self.width])?;
            x = linear_proj_res(&attn, &blk.proj_w, Some(&blk.proj_b), &x)?;

            let h2 = layer_norm(&x, Some(&blk.ln2_w), Some(&blk.ln2_b), 1e-6)?;
            let mh = gelu_exact(&linear(&h2, &blk.fc_w, Some(&blk.fc_b))?)?;
            x = linear_proj_res(&mh, &blk.mlp_proj_w, Some(&blk.mlp_proj_b), &x)?;
        }
        Ok(x)
    }

    fn fourier_embed_gpu(&self, pts: &[[f32; 3]]) -> Result<Tensor> {
        let m = pts.len();
        let flat: &[f32] = bytemuck::cast_slice(pts);
        let pts_t = Tensor::from_slice(flat, [1, m, 3], self.device)?;
        let angles = pts_t
            .reshape([1, m, 3, 1])?
            .broadcast_mul(&self.freqs_t)?
            .reshape([1, m, 3 * self.num_freqs])?;
        let sin_a = angles.sin()?;
        let cos_a = angles.cos()?;
        drop(angles);
        Ok(Tensor::cat(&[&pts_t, &sin_a, &cos_a], 2)?.to_dtype(self.dtype)?)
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
            let emb = self.fourier_embed_gpu(sl)?;
            let qx = linear(&emb, &self.query_proj_w, Some(&self.query_proj_b))?;
            let qn = layer_norm(&qx, Some(&self.cross.ln1_w), Some(&self.cross.ln1_b), 1e-6)?;
            let mut q = linear(&qn, &self.cross.q_w, self.cross.q_b.as_ref())?.reshape([1, m, nh, hd])?;
            if let (Some(qw), Some(qb)) = (&self.cross.q_norm_w, &self.cross.q_norm_b) {
                q = layer_norm(&q, Some(qw), Some(qb), 1e-6)?;
            }
            let attn = q
                .flash_attention_bshd(k_cached, v_cached, scale, false)?
                .reshape([1, m, self.width])?;
            let x = linear_proj_res(&attn, &self.cross.proj_w, Some(&self.cross.proj_b), &qx)?;
            let h3 = layer_norm(&x, Some(&self.cross.ln3_w), Some(&self.cross.ln3_b), 1e-6)?;
            let mh = gelu_exact(&linear(&h3, &self.cross.fc_w, Some(&self.cross.fc_b))?)?;
            let mut x = linear_proj_res(&mh, &self.cross.mlp_proj_w, Some(&self.cross.mlp_proj_b), &x)?;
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
        let v = kv.narrow(3, hd, hd)?.contiguous()?;
        drop(kv);
        if let (Some(kw), Some(kb)) = (&self.cross.k_norm_w, &self.cross.k_norm_b) {
            k = layer_norm(&k, Some(kw), Some(kb), 1e-6)?;
        }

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
        let mut cur_coords: Vec<(i32, i32, i32)> = Vec::with_capacity(n0 * n0 * n0);
        for ix in 0..n0 {
            let x = -box_v + ix as f32 * step0;
            for iy in 0..n0 {
                let y = -box_v + iy as f32 * step0;
                for iz in 0..n0 {
                    let z = -box_v + iz as f32 * step0;
                    pts0.push([x, y, z]);
                    cur_coords.push((ix as i32, iy as i32, iz as i32));
                }
            }
        }
        let mut cur_vals_grid = self.query_logits_chunked(&pts0, &k, &v, 32_768)?;
        let mut cur_res = r0;

        for &next_res in &stages[1..] {
            let cn = cur_res + 1;
            let nn = next_res + 1;
            let total_next = nn * nn * nn;
            let mut active_bits = vec![0u64; total_next.div_ceil(64)];
            let lim = next_res as i32;

            for &(ix, iy, iz) in &cur_coords {
                let val = cur_vals_grid[(ix as usize * cn + iy as usize) * cn + iz as usize];
                if val.is_nan() {
                    continue;
                }
                let s0 = (val - mc_level) >= 0.0;
                let mut near = (val - mc_level).tanh().abs() < 0.95;
                if !near {
                    for (dx, dy, dz) in [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)] {
                        let nx = ix + dx;
                        let ny = iy + dy;
                        let nz = iz + dz;
                        if nx >= 0 && ny >= 0 && nz >= 0 && (nx as usize) < cn && (ny as usize) < cn && (nz as usize) < cn {
                            let nv = cur_vals_grid[(nx as usize * cn + ny as usize) * cn + nz as usize];
                            if !nv.is_nan() && ((nv - mc_level) >= 0.0) != s0 {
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
                    let x0 = (bx - 2).clamp(0, lim) as usize;
                    let x1 = (bx + 2).clamp(0, lim) as usize;
                    let y0 = (by - 2).clamp(0, lim) as usize;
                    let y1 = (by + 2).clamp(0, lim) as usize;
                    let z0 = (bz - 2).clamp(0, lim) as usize;
                    let z1 = (bz + 2).clamp(0, lim) as usize;
                    for nx in x0..=x1 {
                        let x_off = nx * nn;
                        for ny in y0..=y1 {
                            let xy_off = (x_off + ny) * nn;
                            for nz in z0..=z1 {
                                let bit_i = xy_off + nz;
                                active_bits[bit_i >> 6] |= 1u64 << (bit_i & 63);
                            }
                        }
                    }
                }
            }

            let step = (2.0 * box_v) / (next_res as f32);
            let mut next_coords = Vec::new();
            let mut pts = Vec::new();
            let nn2 = nn * nn;
            for (wi, &word) in active_bits.iter().enumerate() {
                let mut w = word;
                while w != 0 {
                    let tz = w.trailing_zeros() as usize;
                    w &= w - 1;
                    let bit_i = (wi << 6) + tz;
                    if bit_i >= total_next {
                        break;
                    }
                    let ix = bit_i / nn2;
                    let rem = bit_i - ix * nn2;
                    let iy = rem / nn;
                    let iz = rem - iy * nn;
                    next_coords.push((ix as i32, iy as i32, iz as i32));
                    pts.push([
                        -box_v + ix as f32 * step,
                        -box_v + iy as f32 * step,
                        -box_v + iz as f32 * step,
                    ]);
                }
            }
            drop(active_bits);

            let vals = self.query_logits_chunked(&pts, &k, &v, 32_768)?;
            let mut next_grid = vec![f32::NAN; total_next];
            for (&(ix, iy, iz), &val) in next_coords.iter().zip(vals.iter()) {
                next_grid[(ix as usize * nn + iy as usize) * nn + iz as usize] = val;
            }
            cur_vals_grid = next_grid;
            cur_coords = next_coords;
            cur_res = next_res;
        }

        let step = (2.0 * box_v) / (cur_res as f32);
        let side = cur_res + 1;
        let origin = [-box_v, -box_v, -box_v];
        let get = |x: i32, y: i32, z: i32| -> Option<f32> {
            if x < 0 || y < 0 || z < 0 || (x as usize) >= side || (y as usize) >= side || (z as usize) >= side {
                return None;
            }
            let v = cur_vals_grid[(x as usize * side + y as usize) * side + z as usize];
            if v.is_nan() { None } else { Some(v) }
        };
        let cells: Vec<((i32, i32, i32), [f32; 3])> = cur_coords
            .par_iter()
            .filter_map(|&(x, y, z)| {
                surface_net_cell_pos(x, y, z, &get, origin, step, mc_level).map(|p| ((x, y, z), p))
            })
            .collect();
        Ok(build_surface_nets_mesh(cells, get, mc_level))
    }
}
