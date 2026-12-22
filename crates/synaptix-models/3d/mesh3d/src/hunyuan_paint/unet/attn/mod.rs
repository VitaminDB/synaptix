use crate::error::Result;
use crate::ops::{linear_proj, load_st_req};
use safetensors::SafeTensors;
use std::collections::HashMap;
use synaptix_core::device::Device;
use synaptix_core::dtype::DType;
use synaptix_core::tensor::Tensor;
use synaptix_ops::{activation::gelu_exact, norm::layer_norm};

pub struct AttnWeights {
    pub q_w: Tensor,
    pub k_w: Tensor,
    pub v_w: Tensor,
    pub o_w: Tensor,
    pub o_b: Tensor,
}

impl AttnWeights {
    pub fn load_with(
        st: &SafeTensors<'_>,
        p: &str,
        mid: &str,
        suf: &str,
        dev: Device,
        dt: DType,
    ) -> Result<Self> {
        Ok(Self {
            q_w: load_st_req(st, &format!("{p}{mid}.to_q{suf}.weight"), dev, dt)?,
            k_w: load_st_req(st, &format!("{p}{mid}.to_k{suf}.weight"), dev, dt)?,
            v_w: load_st_req(st, &format!("{p}{mid}.to_v{suf}.weight"), dev, dt)?,
            o_w: load_st_req(st, &format!("{p}{mid}.to_out{suf}.0.weight"), dev, dt)?,
            o_b: load_st_req(st, &format!("{p}{mid}.to_out{suf}.0.bias"), dev, dt)?,
        })
    }

    pub fn load(st: &SafeTensors<'_>, p: &str, dev: Device, dt: DType) -> Result<Self> {
        Self::load_with(st, p, "", "", dev, dt)
    }
}

pub struct RefAttnWeights {
    pub base: AttnWeights,
    pub v_mr_w: Tensor,
    pub o_mr_w: Tensor,
    pub o_mr_b: Tensor,
}

impl RefAttnWeights {
    pub fn load(st: &SafeTensors<'_>, p: &str, dev: Device, dt: DType) -> Result<Self> {
        let base = AttnWeights::load(st, p, dev, dt)?;
        let proc = format!("{p}.processor");
        Ok(Self {
            base,
            v_mr_w: load_st_req(st, &format!("{proc}.to_v_mr.weight"), dev, dt)?,
            o_mr_w: load_st_req(st, &format!("{proc}.to_out_mr.0.weight"), dev, dt)?,
            o_mr_b: load_st_req(st, &format!("{proc}.to_out_mr.0.bias"), dev, dt)?,
        })
    }
}

pub struct TransformerBlock2p5D {
    pub layer_name: String,
    pub heads: usize,
    pub norm1_w: Tensor,
    pub norm1_b: Tensor,
    pub attn1_alb: AttnWeights,
    pub attn1_mr: Option<AttnWeights>,
    pub attn_ref: Option<RefAttnWeights>,
    pub attn_mv: Option<AttnWeights>,
    pub norm2_w: Tensor,
    pub norm2_b: Tensor,
    pub attn2: AttnWeights,
    pub attn_dino: Option<AttnWeights>,
    pub norm3_w: Tensor,
    pub norm3_b: Tensor,
    pub ff_in_w: Tensor,
    pub ff_in_b: Tensor,
    pub ff_out_w: Tensor,
    pub ff_out_b: Tensor,
}

pub struct VoxelRopeLevel {
    pub cos: Tensor,
    pub sin: Tensor,
}

pub fn build_voxel_rope_table(
    pos_maps_cpu: &[Vec<[f32; 3]>],
    view_size: usize,
    latent_h: usize,
    dev: Device,
) -> Result<HashMap<usize, VoxelRopeLevel>> {
    let n_views = pos_maps_cpu.len();
    let grid_resolutions = [latent_h, latent_h / 2, latent_h / 4, latent_h / 8];
    let voxel_resolutions = [latent_h * 8, latent_h * 4, latent_h * 2, latent_h];
    let head_dim = 64usize;
    let dim_xy = (head_dim / 8) * 3;
    let dim_z = (head_dim / 8) * 2;
    let theta = 10000.0f32;

    let mut table = HashMap::new();
    for (&gr, &vr) in grid_resolutions.iter().zip(voxel_resolutions.iter()) {
        if gr == 0 || view_size % gr != 0 {
            continue;
        }
        let step = view_size / gr;
        let min_valid = (step * step) / 16;
        let total_tok = n_views * gr * gr;
        let mut cos_v = vec![0.0f32; total_tok * head_dim];
        let mut sin_v = vec![0.0f32; total_tok * head_dim];

        let mut freqs_xy = Vec::with_capacity(dim_xy / 2);
        for i in 0..(dim_xy / 2) {
            freqs_xy.push(1.0 / theta.powf((2 * i) as f32 / dim_xy as f32));
        }
        let mut freqs_z = Vec::with_capacity(dim_z / 2);
        for i in 0..(dim_z / 2) {
            freqs_z.push(1.0 / theta.powf((2 * i) as f32 / dim_z as f32));
        }

        for v in 0..n_views {
            let pmap = &pos_maps_cpu[v];
            for gy in 0..gr {
                for gx in 0..gr {
                    let mut sum = [0.0f32; 3];
                    let mut cnt = 0usize;
                    for dy in 0..step {
                        let y = gy * step + dy;
                        for dx in 0..step {
                            let x = gx * step + dx;
                            let p = pmap[y * view_size + x];
                            if p[0] < 0.996 || p[1] < 0.996 || p[2] < 0.996 {
                                sum[0] += p[0];
                                sum[1] += p[1];
                                sum[2] += p[2];
                                cnt += 1;
                            }
                        }
                    }
                    let q = if cnt >= min_valid {
                        let inv = 1.0 / cnt as f32;
                        let s = (vr - 1) as f32;
                        [
                            (sum[0] * inv).clamp(0.0, 1.0) * s,
                            (sum[1] * inv).clamp(0.0, 1.0) * s,
                            (sum[2] * inv).clamp(0.0, 1.0) * s,
                        ]
                        .map(|f| f.round())
                    } else {
                        [0.0, 0.0, 0.0]
                    };

                    let base = ((v * gr + gy) * gr + gx) * head_dim;
                    for (i, &fr) in freqs_xy.iter().enumerate() {
                        let ax = q[0] * fr;
                        let cx = ax.cos();
                        let sx = ax.sin();
                        cos_v[base + 2 * i] = cx;
                        cos_v[base + 2 * i + 1] = cx;
                        sin_v[base + 2 * i] = sx;
                        sin_v[base + 2 * i + 1] = sx;

                        let ay = q[1] * fr;
                        let cy = ay.cos();
                        let sy = ay.sin();
                        cos_v[base + dim_xy + 2 * i] = cy;
                        cos_v[base + dim_xy + 2 * i + 1] = cy;
                        sin_v[base + dim_xy + 2 * i] = sy;
                        sin_v[base + dim_xy + 2 * i + 1] = sy;
                    }
                    for (i, &fr) in freqs_z.iter().enumerate() {
                        let az = q[2] * fr;
                        let cz = az.cos();
                        let sz = az.sin();
                        cos_v[base + 2 * dim_xy + 2 * i] = cz;
                        cos_v[base + 2 * dim_xy + 2 * i + 1] = cz;
                        sin_v[base + 2 * dim_xy + 2 * i] = sz;
                        sin_v[base + 2 * dim_xy + 2 * i + 1] = sz;
                    }
                }
            }
        }

        let cos_single = Tensor::from_slice(&cos_v, [1, 1, total_tok, head_dim], dev)?;
        let sin_single = Tensor::from_slice(&sin_v, [1, 1, total_tok, head_dim], dev)?;
        let cos = Tensor::cat(&[&cos_single, &cos_single], 0)?;
        let sin = Tensor::cat(&[&sin_single, &sin_single], 0)?;
        table.insert(total_tok, VoxelRopeLevel { cos, sin });
    }
    Ok(table)
}

fn apply_3d_rope(x: &Tensor, rope: &VoxelRopeLevel) -> Result<Tensor> {
    let dt = x.dtype();
    let d = x.dims();
    let (b, h, l, hd) = (d[0], d[1], d[2], d[3]);
    let xf = x.to_dtype(DType::F32)?;
    let pairs = xf.reshape([b, h, l, hd / 2, 2])?;
    let x_re = pairs.narrow(4, 0, 1)?.contiguous()?;
    let x_im = pairs.narrow(4, 1, 1)?.contiguous()?;
    let neg_im = x_im.mul_scalar(-1.0)?;
    let x_rot = Tensor::cat(&[&neg_im, &x_re], 4)?.contiguous()?.reshape([b, h, l, hd])?;
    let out = xf
        .broadcast_mul(&rope.cos)?
        .add(&x_rot.broadcast_mul(&rope.sin)?)?;
    Ok(out.to_dtype(dt)?)
}

fn sdpa(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    heads: usize,
    rope: Option<&VoxelRopeLevel>,
) -> Result<Tensor> {
    let (b, lq, dim) = (q.dims()[0], q.dims()[1], q.dims()[2]);
    let lk = k.dims()[1];
    let hd = dim / heads;
    let mut qh = q.reshape([b, lq, heads, hd])?.transpose(1, 2)?.contiguous()?;
    let mut kh = k.reshape([b, lk, heads, hd])?.transpose(1, 2)?.contiguous()?;
    let vh = v.reshape([b, lk, heads, hd])?.transpose(1, 2)?.contiguous()?;
    if let Some(r) = rope {
        qh = apply_3d_rope(&qh, r)?;
        kh = apply_3d_rope(&kh, r)?;
    }
    let scale = (hd as f32).powf(-0.5);
    let out = qh.flash_attention(&kh, &vh, scale, false)?;
    Ok(out
        .transpose(1, 2)?
        .contiguous()?
        .reshape([b, lq, dim])?)
}

fn run_attn(
    w: &AttnWeights,
    q_in: &Tensor,
    kv_in: &Tensor,
    heads: usize,
    rope: Option<&VoxelRopeLevel>,
) -> Result<Tensor> {
    let q = linear_proj(q_in, &w.q_w, None)?;
    let k = linear_proj(kv_in, &w.k_w, None)?;
    let v = linear_proj(kv_in, &w.v_w, None)?;
    let out = sdpa(&q, &k, &v, heads, rope)?;
    linear_proj(&out, &w.o_w, Some(&w.o_b))
}

impl TransformerBlock2p5D {
    pub fn load(
        st: &SafeTensors<'_>,
        prefix: &str,
        layer_name: String,
        heads: usize,
        is_main: bool,
        dev: Device,
        dt: DType,
    ) -> Result<Self> {
        let tp = format!("{prefix}.transformer");
        let attn1_alb = AttnWeights::load(st, &format!("{tp}.attn1"), dev, dt)?;
        let attn1_mr = if is_main {
            Some(AttnWeights::load_with(st, &format!("{tp}.attn1"), ".processor", "_mr", dev, dt)?)
        } else {
            None
        };
        let attn_ref = if is_main {
            Some(RefAttnWeights::load(st, &format!("{prefix}.attn_refview"), dev, dt)?)
        } else {
            None
        };
        let attn_mv = if is_main {
            Some(AttnWeights::load(st, &format!("{prefix}.attn_multiview"), dev, dt)?)
        } else {
            None
        };
        let attn_dino = if is_main {
            Some(AttnWeights::load(st, &format!("{prefix}.attn_dino"), dev, dt)?)
        } else {
            None
        };
        Ok(Self {
            layer_name,
            heads,
            norm1_w: load_st_req(st, &format!("{tp}.norm1.weight"), dev, dt)?,
            norm1_b: load_st_req(st, &format!("{tp}.norm1.bias"), dev, dt)?,
            attn1_alb,
            attn1_mr,
            attn_ref,
            attn_mv,
            norm2_w: load_st_req(st, &format!("{tp}.norm2.weight"), dev, dt)?,
            norm2_b: load_st_req(st, &format!("{tp}.norm2.bias"), dev, dt)?,
            attn2: AttnWeights::load(st, &format!("{tp}.attn2"), dev, dt)?,
            attn_dino,
            norm3_w: load_st_req(st, &format!("{tp}.norm3.weight"), dev, dt)?,
            norm3_b: load_st_req(st, &format!("{tp}.norm3.bias"), dev, dt)?,
            ff_in_w: load_st_req(st, &format!("{tp}.ff.net.0.proj.weight"), dev, dt)?,
            ff_in_b: load_st_req(st, &format!("{tp}.ff.net.0.proj.bias"), dev, dt)?,
            ff_out_w: load_st_req(st, &format!("{tp}.ff.net.2.weight"), dev, dt)?,
            ff_out_b: load_st_req(st, &format!("{tp}.ff.net.2.bias"), dev, dt)?,
        })
    }

    pub fn forward_ref(
        &self,
        x: &Tensor,
        enc: &Tensor,
        cond_cache: &mut HashMap<String, Tensor>,
    ) -> Result<Tensor> {
        let norm_h = layer_norm(x, Some(&self.norm1_w), Some(&self.norm1_b), 1e-5)?;
        cond_cache.insert(self.layer_name.clone(), norm_h.clone());
        let mut h = x.add(&run_attn(&self.attn1_alb, &norm_h, &norm_h, self.heads, None)?)?;
        let n2 = layer_norm(&h, Some(&self.norm2_w), Some(&self.norm2_b), 1e-5)?;
        h = h.add(&run_attn(&self.attn2, &n2, enc, self.heads, None)?)?;
        let n3 = layer_norm(&h, Some(&self.norm3_w), Some(&self.norm3_b), 1e-5)?;
        h = h.add(&self.forward_ff(&n3)?)?;
        Ok(h)
    }

    pub fn forward_main(
        &self,
        x: &Tensor,
        enc: &Tensor,
        n_views: usize,
        ref_scale: f32,
        cond_cache: &HashMap<String, Tensor>,
        dino_proj: &Tensor,
        rope_table: &HashMap<usize, VoxelRopeLevel>,
    ) -> Result<Tensor> {
        let (bn, seq, c) = (x.dims()[0], x.dims()[1], x.dims()[2]);
        let norm_h = layer_norm(x, Some(&self.norm1_w), Some(&self.norm1_b), 1e-5)?;

        let alb_n = norm_h.narrow(0, 0, n_views)?.contiguous()?;
        let mr_n = norm_h.narrow(0, n_views, n_views)?.contiguous()?;
        let a1_alb = run_attn(&self.attn1_alb, &alb_n, &alb_n, self.heads, None)?;
        let a1_mr = run_attn(
            self.attn1_mr.as_ref().unwrap(),
            &mr_n,
            &mr_n,
            self.heads,
            None,
        )?;
        let mut h = x.add(&Tensor::cat(&[&a1_alb, &a1_mr], 0)?)?;

        if ref_scale > 0.0 {
            if let (Some(ref_w), Some(cond_emb)) = (&self.attn_ref, cond_cache.get(&self.layer_name)) {
                let alb_flat = alb_n.reshape([1, n_views * seq, c])?;
                let q = linear_proj(&alb_flat, &ref_w.base.q_w, None)?;
                let k = linear_proj(cond_emb, &ref_w.base.k_w, None)?;
                let va = linear_proj(cond_emb, &ref_w.base.v_w, None)?;
                let vm = linear_proj(cond_emb, &ref_w.v_mr_w, None)?;

                let lq = q.dims()[1];
                let lk = k.dims()[1];
                let hd = c / self.heads;
                let qh = q.reshape([1, lq, self.heads, hd])?.transpose(1, 2)?.contiguous()?;
                let kh = k.reshape([1, lk, self.heads, hd])?.transpose(1, 2)?.contiguous()?;
                let vah = va.reshape([1, lk, self.heads, hd])?.transpose(1, 2)?.contiguous()?;
                let vmh = vm.reshape([1, lk, self.heads, hd])?.transpose(1, 2)?.contiguous()?;
                let scale = (hd as f32).powf(-0.5);
                let oa = qh
                    .flash_attention(&kh, &vah, scale, false)?
                    .transpose(1, 2)?
                    .contiguous()?
                    .reshape([1, lq, c])?;
                let om = qh
                    .flash_attention(&kh, &vmh, scale, false)?
                    .transpose(1, 2)?
                    .contiguous()?
                    .reshape([1, lq, c])?;
                let oa = linear_proj(&oa, &ref_w.base.o_w, Some(&ref_w.base.o_b))?
                    .reshape([n_views, seq, c])?;
                let om = linear_proj(&om, &ref_w.o_mr_w, Some(&ref_w.o_mr_b))?
                    .reshape([n_views, seq, c])?;
                let mut ref_out = Tensor::cat(&[&oa, &om], 0)?;
                if (ref_scale - 1.0).abs() > 1e-5 {
                    ref_out = ref_out.mul_scalar(ref_scale)?;
                }
                h = h.add(&ref_out)?;
            }
        }

        if n_views > 1 {
            if let Some(mv_w) = &self.attn_mv {
                let mv_in = norm_h.reshape([2, n_views * seq, c])?;
                let rope = rope_table.get(&(n_views * seq));
                let mv_out = run_attn(mv_w, &mv_in, &mv_in, self.heads, rope)?.reshape([bn, seq, c])?;
                h = h.add(&mv_out)?;
            }
        }

        let n2 = layer_norm(&h, Some(&self.norm2_w), Some(&self.norm2_b), 1e-5)?;
        h = h.add(&run_attn(&self.attn2, &n2, enc, self.heads, None)?)?;

        if let Some(dw) = &self.attn_dino {
            let dino_rep = dino_proj.broadcast_as([bn, dino_proj.dims()[1], dino_proj.dims()[2]])?.contiguous()?;
            h = h.add(&run_attn(dw, &n2, &dino_rep, self.heads, None)?)?;
        }

        let n3 = layer_norm(&h, Some(&self.norm3_w), Some(&self.norm3_b), 1e-5)?;
        h = h.add(&self.forward_ff(&n3)?)?;
        Ok(h)
    }

    fn forward_ff(&self, x: &Tensor) -> Result<Tensor> {
        let proj = linear_proj(x, &self.ff_in_w, Some(&self.ff_in_b))?;
        let half = proj.dims()[2] / 2;
        let val = proj.narrow(2, 0, half)?.contiguous()?;
        let gate = proj.narrow(2, half, half)?.contiguous()?;
        let act = val.mul(&gelu_exact(&gate)?)?;
        linear_proj(&act, &self.ff_out_w, Some(&self.ff_out_b))
    }
}
