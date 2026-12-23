use crate::error::{Mesh3dError, Result};
use crate::ops::{linear_proj as linear, load_st_opt, load_st_req as load_req, timestep_embed_sin_cos};
use safetensors::SafeTensors;
use synaptix_bundle::Bundle;
use synaptix_core::device::Device;
use synaptix_core::dtype::DType;
use synaptix_core::tensor::Tensor;
use synaptix_ops::{
    activation::gelu_exact,
    norm::{layer_norm, rms_norm},
};

struct FeedForwardWeights {
    fc1_w: Tensor,
    fc1_b: Tensor,
    fc2_w: Tensor,
    fc2_b: Tensor,
}

impl FeedForwardWeights {
    fn load(st: &SafeTensors<'_>, prefix: &str, dev: Device, dt: DType) -> Result<Self> {
        let (fc1_w, fc1_b, fc2_w, fc2_b) = if st.tensor(&format!("{prefix}.net.0.proj.weight")).is_ok() {
            (
                load_req(st, &format!("{prefix}.net.0.proj.weight"), dev, dt)?,
                load_req(st, &format!("{prefix}.net.0.proj.bias"), dev, dt)?,
                load_req(st, &format!("{prefix}.net.2.weight"), dev, dt)?,
                load_req(st, &format!("{prefix}.net.2.bias"), dev, dt)?,
            )
        } else if st.tensor(&format!("{prefix}.0.weight")).is_ok() {
            (
                load_req(st, &format!("{prefix}.0.weight"), dev, dt)?,
                load_req(st, &format!("{prefix}.0.bias"), dev, dt)?,
                load_req(st, &format!("{prefix}.2.weight"), dev, dt)?,
                load_req(st, &format!("{prefix}.2.bias"), dev, dt)?,
            )
        } else {
            (
                load_req(st, &format!("{prefix}.fc1.weight"), dev, dt)?,
                load_req(st, &format!("{prefix}.fc1.bias"), dev, dt)?,
                load_req(st, &format!("{prefix}.fc2.weight"), dev, dt)?,
                load_req(st, &format!("{prefix}.fc2.bias"), dev, dt)?,
            )
        };
        Ok(Self {
            fc1_w,
            fc1_b,
            fc2_w,
            fc2_b,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let h = gelu_exact(&linear(x, &self.fc1_w, Some(&self.fc1_b))?)?;
        linear(&h, &self.fc2_w, Some(&self.fc2_b))
    }
}

struct MoeLayerWeights {
    gate_w: Tensor,
    experts: Vec<FeedForwardWeights>,
    shared: FeedForwardWeights,
    top_k: usize,
}

impl MoeLayerWeights {
    fn load(st: &SafeTensors<'_>, prefix: &str, dev: Device, dt: DType) -> Result<Self> {
        let gate_w = load_req(st, &format!("{prefix}.gate.weight"), dev, dt)?;
        let n_exp = gate_w.dims()[0];
        let mut experts = Vec::with_capacity(n_exp);
        for e in 0..n_exp {
            experts.push(FeedForwardWeights::load(
                st,
                &format!("{prefix}.experts.{e}"),
                dev,
                dt,
            )?);
        }
        let shared = FeedForwardWeights::load(st, &format!("{prefix}.shared_experts"), dev, dt)?;
        Ok(Self {
            gate_w,
            experts,
            shared,
            top_k: 2,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let d = x.dims();
        let (bsz, seq, dim) = (d[0], d[1], d[2]);
        let n_tok = bsz * seq;
        let x_flat = x.reshape([n_tok, dim])?;
        let shared_out = self.shared.forward(&x_flat)?;

        let logits = linear(&x_flat, &self.gate_w, None)?
            .to_dtype(DType::F32)?
            .to_device(Device::Cpu)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let n_exp = self.experts.len();
        let mut exp_tokens: Vec<Vec<u32>> = vec![Vec::new(); n_exp];
        let mut exp_weights: Vec<Vec<f32>> = vec![Vec::new(); n_exp];

        for t in 0..n_tok {
            let row = &logits[t * n_exp..(t + 1) * n_exp];
            let max_v = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut exps = [0.0f32; 16];
            let mut sum = 0.0f32;
            for e in 0..n_exp {
                let v = (row[e] - max_v).exp();
                exps[e] = v;
                sum += v;
            }
            let inv = 1.0 / sum.max(1e-12);
            let mut pairs: Vec<(usize, f32)> = (0..n_exp).map(|e| (e, exps[e] * inv)).collect();
            pairs.sort_by(|a, b| b.1.total_cmp(&a.1));
            for &(e, w) in pairs.iter().take(self.top_k) {
                exp_tokens[e].push(t as u32);
                exp_weights[e].push(w);
            }
        }

        let dev = x.device();
        let dt = x.dtype();
        let mut acc = vec![0.0f32; n_tok * dim];
        for e in 0..n_exp {
            if exp_tokens[e].is_empty() {
                continue;
            }
            let m = exp_tokens[e].len();
            let idx_t = Tensor::from_slice(&exp_tokens[e], [m], dev)?;
            let sub = x_flat.embed_gather(&idx_t)?;
            let out = self.experts[e]
                .forward(&sub)?
                .to_dtype(DType::F32)?
                .to_device(Device::Cpu)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            for (mi, (&ti, &w)) in exp_tokens[e].iter().zip(exp_weights[e].iter()).enumerate() {
                let dst = (ti as usize) * dim;
                let src = mi * dim;
                for c in 0..dim {
                    acc[dst + c] += out[src + c] * w;
                }
            }
        }

        let routed = Tensor::from_vec(acc, [n_tok, dim], dev)?.to_dtype(dt)?;
        Ok(routed.add(&shared_out)?.reshape([bsz, seq, dim])?)
    }
}

enum BlockFfn {
    Dense(FeedForwardWeights),
    Moe(MoeLayerWeights),
}

struct ShapeDitBlock {
    skip_w: Option<Tensor>,
    skip_b: Option<Tensor>,
    skip_nw: Option<Tensor>,
    skip_nb: Option<Tensor>,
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
    ffn: BlockFfn,
}

pub struct HunyuanShapeDit {
    x_emb_w: Tensor,
    x_emb_b: Tensor,
    t_fc1_w: Tensor,
    t_fc1_b: Tensor,
    t_fc2_w: Tensor,
    t_fc2_b: Tensor,
    blocks: Vec<ShapeDitBlock>,
    final_nw: Tensor,
    final_nb: Tensor,
    final_w: Tensor,
    final_b: Tensor,
    hidden_size: usize,
    num_heads: usize,
}

impl HunyuanShapeDit {
    pub fn load_from_bundle(bundle: &Bundle, dev: Device, dt: DType) -> Result<Self> {
        let (slice, _) = bundle.tensors_slice_for("dit")?;
        let st = SafeTensors::deserialize(slice)
            .map_err(|e| Mesh3dError::Safetensors(e.to_string()))?;

        let x_emb_w = load_req(&st, "x_embedder.weight", dev, dt)?;
        let x_emb_b = load_req(&st, "x_embedder.bias", dev, dt)?;
        let t_fc1_w = load_req(&st, "t_embedder.mlp.0.weight", dev, dt)?;
        let t_fc1_b = load_req(&st, "t_embedder.mlp.0.bias", dev, dt)?;
        let t_fc2_w = load_req(&st, "t_embedder.mlp.2.weight", dev, dt)?;
        let t_fc2_b = load_req(&st, "t_embedder.mlp.2.bias", dev, dt)?;
        let hidden_size = x_emb_w.dims()[0];
        let is_vecshape = st.tensor("layers.0.norm0.weight").is_ok();

        let mut blocks = Vec::with_capacity(25);
        for i in 0..48 {
            if is_vecshape {
                let p = format!("layers.{i}");
                if st.tensor(&format!("{p}.norm0.weight")).is_err() {
                    break;
                }
                let ffn = BlockFfn::Dense(FeedForwardWeights::load(&st, &format!("{p}.ff"), dev, dt)?);
                blocks.push(ShapeDitBlock {
                    skip_w: load_st_opt(&st, &format!("{p}.skip_linear.weight"), dev, dt)?,
                    skip_b: load_st_opt(&st, &format!("{p}.skip_linear.bias"), dev, dt)?,
                    skip_nw: load_st_opt(&st, &format!("{p}.skip_norm.weight"), dev, dt)?,
                    skip_nb: load_st_opt(&st, &format!("{p}.skip_norm.bias"), dev, dt)?,
                    norm1_w: load_req(&st, &format!("{p}.norm0.weight"), dev, dt)?,
                    norm1_b: load_req(&st, &format!("{p}.norm0.bias"), dev, dt)?,
                    a1_q: load_req(&st, &format!("{p}.self_attn.query.weight"), dev, dt)?,
                    a1_k: load_req(&st, &format!("{p}.self_attn.key.weight"), dev, dt)?,
                    a1_v: load_req(&st, &format!("{p}.self_attn.value.weight"), dev, dt)?,
                    a1_q_norm: load_req(&st, &format!("{p}.self_attn.query_norm.weight"), dev, dt)?,
                    a1_k_norm: load_req(&st, &format!("{p}.self_attn.key_norm.weight"), dev, dt)?,
                    a1_out_w: load_req(&st, &format!("{p}.self_attn.output.weight"), dev, dt)?,
                    a1_out_b: load_req(&st, &format!("{p}.self_attn.output.bias"), dev, dt)?,
                    norm2_w: load_req(&st, &format!("{p}.norm1.weight"), dev, dt)?,
                    norm2_b: load_req(&st, &format!("{p}.norm1.bias"), dev, dt)?,
                    a2_q: load_req(&st, &format!("{p}.cross_attn.query.weight"), dev, dt)?,
                    a2_k: load_req(&st, &format!("{p}.cross_attn.key.weight"), dev, dt)?,
                    a2_v: load_req(&st, &format!("{p}.cross_attn.value.weight"), dev, dt)?,
                    a2_q_norm: load_req(&st, &format!("{p}.cross_attn.query_norm.weight"), dev, dt)?,
                    a2_k_norm: load_req(&st, &format!("{p}.cross_attn.key_norm.weight"), dev, dt)?,
                    a2_out_w: load_req(&st, &format!("{p}.cross_attn.output.weight"), dev, dt)?,
                    a2_out_b: load_req(&st, &format!("{p}.cross_attn.output.bias"), dev, dt)?,
                    norm3_w: load_req(&st, &format!("{p}.norm2.weight"), dev, dt)?,
                    norm3_b: load_req(&st, &format!("{p}.norm2.bias"), dev, dt)?,
                    ffn,
                });
            } else {
                let p = format!("blocks.{i}");
                if st.tensor(&format!("{p}.norm1.weight")).is_err() {
                    break;
                }
                let ffn = if st.tensor(&format!("{p}.moe.gate.weight")).is_ok() {
                    BlockFfn::Moe(MoeLayerWeights::load(&st, &format!("{p}.moe"), dev, dt)?)
                } else {
                    BlockFfn::Dense(FeedForwardWeights::load(&st, &format!("{p}.mlp"), dev, dt)?)
                };
                blocks.push(ShapeDitBlock {
                    skip_w: load_st_opt(&st, &format!("{p}.skip_linear.weight"), dev, dt)?,
                    skip_b: load_st_opt(&st, &format!("{p}.skip_linear.bias"), dev, dt)?,
                    skip_nw: load_st_opt(&st, &format!("{p}.skip_norm.weight"), dev, dt)?,
                    skip_nb: load_st_opt(&st, &format!("{p}.skip_norm.bias"), dev, dt)?,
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
                    ffn,
                });
            }
        }

        let head_dim = blocks
            .first()
            .map(|b| b.a1_q_norm.dims()[0].max(1))
            .unwrap_or(128);
        let num_heads = (hidden_size / head_dim).max(1);

        let (final_nw, final_nb, final_w, final_b) = if is_vecshape {
            (
                load_req(&st, "output_norm.weight", dev, dt)?,
                load_req(&st, "output_norm.bias", dev, dt)?,
                load_req(&st, "out_proj.weight", dev, dt)?,
                load_req(&st, "out_proj.bias", dev, dt)?,
            )
        } else {
            (
                load_req(&st, "final_layer.norm_final.weight", dev, dt)?,
                load_req(&st, "final_layer.norm_final.bias", dev, dt)?,
                load_req(&st, "final_layer.linear.weight", dev, dt)?,
                load_req(&st, "final_layer.linear.bias", dev, dt)?,
            )
        };

        Ok(Self {
            x_emb_w,
            x_emb_b,
            t_fc1_w,
            t_fc1_b,
            t_fc2_w,
            t_fc2_b,
            blocks,
            final_nw,
            final_nb,
            final_w,
            final_b,
            hidden_size,
            num_heads,
        })
    }

    pub fn forward(&self, x: &Tensor, t_val: f32, cond: &Tensor) -> Result<Tensor> {
        let dev = x.device();
        let dt = x.dtype();
        let bsz = x.dims()[0];
        let n_lat = x.dims()[1];
        let c_seq = cond.dims()[1];
        let h_dim = self.hidden_size;
        let nh = self.num_heads;
        let hd = h_dim / nh;
        let scale = (hd as f32).powf(-0.5);

        let te = timestep_embed_sin_cos(t_val, h_dim, dev, dt)?;
        let te = gelu_exact(&linear(&te, &self.t_fc1_w, Some(&self.t_fc1_b))?)?;
        let te = linear(&te, &self.t_fc2_w, Some(&self.t_fc2_b))?.reshape([1, 1, h_dim])?;
        let te = if bsz > 1 {
            let refs = vec![&te; bsz];
            Tensor::cat(&refs, 0)?
        } else {
            te
        };

        let xe = linear(x, &self.x_emb_w, Some(&self.x_emb_b))?;
        let mut s = Tensor::cat(&[&te, &xe], 1)?.contiguous()?;
        let seq = n_lat + 1;

        let half_depth = self.blocks.len() / 2;
        let mut skips: Vec<Tensor> = Vec::with_capacity(half_depth);

        for (li, blk) in self.blocks.iter().enumerate() {
            if li > half_depth {
                if let (Some(sw), Some(sk)) = (&blk.skip_w, skips.pop()) {
                    let cat = Tensor::cat(&[&sk, &s], 2)?;
                    let proj = linear(&cat, sw, blk.skip_b.as_ref())?;
                    s = layer_norm(&proj, blk.skip_nw.as_ref(), blk.skip_nb.as_ref(), 1e-6)?;
                }
            }

            let h1 = layer_norm(&s, Some(&blk.norm1_w), Some(&blk.norm1_b), 1e-6)?;
            let q1_raw = linear(&h1, &blk.a1_q, None)?;
            let k1_raw = linear(&h1, &blk.a1_k, None)?;
            let v1_raw = linear(&h1, &blk.a1_v, None)?;
            let qkv1 = Tensor::cat(&[&q1_raw, &k1_raw, &v1_raw], 2)?
                .contiguous()?
                .reshape([bsz, seq, nh, 3 * hd])?;
            let q1 = rms_norm(
                &qkv1.narrow(3, 0, hd)?.contiguous()?.transpose(1, 2)?.contiguous()?,
                &blk.a1_q_norm,
                1e-6,
            )?;
            let k1 = rms_norm(
                &qkv1.narrow(3, hd, hd)?.contiguous()?.transpose(1, 2)?.contiguous()?,
                &blk.a1_k_norm,
                1e-6,
            )?;
            let v1 = qkv1
                .narrow(3, 2 * hd, hd)?
                .contiguous()?
                .transpose(1, 2)?
                .contiguous()?;
            let a1 = q1
                .flash_attention(&k1, &v1, scale, false)?
                .transpose(1, 2)?
                .contiguous()?
                .reshape([bsz, seq, h_dim])?;
            s = s.add(&linear(&a1, &blk.a1_out_w, Some(&blk.a1_out_b))?)?;

            let h2 = layer_norm(&s, Some(&blk.norm2_w), Some(&blk.norm2_b), 1e-6)?;
            let q2 = rms_norm(
                &linear(&h2, &blk.a2_q, None)?.reshape([bsz, seq, nh, hd])?,
                &blk.a2_q_norm,
                1e-6,
            )?
            .transpose(1, 2)?
            .contiguous()?;
            let k2_raw = linear(cond, &blk.a2_k, None)?;
            let v2_raw = linear(cond, &blk.a2_v, None)?;
            let kv2 = Tensor::cat(&[&k2_raw, &v2_raw], 2)?
                .contiguous()?
                .reshape([bsz, c_seq, nh, 2 * hd])?;
            let k2 = rms_norm(
                &kv2.narrow(3, 0, hd)?.contiguous()?,
                &blk.a2_k_norm,
                1e-6,
            )?
            .transpose(1, 2)?
            .contiguous()?;
            let v2 = kv2
                .narrow(3, hd, hd)?
                .contiguous()?
                .transpose(1, 2)?
                .contiguous()?;
            let a2 = q2
                .flash_attention(&k2, &v2, scale, false)?
                .transpose(1, 2)?
                .contiguous()?
                .reshape([bsz, seq, h_dim])?;
            s = s.add(&linear(&a2, &blk.a2_out_w, Some(&blk.a2_out_b))?)?;

            let h3 = layer_norm(&s, Some(&blk.norm3_w), Some(&blk.norm3_b), 1e-6)?;
            let ffn_out = match &blk.ffn {
                BlockFfn::Dense(ff) => ff.forward(&h3)?,
                BlockFfn::Moe(moe) => moe.forward(&h3)?,
            };
            s = s.add(&ffn_out)?;

            if li < half_depth {
                skips.push(s.clone());
            }
        }

        let sf = layer_norm(&s, Some(&self.final_nw), Some(&self.final_nb), 1e-6)?
            .narrow(1, 1, n_lat)?
            .contiguous()?;
        linear(&sf, &self.final_w, Some(&self.final_b))
    }
}
