use synaptix_core::{
    device::Device,
    dtype::DType,
    error::{Result, SynaptixError},
    tensor::Tensor,
};
use synaptix_image_flux2::memory::{self, Slot, Streamable};
use synaptix_image_flux2::source::Weights;
pub use synaptix_image_flux2::transformer::Placement;
use synaptix_nn::module::Module;
use synaptix_nn::quant_linear::QuantLinear;
use synaptix_ops::norm::{layer_norm, rms_norm};

use crate::config::IdeogramConfig;

fn lin(w: &Weights, name: &str, dev: Device, compute: DType, quant: DType, bias: bool) -> Result<QuantLinear> {
    let q = quant.is_quantized() && dev.is_cuda();
    let b = if bias { Some(w.get(&format!("{name}.bias"), dev, compute)?) } else { None };
    if q {
        if let Some(res) = w.get_quant(&format!("{name}.weight"), dev) {
            let qw = res?;
            if qw.dtype() == quant {
                return Ok(QuantLinear::Quant { w: qw, bias: b });
            }
        }
    }
    let raw = w.get(&format!("{name}.weight"), dev, if q { DType::F16 } else { compute })?;
    QuantLinear::build(raw, b, if q { quant } else { compute }, compute)
}

fn lin_cat(w: &Weights, names: &[&str], dev: Device, compute: DType, quant: DType) -> Result<QuantLinear> {
    let q = quant.is_quantized() && dev.is_cuda();
    let keys: Vec<String> = names.iter().map(|n| format!("{n}.weight")).collect();
    let key_refs: Vec<&str> = keys.iter().map(|s| s.as_str()).collect();
    if q {
        if let Some(res) = w.get_quant_cat(&key_refs, dev, quant) {
            return Ok(QuantLinear::Quant { w: res?, bias: None });
        }
    }
    let load_dt = if q { DType::F16 } else { compute };
    let parts: Vec<Tensor> = key_refs.iter().map(|k| w.get(k, dev, load_dt)).collect::<Result<_>>()?;
    let refs: Vec<&Tensor> = parts.iter().collect();
    let cat = Tensor::cat(&refs, 0)?;
    QuantLinear::build(cat, None, if q { quant } else { compute }, compute)
}

fn rms(x: &Tensor, w: &Tensor, eps: f32) -> Result<Tensor> {
    if let Ok(y) = x.rms_norm_fused(w, eps, false) {
        return Ok(y);
    }
    rms_norm(x, w, eps)
}

fn scale_rows(x: &Tensor, scale: &Tensor, zero: &Tensor) -> Result<Tensor> {
    if x.dtype() == scale.dtype() {
        if let Ok(y) = x.fused_mod_row(scale, zero) {
            return Ok(y);
        }
    }
    x.broadcast_mul(&scale.add_scalar(1.0)?)
}

fn gate_add(acc: &Tensor, gate: &Tensor, y: &Tensor) -> Result<Tensor> {
    let d = acc.dims().to_vec();
    let r = synaptix_image_flux2::transformer::gate_add(&acc.reshape((1, d[0], d[1]))?, gate, &y.reshape((1, d[0], d[1]))?)?;
    r.reshape((d[0], d[1]))
}

fn rope(x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
    synaptix_image_flux2::text_encoder::rope(x, cos, sin, x.dims()[2])
}

fn attention(q: &Tensor, k: &Tensor, v: &Tensor) -> Result<Tensor> {
    let d = q.dims().to_vec();
    let (h, s, hd) = (d[0], d[1], d[2]);
    let scale = 1.0 / (hd as f32).sqrt();
    let (q4, k4, v4) = (q.reshape((1, h, s, hd))?, k.reshape((1, h, s, hd))?, v.reshape((1, h, s, hd))?);
    let out = match q4.flash_attention(&k4, &v4, scale, false) {
        Ok(o) => o,
        Err(SynaptixError::Unsupported(_)) | Err(SynaptixError::NonContiguous) => {
            let (qf, kf, vf) = (q4.to_dtype(DType::F32)?, k4.to_dtype(DType::F32)?, v4.to_dtype(DType::F32)?);
            let scores = qf.matmul(&kf.transpose(2, 3)?.contiguous()?)?.mul_scalar(scale)?;
            synaptix_ops::attention::softmax_dim(&scores, 3)?.matmul(&vf)?.to_dtype(q.dtype())?
        }
        Err(e) => return Err(e),
    };
    out.reshape((h, s, hd))?.transpose(0, 1)?.contiguous()?.reshape((s, h * hd))
}

fn swiglu(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    match a.silu_and_mul(b) {
        Ok(y) => Ok(y),
        Err(_) => a.silu()?.mul(b),
    }
}

fn time_embedding(t: f32, dim: usize) -> Vec<f32> {
    let half = dim / 2;
    let freq = ((1e4f64).ln() / (half - 1) as f64) as f32;
    let x = 1e4f32 * t;
    let mut v = vec![0f32; dim];
    for i in 0..half {
        let a = x * (i as f32 * -freq).exp();
        v[i] = a.sin();
        v[half + i] = a.cos();
    }
    v
}

pub type Pos = [u32; 3];

pub fn build_rope(pos: &[Pos], head_dim: usize, theta: f64, sec: [usize; 3], device: Device) -> Result<(Tensor, Tensor)> {
    let half = head_dim / 2;
    let theta32 = theta as f32;
    let inv: Vec<f32> = (0..half).map(|j| 1.0 / theta32.powf((2 * j) as f32 / head_dim as f32)).collect();
    let axis = |j: usize| -> usize {
        if j % 3 == 1 && j < 3 * sec[1] {
            1
        } else if j % 3 == 2 && j < 3 * sec[2] {
            2
        } else {
            0
        }
    };
    let bf = |x: f32| half::bf16::from_f32(x).to_f32();
    let mut cos = vec![0f32; pos.len() * half];
    let mut sin = vec![0f32; pos.len() * half];
    for (s, p) in pos.iter().enumerate() {
        for j in 0..half {
            let a = inv[j] * p[axis(j)] as f32;
            cos[s * half + j] = bf((a as f64).cos() as f32);
            sin[s * half + j] = bf((a as f64).sin() as f32);
        }
    }
    Ok((Tensor::from_vec(cos, (pos.len(), half), device)?, Tensor::from_vec(sin, (pos.len(), half), device)?))
}

struct Block {
    modulation: QuantLinear,
    qkv: QuantLinear,
    to_out: QuantLinear,
    norm_q: Tensor,
    norm_k: Tensor,
    attn_norm1: Tensor,
    attn_norm2: Tensor,
    ffn_norm1: Tensor,
    ffn_norm2: Tensor,
    w13: QuantLinear,
    w2: QuantLinear,
}

impl Streamable for Block {
    fn to_device(&self, dev: Device) -> Result<Self> {
        let l = |x: &QuantLinear| x.to_device(dev);
        let t = |x: &Tensor| x.to_device(dev);
        Ok(Self {
            modulation: l(&self.modulation)?,
            qkv: l(&self.qkv)?,
            to_out: l(&self.to_out)?,
            norm_q: t(&self.norm_q)?,
            norm_k: t(&self.norm_k)?,
            attn_norm1: t(&self.attn_norm1)?,
            attn_norm2: t(&self.attn_norm2)?,
            ffn_norm1: t(&self.ffn_norm1)?,
            ffn_norm2: t(&self.ffn_norm2)?,
            w13: l(&self.w13)?,
            w2: l(&self.w2)?,
        })
    }
}

pub fn activation_bytes(cfg: &IdeogramConfig, tokens: usize) -> usize {
    let (d, m) = (cfg.hidden(), cfg.intermediate);
    tokens * 2 * (8 * d + 3 * m) + (512 << 20)
}

fn block_bytes(cfg: &IdeogramConfig, quant: DType) -> usize {
    let p = cfg.block_params();
    match quant {
        DType::NVFP4 => p / 2 + p / 16,
        DType::MXFP8 => p + p / 32,
        _ => 2 * p,
    }
}

impl Block {
    fn load(w: &Weights, idx: usize, dev: Device, compute: DType, quant: DType) -> Result<Self> {
        let p = format!("layers.{idx}");
        let t = |n: &str| w.get(&format!("{p}.{n}"), dev, compute);
        let q = |n: &str| lin(w, &format!("{p}.{n}"), dev, compute, quant, false);
        let q_name = format!("{p}.attention.to_q");
        let k_name = format!("{p}.attention.to_k");
        let v_name = format!("{p}.attention.to_v");
        let w1_name = format!("{p}.feed_forward.w1");
        let w3_name = format!("{p}.feed_forward.w3");
        Ok(Self {
            modulation: lin(w, &format!("{p}.adaln_modulation"), dev, compute, compute, true)?,
            qkv: lin_cat(w, &[&q_name, &k_name, &v_name], dev, compute, quant)?,
            to_out: q("attention.to_out.0")?,
            norm_q: t("attention.norm_q.weight")?,
            norm_k: t("attention.norm_k.weight")?,
            attn_norm1: t("attention_norm1.weight")?,
            attn_norm2: t("attention_norm2.weight")?,
            ffn_norm1: t("ffn_norm1.weight")?,
            ffn_norm2: t("ffn_norm2.weight")?,
            w13: lin_cat(w, &[&w1_name, &w3_name], dev, compute, quant)?,
            w2: q("feed_forward.w2")?,
        })
    }

    fn forward(&self, c: &Ctx<'_>, x: &Tensor) -> Result<Tensor> {
        let cfg = c.cfg;
        let (h, hd, eps) = (cfg.num_heads, cfg.head_dim, cfg.norm_eps);
        let s = x.dims()[0];
        let d = cfg.hidden();
        let dt = x.dtype();
        let m = self.modulation.forward(c.adaln)?;
        let scale_msa = m.narrow(1, 0, d)?;
        let gate_msa_raw = m.narrow(1, d, d)?;
        let scale_mlp = m.narrow(1, 2 * d, d)?;
        let gate_mlp_raw = m.narrow(1, 3 * d, d)?;

        let fast_mxfp8 = x.device().is_cuda()
            && matches!(dt, DType::BF16 | DType::F16)
            && self.qkv.quant_dtype() == Some(DType::MXFP8)
            && self.w13.quant_dtype() == Some(DType::MXFP8)
            && self.w2.quant_dtype() == Some(DType::MXFP8)
            && hd == 256;

        if fast_mxfp8 {
            let (pq, sc) = x.rms_w_scale_quant_mxfp8(&self.attn_norm1, &scale_msa, eps)?;
            let mut qkv = self.qkv.forward_prequant(&pq, &sc, s, dt)?;
            drop((pq, sc));
            qkv.qkv_qk_norm_rope_inplace(&self.norm_q, &self.norm_k, c.cos, c.sin, s, h, hd, 1e-5)?;
            let qkv5 = qkv.reshape((1, s, 3, h, hd))?;
            let q = qkv5.narrow(2, 0, 1)?.squeeze(2)?;
            let k = qkv5.narrow(2, 1, 1)?.squeeze(2)?;
            let v = qkv5.narrow(2, 2, 1)?.squeeze(2)?;
            let a = q.flash_attention_bshd(&k, &v, 1.0 / (hd as f32).sqrt(), false)?.reshape((s, d))?;
            drop((q, k, v, qkv5, qkv));
            let o = self.to_out.forward(&a)?;
            drop(a);
            let (x_mid, next) = x.rms_gate_res_rms_mod_quant_mxfp8(
                &o,
                &self.attn_norm2,
                &gate_msa_raw,
                Some((&self.ffn_norm1, &scale_mlp)),
                eps,
            )?;
            drop(o);
            let (mpq, msc) = next.unwrap();
            let gu = self.w13.forward_prequant(&mpq, &msc, s, dt)?;
            drop((mpq, msc));
            let (fpq, fsc) = gu.silu_mul_quant_mxfp8()?;
            drop(gu);
            let f = self.w2.forward_prequant(&fpq, &fsc, s, dt)?;
            drop((fpq, fsc));
            let (x_out, _) = x_mid.rms_gate_res_rms_mod_quant_mxfp8(&f, &self.ffn_norm2, &gate_mlp_raw, None, eps)?;
            return Ok(x_out);
        }

        let (scale_msa, gate_msa, scale_mlp, gate_mlp) = (
            scale_msa.contiguous()?,
            gate_msa_raw.contiguous()?.tanh()?,
            scale_mlp.contiguous()?,
            gate_mlp_raw.contiguous()?.tanh()?,
        );
        let n = scale_rows(&rms(x, &self.attn_norm1, eps)?, &scale_msa, c.zero)?;
        let qkv = self.qkv.forward(&n)?;
        drop(n);
        let q_raw = qkv.narrow(1, 0, d)?.contiguous()?;
        let k_raw = qkv.narrow(1, d, d)?.contiguous()?;
        let v_raw = qkv.narrow(1, 2 * d, d)?.contiguous()?;
        drop(qkv);
        let heads = |t: &Tensor, w: &Tensor| -> Result<Tensor> {
            rms(&t.reshape((s, h, hd))?, w, 1e-5)?.transpose(0, 1)?.contiguous()
        };
        let q = rope(&heads(&q_raw, &self.norm_q)?, c.cos, c.sin)?;
        let k = rope(&heads(&k_raw, &self.norm_k)?, c.cos, c.sin)?;
        let v = v_raw.reshape((s, h, hd))?.transpose(0, 1)?.contiguous()?;
        drop((q_raw, k_raw, v_raw));
        let a = attention(&q, &k, &v)?;
        drop((q, k, v));
        let o = self.to_out.forward(&a)?;
        drop(a);
        let x = gate_add(x, &gate_msa, &rms(&o, &self.attn_norm2, eps)?)?;
        drop(o);

        let n = scale_rows(&rms(&x, &self.ffn_norm1, eps)?, &scale_mlp, c.zero)?;
        let gu = self.w13.forward(&n)?;
        drop(n);
        let inter = cfg.intermediate;
        let g = gu.narrow(1, 0, inter)?.contiguous()?;
        let u = gu.narrow(1, inter, inter)?.contiguous()?;
        drop(gu);
        let f = self.w2.forward(&swiglu(&g, &u)?)?;
        drop((g, u));
        gate_add(&x, &gate_mlp, &rms(&f, &self.ffn_norm2, eps)?)
    }
}

struct Ctx<'a> {
    cfg: &'a IdeogramConfig,
    adaln: &'a Tensor,
    zero: &'a Tensor,
    cos: &'a Tensor,
    sin: &'a Tensor,
}

pub struct Inputs<'a> {
    pub text: &'a Tensor,
    pub refs: Option<&'a Tensor>,
    pub latent: &'a Tensor,
    pub cos: &'a Tensor,
    pub sin: &'a Tensor,
}

pub struct IdeogramTransformer {
    cfg: IdeogramConfig,
    device: Device,
    compute: DType,
    quant: DType,
    input_proj: QuantLinear,
    ref_latent_proj: QuantLinear,
    llm_cond_norm: Tensor,
    llm_cond_proj: QuantLinear,
    t_in: QuantLinear,
    t_out: QuantLinear,
    adaln_proj: QuantLinear,
    img_ind: [Tensor; 2],
    ref_ind: [Tensor; 2],
    blocks: Vec<Slot<Block>>,
    final_mod: QuantLinear,
    final_linear: QuantLinear,
}

impl IdeogramTransformer {
    pub fn load(
        w: &Weights,
        cfg: &IdeogramConfig,
        device: Device,
        compute: DType,
        quant: DType,
        placement: Placement,
        tokens: usize,
    ) -> Result<Self> {
        let cuda = device.is_cuda();
        let quant = if cuda { w.stored_quant().unwrap_or(quant) } else { compute };
        let _g = synaptix_core::device::cuda::WeightsAllocGuard::for_device(device);
        let dense = |n: &str| lin(w, n, device, compute, compute, true);
        let q_ctx = if quant.is_quantized() { DType::MXFP8 } else { compute };
        let ind = |n: &str| -> Result<[Tensor; 2]> {
            let t = w.get(n, device, compute)?;
            Ok([t.narrow(0, 0, 1)?.contiguous()?, t.narrow(0, 1, 1)?.contiguous()?])
        };
        let blk = block_bytes(cfg, quant);
        let reserve = activation_bytes(cfg, tokens) + 2 * blk + memory::DESKTOP_MARGIN;
        let mut first_host = match placement {
            Placement::Stream if cuda => Some(0),
            _ => None,
        };
        let mut blocks = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            if cuda && first_host.is_none() && placement == Placement::Auto && memory::free_vram(device) < reserve + blk {
                memory::release_pools(device);
                if memory::free_vram(device) < reserve + blk {
                    first_host = Some(i);
                    eprintln!(
                        "[ideogram] VRAM: блоки {i}..{} ({:.1} ГБ) — с хоста (свободно {:.1} ГБ, запас {:.1} ГБ)",
                        cfg.num_layers,
                        ((cfg.num_layers - i) * blk) as f64 / 1e9,
                        memory::free_vram(device) as f64 / 1e9,
                        reserve as f64 / 1e9
                    );
                }
            }
            let host = first_host.is_some_and(|f| i >= f);
            blocks.push(Slot::place(device, host, || Block::load(w, i, device, compute, quant))?);
        }
        Ok(Self {
            cfg: cfg.clone(),
            device,
            compute,
            quant,
            input_proj: dense("input_proj")?,
            ref_latent_proj: dense("ref_latent_proj")?,
            llm_cond_norm: w.get("llm_cond_norm.weight", device, compute)?,
            llm_cond_proj: lin(w, "llm_cond_proj", device, compute, q_ctx, true)?,
            t_in: dense("t_embedding.mlp_in")?,
            t_out: dense("t_embedding.mlp_out")?,
            adaln_proj: dense("adaln_proj")?,
            img_ind: ind("embed_image_indicator.weight")?,
            ref_ind: ind("reference_latent_indicator.weight")?,
            blocks,
            final_mod: dense("final_layer.adaln_modulation")?,
            final_linear: dense("final_layer.linear")?,
        })
    }

    pub fn config(&self) -> &IdeogramConfig {
        &self.cfg
    }

    pub fn device(&self) -> Device {
        self.device
    }

    pub fn compute_dtype(&self) -> DType {
        self.compute
    }

    pub fn quant(&self) -> DType {
        self.quant
    }

    pub fn residency(&self) -> (usize, usize) {
        let dev = self.blocks.iter().filter(|s| matches!(s, Slot::Device(_))).count();
        (dev, self.blocks.len() - dev)
    }

    fn adaln_input(&self, t: f32) -> Result<Tensor> {
        let dt = self.compute;
        let t = match dt {
            DType::BF16 => half::bf16::from_f32(t).to_f32(),
            DType::F16 => half::f16::from_f32(t).to_f32(),
            _ => t,
        };
        let d = self.cfg.hidden();
        let e = Tensor::from_vec(time_embedding(t, d), (1, d), self.device)?.to_dtype(dt)?;
        let e = self.t_out.forward(&self.t_in.forward(&e)?.silu()?)?;
        self.adaln_proj.forward(&e)?.silu()
    }

    pub fn prepare_static(&self, text: &Tensor, refs: Option<&Tensor>) -> Result<Tensor> {
        let dt = self.compute;
        let txt = self.llm_cond_proj.forward(&rms(&text.to_dtype(dt)?, &self.llm_cond_norm, 1e-6)?)?;
        let txt = txt.broadcast_add(&self.img_ind[0])?.broadcast_add(&self.ref_ind[0])?;
        if let Some(r) = refs {
            let r = self.ref_latent_proj.forward(&r.to_dtype(dt)?)?;
            let r = r.broadcast_add(&self.img_ind[0])?.broadcast_add(&self.ref_ind[1])?;
            Tensor::cat(&[&txt, &r], 0)
        } else {
            Ok(txt)
        }
    }

    pub fn forward_prepared(&self, t: f32, static_prefix: &Tensor, latent: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
        let dt = self.compute;
        let adaln = self.adaln_input(t)?;
        let zero = Tensor::zeros((1, self.cfg.hidden()), dt, self.device)?;
        let out = self.input_proj.forward(&latent.to_dtype(dt)?)?;
        let out = out.broadcast_add(&self.img_ind[1])?.broadcast_add(&self.ref_ind[0])?;
        let lo = out.dims()[0];
        let mut x = Tensor::cat(&[static_prefix, &out], 0)?;
        drop(out);
        let total = x.dims()[0];
        if cos.dims()[0] != total {
            return Err(SynaptixError::Other(format!(
                "ideogram: таблица RoPE на {} токенов, последовательность {total}",
                cos.dims()[0]
            )));
        }
        let ctx = Ctx { cfg: &self.cfg, adaln: &adaln, zero: &zero, cos, sin };
        memory::for_each_streamed(&self.blocks, self.device, |_, b| {
            x = b.forward(&ctx, &x)?;
            Ok(())
        })?;
        let x = x.narrow(0, total - lo, lo)?.contiguous()?;
        let scale = self.final_mod.forward(&adaln.silu()?)?;
        let n = scale_rows(&layer_norm(&x, None, None, 1e-6)?.to_dtype(dt)?, &scale, &zero)?;
        self.final_linear.forward(&n)?.to_dtype(DType::F32)
    }

    pub fn forward(&self, t: f32, inp: &Inputs<'_>) -> Result<Tensor> {
        let prefix = self.prepare_static(inp.text, inp.refs)?;
        self.forward_prepared(t, &prefix, inp.latent, inp.cos, inp.sin)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn time_embedding_layout() {
        let v = time_embedding(0.0, 8);
        assert_eq!(v, vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]);
        let v = time_embedding(1e-4, 8);
        assert!((v[0] - 1f32.sin()).abs() < 1e-6 && (v[4] - 1f32.cos()).abs() < 1e-6);
    }

    #[test]
    fn rope_axes_interleave() {
        let (cos, _) = build_rope(&[[0, 5, 9]], 16, 10000.0, [2, 2, 2], Device::Cpu).unwrap();
        let c: Vec<f32> = cos.to_vec1().unwrap_or_else(|_| cos.flatten_all().unwrap().to_vec1().unwrap());
        assert_eq!(c[0], 1.0);
        assert_eq!(c[3], 1.0);
        assert_ne!(c[1], 1.0);
        assert_ne!(c[2], 1.0);
        assert_eq!(c[6], 1.0);
    }
}
