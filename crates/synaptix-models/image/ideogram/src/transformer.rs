//! `Ideogram4_6Transformer` — однопоточный DiT Ideogram 4.6 dev
//! (`modeling_ideogram4_6.py`): текст, референсы и шум — одна
//! последовательность, 34 одинаковых блока.
//!
//! - Вход: у каждого вида токенов своя проекция (`llm_cond_proj` после
//!   RMSNorm по склейке 13 слоёв энкодера, `ref_latent_proj`, `input_proj`)
//!   плюс строки двух таблиц-индикаторов (картинка выхода / референс).
//! - Блок: RMSNorm·(1+scale) → внимание (qk RMSNorm на голову, MRoPE по
//!   осям t/h/w с чередованием частот) → RMSNorm выхода → `x += tanh(gate)·…`;
//!   то же для SwiGLU-MLP. Модуляция — из одной строки времени, без shift.
//! - Выход: LayerNorm без affine · (1 + scale) → линейный слой на 128.
//!
//! Блоки, не влезшие в VRAM (MXFP8 весит ~9,6 ГБ), лежат пиннованной копией
//! на хосте и приезжают на карту по одному, следующий — параллельно счёту.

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

/// Линейный слой: квантуемый вес читается сразу в F16 (квант делается
/// здесь), плотный — в `compute`; bias — если есть в файле.
fn lin(w: &Weights, name: &str, dev: Device, compute: DType, quant: DType, bias: bool) -> Result<QuantLinear> {
    let q = quant.is_quantized() && dev.is_cuda();
    let raw = w.get(&format!("{name}.weight"), dev, if q { DType::F16 } else { compute })?;
    let b = if bias { Some(w.get(&format!("{name}.bias"), dev, compute)?) } else { None };
    QuantLinear::build(raw, b, if q { quant } else { compute }, compute)
}

fn rms(x: &Tensor, w: &Tensor, eps: f32) -> Result<Tensor> {
    if let Ok(y) = x.rms_norm_fused(w, eps, false) {
        return Ok(y);
    }
    rms_norm(x, w, eps)
}

/// `x·(1+scale)` (scale `[1, D]` — строка модуляции).
fn scale_rows(x: &Tensor, scale: &Tensor, zero: &Tensor) -> Result<Tensor> {
    if x.dtype() == scale.dtype() {
        if let Ok(y) = x.fused_mod_row(scale, zero) {
            return Ok(y);
        }
    }
    x.broadcast_mul(&scale.add_scalar(1.0)?)
}

/// `acc + gate·y` по `[S, D]` (gate `[1, D]`) — общий с FLUX.2.
fn gate_add(acc: &Tensor, gate: &Tensor, y: &Tensor) -> Result<Tensor> {
    let d = acc.dims().to_vec();
    let r = synaptix_image_flux2::transformer::gate_add(&acc.reshape((1, d[0], d[1]))?, gate, &y.reshape((1, d[0], d[1]))?)?;
    r.reshape((d[0], d[1]))
}

/// Split-half RoPE по `[H, S, D]` с таблицами `[S, D/2]` (F32) — общий с
/// энкодером FLUX.2.
fn rope(x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
    synaptix_image_flux2::text_encoder::rope(x, cos, sin, x.dims()[2])
}

/// Полное внимание без маски: `[H, S, D]` ×3 → `[S, H·D]`.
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

/// `silu(a)·b`.
fn swiglu(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    match a.silu_and_mul(b) {
        Ok(y) => Ok(y),
        Err(_) => a.silu()?.mul(b),
    }
}

/// Синусоидальный эмбеддинг времени (`_sinusoidal_embedding`, scale 1e4):
/// `cat[sin, cos]`, частоты `exp(−i·ln(1e4)/(half−1))`, всё в f32.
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

/// Координаты токена для MRoPE: `(t, h, w)`.
pub type Pos = [u32; 3];

/// Таблицы cos/sin `[S, D/2]` (F32, значения округлены до BF16 — как
/// `cos.to(h.dtype)` у эталона). Частоты — `inv_freq·pos` в f32; оси
/// чередуются: индекс `j ≡ 1 (mod 3)` при `j < 3·sec[1]` — h, `j ≡ 2` при
/// `j < 3·sec[2]` — w, остальные — t.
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
    to_q: QuantLinear,
    to_k: QuantLinear,
    to_v: QuantLinear,
    to_out: QuantLinear,
    norm_q: Tensor,
    norm_k: Tensor,
    attn_norm1: Tensor,
    attn_norm2: Tensor,
    ffn_norm1: Tensor,
    ffn_norm2: Tensor,
    w1: QuantLinear,
    w2: QuantLinear,
    w3: QuantLinear,
}

impl Streamable for Block {
    fn to_device(&self, dev: Device) -> Result<Self> {
        let l = |x: &QuantLinear| x.to_device(dev);
        let t = |x: &Tensor| x.to_device(dev);
        Ok(Self {
            modulation: l(&self.modulation)?,
            to_q: l(&self.to_q)?,
            to_k: l(&self.to_k)?,
            to_v: l(&self.to_v)?,
            to_out: l(&self.to_out)?,
            norm_q: t(&self.norm_q)?,
            norm_k: t(&self.norm_k)?,
            attn_norm1: t(&self.attn_norm1)?,
            attn_norm2: t(&self.attn_norm2)?,
            ffn_norm1: t(&self.ffn_norm1)?,
            ffn_norm2: t(&self.ffn_norm2)?,
            w1: l(&self.w1)?,
            w2: l(&self.w2)?,
            w3: l(&self.w3)?,
        })
    }
}

/// Пиковые активации прохода в `tokens` токенов (BF16): остаток, норма,
/// q/k/v, выход внимания, gate/up MLP и их произведение — с запасом.
pub fn activation_bytes(cfg: &IdeogramConfig, tokens: usize) -> usize {
    let (d, m) = (cfg.hidden(), cfg.intermediate);
    tokens * 2 * (8 * d + 3 * m) + (512 << 20)
}

/// Байты весов блока в формате `quant`.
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
        Ok(Self {
            // Модуляция — из одной строки времени и прямо масштабирует
            // нормированные активации: плотная (как у FLUX.2).
            modulation: lin(w, &format!("{p}.adaln_modulation"), dev, compute, compute, true)?,
            to_q: q("attention.to_q")?,
            to_k: q("attention.to_k")?,
            to_v: q("attention.to_v")?,
            to_out: q("attention.to_out.0")?,
            norm_q: t("attention.norm_q.weight")?,
            norm_k: t("attention.norm_k.weight")?,
            attn_norm1: t("attention_norm1.weight")?,
            attn_norm2: t("attention_norm2.weight")?,
            ffn_norm1: t("ffn_norm1.weight")?,
            ffn_norm2: t("ffn_norm2.weight")?,
            w1: q("feed_forward.w1")?,
            w2: q("feed_forward.w2")?,
            w3: q("feed_forward.w3")?,
        })
    }

    fn forward(&self, c: &Ctx<'_>, x: &Tensor) -> Result<Tensor> {
        let cfg = c.cfg;
        let (h, hd, eps) = (cfg.num_heads, cfg.head_dim, cfg.norm_eps);
        let s = x.dims()[0];
        let d = cfg.hidden();
        let m = self.modulation.forward(c.adaln)?; // [1, 4D]
        let part = |i: usize| -> Result<Tensor> { m.narrow(1, i * d, d)?.contiguous() };
        let (scale_msa, gate_msa, scale_mlp, gate_mlp) = (part(0)?, part(1)?.tanh()?, part(2)?, part(3)?.tanh()?);

        let n = scale_rows(&rms(x, &self.attn_norm1, eps)?, &scale_msa, c.zero)?;
        let qkv = QuantLinear::forward_many(&n, &[&self.to_q, &self.to_k, &self.to_v])?;
        drop(n);
        let heads = |t: &Tensor, w: &Tensor| -> Result<Tensor> {
            rms(&t.reshape((s, h, hd))?, w, 1e-5)?.transpose(0, 1)?.contiguous()
        };
        let q = rope(&heads(&qkv[0], &self.norm_q)?, c.cos, c.sin)?;
        let k = rope(&heads(&qkv[1], &self.norm_k)?, c.cos, c.sin)?;
        let v = qkv[2].reshape((s, h, hd))?.transpose(0, 1)?.contiguous()?;
        drop(qkv);
        let a = attention(&q, &k, &v)?;
        drop((q, k, v));
        let o = self.to_out.forward(&a)?;
        drop(a);
        let x = gate_add(x, &gate_msa, &rms(&o, &self.attn_norm2, eps)?)?;
        drop(o);

        let n = scale_rows(&rms(&x, &self.ffn_norm1, eps)?, &scale_mlp, c.zero)?;
        let gu = QuantLinear::forward_many(&n, &[&self.w1, &self.w3])?;
        drop(n);
        let f = self.w2.forward(&swiglu(&gu[0], &gu[1])?)?;
        drop(gu);
        gate_add(&x, &gate_mlp, &rms(&f, &self.ffn_norm2, eps)?)
    }
}

/// Общее для всех блоков одного прохода.
struct Ctx<'a> {
    cfg: &'a IdeogramConfig,
    adaln: &'a Tensor,
    zero: &'a Tensor,
    cos: &'a Tensor,
    sin: &'a Tensor,
}

/// Входы одного прохода: текстовое условие, референсы и шумный латент —
/// в этом порядке в последовательности.
pub struct Inputs<'a> {
    /// `[Lt, llm_features_dim]` (compute dtype).
    pub text: &'a Tensor,
    /// `[Lr, ref_in_channels]` (compute dtype).
    pub refs: Option<&'a Tensor>,
    /// `[Lo, in_channels]` (F32).
    pub latent: &'a Tensor,
    /// cos/sin из [`build_rope`] по координатам всей последовательности.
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
    /// Строки индикаторов `[1, D]`: выход 0/1, референс 0/1.
    img_ind: [Tensor; 2],
    ref_ind: [Tensor; 2],
    blocks: Vec<Slot<Block>>,
    final_mod: QuantLinear,
    final_linear: QuantLinear,
}

impl IdeogramTransformer {
    /// Загрузить DiT. `quant` — формат матриц блоков (MXFP8/NVFP4 или
    /// плотный); квантованный файл задаёт формат сам. `tokens` — длина
    /// самого крупного прохода: от неё запас VRAM под активации; блоки сверх
    /// запаса (`Placement::Auto`) уходят пиннованной копией на хост.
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
        // Вход текста — крупная матрица 53248→4608: терпит MXFP8 (NVFP4 —
        // заметно хуже, опыт FLUX.2).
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

    /// Блоков на карте / на хосте.
    pub fn residency(&self) -> (usize, usize) {
        let dev = self.blocks.iter().filter(|s| matches!(s, Slot::Device(_))).count();
        (dev, self.blocks.len() - dev)
    }

    /// Строка времени после `adaln_proj` и SiLU: `[1, adaln_dim]`.
    fn adaln_input(&self, t: f32) -> Result<Tensor> {
        let dt = self.compute;
        // Время приводится к dtype параметров до эмбеддинга (как у эталона).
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

    /// Скорость на токенах латента: `[Lo, in_channels]` F32.
    pub fn forward(&self, t: f32, inp: &Inputs<'_>) -> Result<Tensor> {
        let dt = self.compute;
        let adaln = self.adaln_input(t)?;
        let zero = Tensor::zeros((1, self.cfg.hidden()), dt, self.device)?;

        // Вход: проекция по виду токена + строки индикаторов (в том же
        // порядке сложений, что у эталона).
        let txt = self.llm_cond_proj.forward(&rms(&inp.text.to_dtype(dt)?, &self.llm_cond_norm, 1e-6)?)?;
        let txt = txt.broadcast_add(&self.img_ind[0])?.broadcast_add(&self.ref_ind[0])?;
        let out = self.input_proj.forward(&inp.latent.to_dtype(dt)?)?;
        let out = out.broadcast_add(&self.img_ind[1])?.broadcast_add(&self.ref_ind[0])?;
        let lo = out.dims()[0];
        let mut parts = vec![txt];
        if let Some(r) = inp.refs {
            let r = self.ref_latent_proj.forward(&r.to_dtype(dt)?)?;
            parts.push(r.broadcast_add(&self.img_ind[0])?.broadcast_add(&self.ref_ind[1])?);
        }
        parts.push(out);
        let refs: Vec<&Tensor> = parts.iter().collect();
        let mut x = Tensor::cat(&refs, 0)?;
        drop(parts);
        let total = x.dims()[0];
        if inp.cos.dims()[0] != total {
            return Err(SynaptixError::Other(format!(
                "ideogram: таблица RoPE на {} токенов, последовательность {total}",
                inp.cos.dims()[0]
            )));
        }

        let ctx = Ctx { cfg: &self.cfg, adaln: &adaln, zero: &zero, cos: inp.cos, sin: inp.sin };
        memory::for_each_streamed(&self.blocks, self.device, |_, b| {
            x = b.forward(&ctx, &x)?;
            Ok(())
        })?;
        let x = x.narrow(0, total - lo, lo)?.contiguous()?;
        let scale = self.final_mod.forward(&adaln.silu()?)?;
        let n = scale_rows(&layer_norm(&x, None, None, 1e-6)?.to_dtype(dt)?, &scale, &zero)?;
        self.final_linear.forward(&n)?.to_dtype(DType::F32)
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
        // x = 1, частота первой пары 1.
        assert!((v[0] - 1f32.sin()).abs() < 1e-6 && (v[4] - 1f32.cos()).abs() < 1e-6);
    }

    #[test]
    fn rope_axes_interleave() {
        // head_dim 16 → 8 частот; sec [2,2,2]: h — j=1,4; w — j=2,5; t — прочие.
        let (cos, _) = build_rope(&[[0, 5, 9]], 16, 10000.0, [2, 2, 2], Device::Cpu).unwrap();
        let c: Vec<f32> = cos.to_vec1().unwrap_or_else(|_| cos.flatten_all().unwrap().to_vec1().unwrap());
        assert_eq!(c[0], 1.0); // t = 0
        assert_eq!(c[3], 1.0);
        assert_ne!(c[1], 1.0); // h
        assert_ne!(c[2], 1.0); // w
        assert_eq!(c[6], 1.0);
    }
}
