//! `KandinskyImageSRBakedTransformer3DModel` — DiT Kandinsky 5 (50 блоков,
//! 4 млрд параметров) с запечённым нулевым текстом, по
//! `kandinsky_image_sr/baked_transformer.py` и diffusers `transformer_kandinsky.py`:
//! - вход — латент VAE `[16, 128, 128]`, патчи 2×2 → 4096 токенов `Linear(64 → d)`;
//!   порядок признаков патча `(ph, pw, c)`, на выходе — `(c, ph, pw)`;
//! - блок: `LN(x)·(1 + scale) + shift` → внимание (q/k/v/out с bias, RMSNorm
//!   по голове с eps = ε f32, RoPE пар по осям t/h/w = 32/48/48) → `x + gate·y`;
//!   затем вместо кросс-внимания к нулевому тексту — запечённый сдвиг
//!   `xattn_bias_table[t]`; затем FF `Linear → GELU(erf) → Linear` без bias;
//! - модуляции блоков — готовые таблицы по 26 запечённым шагам `t`, время
//!   выходного слоя — `time_embed_table[t]` через `SiLU → Linear(512 → 2d)`.
//!
//! Остаточный поток в BF16, модуляция и нормы — в F32 с одним округлением, как
//! у оригинала под autocast.

use synaptix_core::{
    device::Device,
    dtype::DType,
    error::{Result, SynaptixError},
    tensor::Tensor,
};
use synaptix_image_qwen::source::Weights;
use synaptix_image_qwen::transformer::build_rope;
use synaptix_nn::linear::Linear;
use synaptix_nn::module::Module;
use synaptix_ops::norm::{layer_norm, rms_norm};

use crate::config::DitConfig;

const LN_EPS: f32 = 1e-5;
/// `nn.RMSNorm(eps=None)` берёт `torch.finfo(float32).eps`.
const QK_EPS: f32 = f32::EPSILON;

fn lin(w: &Weights, name: &str, dev: Device, dt: DType, bias: bool) -> Result<Linear> {
    let weight = w.get(&format!("{name}.weight"), dev, dt)?;
    let b = if bias { Some(w.get(&format!("{name}.bias"), dev, dt)?) } else { None };
    Linear::new(weight, b)
}

fn bf16_round(v: f32) -> f32 {
    // round-to-nearest-even, как приведение torch.
    let b = v.to_bits();
    if v.is_nan() {
        return v;
    }
    let r = b.wrapping_add(0x7fff + ((b >> 16) & 1)) & 0xffff_0000;
    f32::from_bits(r)
}

struct Block {
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    norm_q: Tensor,
    norm_k: Tensor,
    ff_in: Linear,
    ff_out: Linear,
    /// `[T, 6d]` F32: `[shift, scale, gate]` внимания, затем FF.
    modulation: Tensor,
    /// `[T, d]` F32.
    xattn_bias: Tensor,
}

impl Block {
    fn load(w: &Weights, i: usize, dev: Device, dt: DType) -> Result<Self> {
        let p = format!("visual_transformer_blocks.{i}");
        let a = format!("{p}.self_attention");
        Ok(Self {
            q: lin(w, &format!("{a}.to_query"), dev, dt, true)?,
            k: lin(w, &format!("{a}.to_key"), dev, dt, true)?,
            v: lin(w, &format!("{a}.to_value"), dev, dt, true)?,
            o: lin(w, &format!("{a}.out_layer"), dev, dt, true)?,
            norm_q: w.get(&format!("{a}.query_norm.weight"), dev, DType::F32)?,
            norm_k: w.get(&format!("{a}.key_norm.weight"), dev, DType::F32)?,
            ff_in: lin(w, &format!("{p}.feed_forward.in_layer"), dev, dt, false)?,
            ff_out: lin(w, &format!("{p}.feed_forward.out_layer"), dev, dt, false)?,
            modulation: w.get(&format!("{p}.visual_modulation_table"), dev, DType::F32)?,
            xattn_bias: w.get(&format!("{p}.xattn_bias_table"), dev, DType::F32)?,
        })
    }

    /// Строка `j` (из 6) модуляции шага `ti` — `[1, 1, d]` F32.
    fn mod_row(&self, ti: usize, j: usize, d: usize) -> Result<Tensor> {
        self.modulation.narrow(0, ti, 1)?.narrow(1, j * d, d)?.contiguous()?.reshape((1, 1, d))
    }
}

/// `(LN(x)·(1 + scale) + shift)` в F32 → тип `dt`.
fn modulate(x: &Tensor, shift: &Tensor, scale: &Tensor, dt: DType) -> Result<Tensor> {
    let n = layer_norm(&x.to_dtype(DType::F32)?, None, None, LN_EPS)?;
    n.broadcast_mul(&scale.add_scalar(1.0)?)?.broadcast_add(shift)?.to_dtype(dt)
}

/// `(x + gate·y)` в F32 → тип `x`.
fn gated_add(x: &Tensor, gate: &Tensor, y: &Tensor) -> Result<Tensor> {
    x.to_dtype(DType::F32)?.add(&y.to_dtype(DType::F32)?.broadcast_mul(gate)?)?.to_dtype(x.dtype())
}

fn apply_rope(x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
    match x.rope_interleaved_fused(cos, sin) {
        Ok(out) => return Ok(out),
        Err(SynaptixError::Unsupported(_)) | Err(SynaptixError::NonContiguous) => {}
        Err(e) => return Err(e),
    }
    let dd = x.dims();
    let (b, s, h, d) = (dd[0], dd[1], dd[2], dd[3]);
    let xf = x.to_dtype(DType::F32)?;
    let pairs = xf.reshape((b, s, h, d / 2, 2))?;
    let even = pairs.narrow(4, 0, 1)?.contiguous()?;
    let odd = pairs.narrow(4, 1, 1)?.contiguous()?;
    let rot = Tensor::cat(&[&odd.neg()?, &even], 4)?.contiguous()?.reshape((b, s, h, d))?;
    xf.broadcast_mul(cos)?.add(&rot.broadcast_mul(sin)?)?.to_dtype(x.dtype())
}

/// RMSNorm по голове + RoPE: `[1, S, H, D]`.
fn norm_rope(x: &Tensor, w: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
    if let Some(y) = synaptix_ops::norm::rms_norm_rope_interleaved(x, w, cos, sin, 0, QK_EPS)? {
        return Ok(y);
    }
    let n = rms_norm(&x.to_dtype(DType::F32)?, w, QK_EPS)?.to_dtype(x.dtype())?;
    apply_rope(&n, cos, sin)
}

/// Слитые ядра DiT (`dit_mod`): BF16/F16 на карте; `KSR_FUSED=0` — прежний путь.
fn fused_on(x: &Tensor) -> bool {
    x.device().is_cuda() && matches!(x.dtype(), DType::BF16 | DType::F16) && std::env::var("KSR_FUSED").as_deref() != Ok("0")
}

fn attend(q: &Tensor, k: &Tensor, v: &Tensor) -> Result<Tensor> {
    let scale = 1.0 / (q.dims()[3] as f32).sqrt();
    if q.device().is_cuda() && matches!(q.dtype(), DType::BF16 | DType::F16) {
        match q.flash_attention(k, v, scale, false) {
            Ok(o) => return Ok(o),
            Err(SynaptixError::Unsupported(_)) | Err(SynaptixError::NonContiguous) => {}
            Err(e) => return Err(e),
        }
    }
    let f = |t: &Tensor| t.to_dtype(DType::F32)?.contiguous();
    synaptix_ops::attention::softmax::scaled_dot_attention(&f(q)?, &f(k)?, &f(v)?, scale, None)?.to_dtype(q.dtype())
}

pub struct KandinskyDit {
    cfg: DitConfig,
    device: Device,
    dtype: DType,
    embed: Linear,
    blocks: Vec<Block>,
    out_mod_w: Vec<f32>,
    out_mod_b: Vec<f32>,
    out: Linear,
    time_embed: Vec<f32>,
}

impl KandinskyDit {
    pub fn load(w: &Weights, cfg: &DitConfig, dev: Device, dt: DType) -> Result<Self> {
        let blocks = (0..cfg.num_visual_blocks).map(|i| Block::load(w, i, dev, dt)).collect::<Result<Vec<_>>>()?;
        let host = |n: &str| -> Result<Vec<f32>> { w.get(n, Device::Cpu, DType::F32)?.flatten_all()?.to_vec1::<f32>() };
        Ok(Self {
            cfg: cfg.clone(),
            device: dev,
            dtype: dt,
            embed: lin(w, "visual_embeddings.in_layer", dev, dt, true)?,
            blocks,
            out_mod_w: host("out_layer.modulation.out_layer.weight")?,
            out_mod_b: host("out_layer.modulation.out_layer.bias")?,
            out: lin(w, "out_layer.out_layer", dev, dt, true)?,
            time_embed: host("time_embed_table")?,
        })
    }

    pub fn config(&self) -> &DitConfig {
        &self.cfg
    }

    /// `[shift, scale]` выходного слоя для шага `ti`: `SiLU(time) → Linear` как
    /// под autocast BF16 (входы и веса округлены до BF16, сумма в F32, выход BF16).
    fn out_modulation(&self, ti: usize) -> Result<(Tensor, Tensor)> {
        let (td, d) = (self.cfg.time_dim, self.cfg.model_dim);
        let te = &self.time_embed[ti * td..(ti + 1) * td];
        let act: Vec<f32> = te.iter().map(|&x| bf16_round(x / (1.0 + (-x).exp()))).collect();
        let mut out = vec![0f32; 2 * d];
        for (r, o) in out.iter_mut().enumerate() {
            let row = &self.out_mod_w[r * td..(r + 1) * td];
            let s: f32 = row.iter().zip(&act).map(|(w, a)| bf16_round(*w) * a).sum();
            *o = bf16_round(s + bf16_round(self.out_mod_b[r]));
        }
        let shift = Tensor::from_vec(out[..d].to_vec(), (1, 1, d), self.device)?;
        let scale = Tensor::from_vec(out[d..].to_vec(), (1, 1, d), self.device)?;
        Ok((shift, scale))
    }

    /// Предсказание скорости потока по латенту `[1, C, H, W]` (F32) для шага с
    /// индексом `ti` → `[1, C, H, W]` F32.
    pub fn forward(&self, latent: &Tensor, ti: usize) -> Result<Tensor> {
        let cfg = &self.cfg;
        let ld = latent.dims();
        let (c, hh, ww) = (ld[1], ld[2], ld[3]);
        let (ph, pw) = (cfg.patch_size[1], cfg.patch_size[2]);
        let (gh, gw) = (hh / ph, ww / pw);
        let s = gh * gw;
        let d = cfg.model_dim;

        // [C, gh, ph, gw, pw] → [gh, gw, ph, pw, C] → [1, S, ph·pw·C].
        let patches = latent
            .reshape(vec![c, gh, ph, gw, pw])?
            .permute([1, 3, 2, 4, 0])?
            .contiguous()?
            .reshape((1, s, ph * pw * c))?
            .to_dtype(self.dtype)?;
        let mut x = self.embed.forward(&patches)?;
        drop(patches);

        let pos: Vec<[i32; 3]> = (0..gh).flat_map(|h| (0..gw).map(move |w| [0, h as i32, w as i32])).collect();
        let (cos, sin) = build_rope(&pos, &cfg.axes_dims, self.device)?;

        if fused_on(&x) {
            let n = self.blocks_fused(x, ti, &cos, &sin, s)?;
            return self.finish(&n, gh, gw, hh, ww);
        }
        for b in &self.blocks {
            let (sh1, sc1, g1) = (b.mod_row(ti, 0, d)?, b.mod_row(ti, 1, d)?, b.mod_row(ti, 2, d)?);
            let n1 = modulate(&x, &sh1, &sc1, self.dtype)?;
            let a = self.attention(b, &n1, &cos, &sin, s)?;
            drop(n1);
            x = gated_add(&x, &g1, &a)?;
            drop(a);
            let bias = b.xattn_bias.narrow(0, ti, 1)?.contiguous()?.reshape((1, 1, d))?;
            x = x.to_dtype(DType::F32)?.broadcast_add(&bias)?.to_dtype(self.dtype)?;

            let (sh2, sc2, g2) = (b.mod_row(ti, 3, d)?, b.mod_row(ti, 4, d)?, b.mod_row(ti, 5, d)?);
            let n2 = modulate(&x, &sh2, &sc2, self.dtype)?;
            let f = self.feed_forward(b, &n2)?;
            drop(n2);
            x = gated_add(&x, &g2, &f)?;
        }

        let (shift, scale) = self.out_modulation(ti)?;
        let n = modulate(&x, &shift, &scale, self.dtype)?;
        drop(x);
        self.finish(&n, gh, gw, hh, ww)
    }

    fn attention(&self, b: &Block, n1: &Tensor, cos: &Tensor, sin: &Tensor, s: usize) -> Result<Tensor> {
        let (heads, hd, d) = (self.cfg.heads(), self.cfg.head_dim(), self.cfg.model_dim);
        let q = b.q.forward(n1)?.reshape((1, s, heads, hd))?;
        let k = b.k.forward(n1)?.reshape((1, s, heads, hd))?;
        let v = b.v.forward(n1)?.reshape((1, s, heads, hd))?;
        let q = norm_rope(&q, &b.norm_q, cos, sin)?;
        let k = norm_rope(&k, &b.norm_k, cos, sin)?;
        // [B, S, H, D] прямо в flash-ядро — без перекладок под [B, H, S, D].
        if q.device().is_cuda() && std::env::var("KSR_BSHD").as_deref() != Ok("0") {
            match q.flash_attention_bshd(&k, &v, 1.0 / (hd as f32).sqrt(), false) {
                Ok(a) => return b.o.forward(&a.reshape((1, s, d))?),
                Err(SynaptixError::Unsupported(_)) | Err(SynaptixError::NonContiguous) => {}
                Err(e) => return Err(e),
            }
        }
        let q = q.transpose(1, 2)?.contiguous()?;
        let k = k.transpose(1, 2)?.contiguous()?;
        let v = v.transpose(1, 2)?.contiguous()?;
        let a = attend(&q, &k, &v)?;
        drop((q, k, v));
        let a = a.transpose(1, 2)?.contiguous()?.reshape((1, s, d))?;
        b.o.forward(&a)
    }

    fn feed_forward(&self, b: &Block, n2: &Tensor) -> Result<Tensor> {
        let h = b.ff_in.forward(n2)?.gelu_exact()?;
        b.ff_out.forward(&h)
    }

    /// Блоки через слитое ядро `dit_mod`: остаток с гейтом, запечённый сдвиг и
    /// LN-модуляция следующей нормы — одним проходом по строке. Возвращает
    /// модулированный вход выходного слоя.
    fn blocks_fused(&self, x: Tensor, ti: usize, cos: &Tensor, sin: &Tensor, s: usize) -> Result<Tensor> {
        let d = self.cfg.model_dim;
        let rows = |b: &Block| -> Result<Vec<Tensor>> { (0..6).map(|j| b.mod_row(ti, j, d)).collect() };
        let pick = |t: (Option<Tensor>, Option<Tensor>)| -> Result<(Tensor, Tensor)> {
            match t {
                (Some(a), Some(b)) => Ok((a, b)),
                _ => Err(SynaptixError::Other("dit_mod: нет выхода".into())),
            }
        };
        let m0 = rows(&self.blocks[0])?;
        let mut n1 = x.dit_mod(None, None, None, Some(&m0[1]), Some(&m0[0]), LN_EPS, false, true)?.1.ok_or_else(|| SynaptixError::Other("dit_mod".into()))?;
        let mut x = x;
        let mut m = m0;
        let (out_shift, out_scale) = self.out_modulation(ti)?;
        for (i, b) in self.blocks.iter().enumerate() {
            let a = self.attention(b, &n1, cos, sin, s)?;
            let bias = b.xattn_bias.narrow(0, ti, 1)?.contiguous()?;
            let (x2, n2) = pick(x.dit_mod(Some(&a), Some(&m[2]), Some(&bias), Some(&m[4]), Some(&m[3]), LN_EPS, true, true)?)?;
            drop(a);
            let f = self.feed_forward(b, &n2)?;
            drop(n2);
            match self.blocks.get(i + 1) {
                Some(next) => {
                    let mn = rows(next)?;
                    let (x3, nn) = pick(x2.dit_mod(Some(&f), Some(&m[5]), None, Some(&mn[1]), Some(&mn[0]), LN_EPS, true, true)?)?;
                    x = x3;
                    n1 = nn;
                    m = mn;
                }
                None => {
                    return x2
                        .dit_mod(Some(&f), Some(&m[5]), None, Some(&out_scale), Some(&out_shift), LN_EPS, false, true)?
                        .1
                        .ok_or_else(|| SynaptixError::Other("dit_mod".into()));
                }
            }
        }
        Err(SynaptixError::Other("kandinsky-sr: нет блоков".into()))
    }

    /// Выходной слой по модулированному входу `[1, S, d]` → латент `[1, C, H, W]` F32.
    fn finish(&self, n: &Tensor, gh: usize, gw: usize, hh: usize, ww: usize) -> Result<Tensor> {
        let cfg = &self.cfg;
        let (ph, pw) = (cfg.patch_size[1], cfg.patch_size[2]);
        let y = self.out.forward(n)?.to_dtype(DType::F32)?;
        // [1, S, C·ph·pw] → [gh, gw, C, ph, pw] → [C, gh, ph, gw, pw].
        let co = cfg.out_visual_dim;
        y.reshape(vec![gh, gw, co, ph, pw])?.permute([2, 0, 3, 1, 4])?.contiguous()?.reshape((1, co, hh, ww))
    }
}

#[cfg(test)]
mod tests {
    use super::bf16_round;

    #[test]
    fn bf16_rounding_is_nearest_even() {
        assert_eq!(bf16_round(1.0), 1.0);
        // 1 + 2^-8 — ровно посередине между 1 и 1 + 2^-7: к чётному (1).
        assert_eq!(bf16_round(1.0 + 1.0 / 256.0), 1.0);
        assert_eq!(bf16_round(1.0 + 3.0 / 256.0), 1.0 + 4.0 / 256.0);
    }
}
