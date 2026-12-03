//! `Kandinsky6SRTransformer3DModel` — DiT видео-SR (32 блока, d = 1792,
//! 28 голов × 64), без текста:
//! - вход `[T, h, w, 129]` = шумный латент 64 + якорь 64 + маска 1 → `Linear`;
//! - токены переставлены «фрактально»: блоки 8×8 в кадре идут подряд по 64
//!   токена, внимание NABLA — разреженное по этим блокам (окно STA плюс блоки,
//!   набирающие 80 % массы softmax средних q/k);
//! - AdaLN от времени: `Timesteps(1792, cos/sin) → MLP → +pooled_bias`, модуляции
//!   блоков и выхода — `Linear(SiLU(temb))` в F32 (считаются на хосте и
//!   кэшируются по t: шагов всего два);
//! - RoPE пар по осям t/h/w = 16/24/24, позиции h/w делятся на 2 (`scale_factor`);
//! - выход `[T, h, w, 640]` — 10 предсказаний сетки π-Flow по 64 канала.

use std::collections::HashMap;
use std::sync::Mutex;

use rayon::prelude::*;
use synaptix_core::{
    device::Device,
    dtype::DType,
    error::{Result, SynaptixError},
    tensor::Tensor,
};
use synaptix_nn::linear::Linear;
use synaptix_nn::module::Module;

use crate::config::DitConfig;

const LN_EPS: f32 = 1e-5;
const QK_EPS: f32 = f32::EPSILON;
/// Сторона блока NABLA в токенах.
pub const FRACTAL: usize = 8;

type Get<'a> = dyn Fn(&str, DType) -> Result<Tensor> + 'a;

fn lin(g: &Get<'_>, name: &str, dt: DType, bias: bool) -> Result<Linear> {
    let w = g(&format!("{name}.weight"), dt)?;
    let b = if bias { Some(g(&format!("{name}.bias"), dt)?) } else { None };
    Linear::new(w, b)
}

/// Линейный слой на хосте в F32 (модуляции): `W [out, in]`, `b [out]`.
struct HostLinear {
    w: Vec<f32>,
    b: Vec<f32>,
    out: usize,
    inp: usize,
}

impl HostLinear {
    fn load(g: &Get<'_>, name: &str) -> Result<Self> {
        let w = g(&format!("{name}.weight"), DType::F32)?.to_device(Device::Cpu)?;
        let (out, inp) = (w.dims()[0], w.dims()[1]);
        let b = g(&format!("{name}.bias"), DType::F32)?.to_device(Device::Cpu)?;
        Ok(Self { w: w.flatten_all()?.to_vec1::<f32>()?, b: b.flatten_all()?.to_vec1::<f32>()?, out, inp })
    }

    fn apply(&self, x: &[f32]) -> Vec<f32> {
        (0..self.out)
            .into_par_iter()
            .map(|r| self.b[r] + self.w[r * self.inp..(r + 1) * self.inp].iter().zip(x).map(|(w, v)| w * v).sum::<f32>())
            .collect()
    }
}

fn silu(v: &[f32]) -> Vec<f32> {
    v.iter().map(|&x| x / (1.0 + (-x).exp())).collect()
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
    modulation: HostLinear,
}

/// Модуляции одного шага `t` на устройстве: по блоку 6 векторов F32 `[d]`
/// (shift, scale, gate внимания, затем FF) и выходные (shift, scale).
struct Mods {
    blocks: Vec<[Tensor; 6]>,
    out: [Tensor; 2],
}

pub struct VsrDit {
    cfg: DitConfig,
    device: Device,
    dtype: DType,
    embed: Linear,
    time_1: HostLinear,
    time_2: HostLinear,
    pooled_bias: Vec<f32>,
    blocks: Vec<Block>,
    out_mod: HostLinear,
    out: Linear,
    mods: Mutex<HashMap<u32, std::sync::Arc<Mods>>>,
}

impl VsrDit {
    pub fn load(g: &Get<'_>, cfg: &DitConfig, device: Device, dtype: DType) -> Result<Self> {
        let blocks = (0..cfg.num_blocks)
            .map(|i| {
                let p = format!("visual_transformer_blocks.{i}");
                let a = format!("{p}.self_attention");
                Ok(Block {
                    q: lin(g, &format!("{a}.to_query"), dtype, true)?,
                    k: lin(g, &format!("{a}.to_key"), dtype, true)?,
                    v: lin(g, &format!("{a}.to_value"), dtype, true)?,
                    o: lin(g, &format!("{a}.out_layer"), dtype, true)?,
                    norm_q: g(&format!("{a}.query_norm.weight"), DType::F32)?,
                    norm_k: g(&format!("{a}.key_norm.weight"), DType::F32)?,
                    ff_in: lin(g, &format!("{p}.feed_forward.net.0.proj"), dtype, false)?,
                    ff_out: lin(g, &format!("{p}.feed_forward.net.2"), dtype, false)?,
                    modulation: HostLinear::load(g, &format!("{p}.visual_modulation.out_layer"))?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let host = |n: &str| -> Result<Vec<f32>> { g(n, DType::F32)?.to_device(Device::Cpu)?.flatten_all()?.to_vec1::<f32>() };
        Ok(Self {
            cfg: cfg.clone(),
            device,
            dtype,
            embed: lin(g, "visual_embeddings.in_layer", dtype, true)?,
            time_1: HostLinear::load(g, "time_embeddings.timestep_embedder.linear_1")?,
            time_2: HostLinear::load(g, "time_embeddings.timestep_embedder.linear_2")?,
            pooled_bias: host("pooled_bias")?,
            blocks,
            out_mod: HostLinear::load(g, "out_layer.modulation.out_layer")?,
            out: lin(g, "out_layer.out_layer", dtype, true)?,
            mods: Mutex::new(HashMap::new()),
        })
    }

    pub fn config(&self) -> &DitConfig {
        &self.cfg
    }

    /// `temb = MLP([cos, sin](t·f)) + pooled_bias`, `f_i = exp(−ln 10⁴·i/half)`.
    fn temb(&self, t: f32) -> Vec<f32> {
        let half = self.cfg.model_dim / 2;
        let mut e = vec![0f32; 2 * half];
        for i in 0..half {
            let f = (-(10000f32).ln() * i as f32 / half as f32).exp();
            let a = t * f;
            e[i] = a.cos();
            e[half + i] = a.sin();
        }
        let h = silu(&self.time_1.apply(&e));
        let mut out = self.time_2.apply(&h);
        for (o, b) in out.iter_mut().zip(&self.pooled_bias) {
            *o += b;
        }
        out
    }

    fn mods(&self, t: f32) -> Result<std::sync::Arc<Mods>> {
        let key = t.to_bits();
        if let Some(m) = self.mods.lock().unwrap().get(&key) {
            return Ok(m.clone());
        }
        let d = self.cfg.model_dim;
        let st = silu(&self.temb(t));
        let vecs = |v: &[f32], n: usize| -> Result<Vec<Tensor>> {
            (0..n).map(|j| Tensor::from_vec(v[j * d..(j + 1) * d].to_vec(), vec![d], self.device)).collect()
        };
        let blocks = self
            .blocks
            .iter()
            .map(|b| {
                let v = vecs(&b.modulation.apply(&st), 6)?;
                Ok([v[0].clone(), v[1].clone(), v[2].clone(), v[3].clone(), v[4].clone(), v[5].clone()])
            })
            .collect::<Result<Vec<_>>>()?;
        let o = vecs(&self.out_mod.apply(&st), 2)?;
        let m = std::sync::Arc::new(Mods { blocks, out: [o[0].clone(), o[1].clone()] });
        self.mods.lock().unwrap().insert(key, m.clone());
        Ok(m)
    }

    /// Таблицы RoPE пар `[1, S, 1, hd]` во «фрактальном» порядке токенов.
    fn rope(&self, t: usize, h: usize, w: usize) -> Result<(Tensor, Tensor)> {
        let axes = self.cfg.axes_dims;
        let sf = self.cfg.rope_scale;
        let hd: usize = axes.iter().sum();
        let freqs: Vec<Vec<f32>> = axes.iter().map(|&a| (0..a / 2).map(|j| (-(10000f32).ln() * j as f32 / (a / 2) as f32).exp()).collect()).collect();
        let s = t * h * w;
        let mut cos = vec![0f32; s * hd];
        let mut sin = vec![0f32; s * hd];
        for (row, (ti, hi, wi)) in fractal_positions(t, h, w).enumerate() {
            let pos = [ti as f32, hi as f32, wi as f32];
            let mut col = 0;
            for ax in 0..3 {
                for (j, f) in freqs[ax].iter().enumerate() {
                    let a = pos[ax] * f / sf[ax];
                    let (c, sn) = (a.cos(), a.sin());
                    cos[row * hd + col + 2 * j] = c;
                    cos[row * hd + col + 2 * j + 1] = c;
                    sin[row * hd + col + 2 * j] = sn;
                    sin[row * hd + col + 2 * j + 1] = sn;
                }
                col += axes[ax];
            }
        }
        Ok((Tensor::from_vec(cos, vec![1, s, 1, hd], self.device)?, Tensor::from_vec(sin, vec![1, s, 1, hd], self.device)?))
    }

    /// Предсказание по входу `[T, h, w, 129]` (тип модели) при времени `t`
    /// (шкала 0..1000) → `[T, h, w, out]` F32.
    pub fn forward(&self, x: &Tensor, t: f32) -> Result<Tensor> {
        let cfg = &self.cfg;
        let dd = x.dims().to_vec();
        let (tt, hh, ww) = (dd[0], dd[1], dd[2]);
        if hh % FRACTAL != 0 || ww % FRACTAL != 0 {
            return Err(SynaptixError::Unsupported("kandinsky-vsr: сетка токенов не кратна 8"));
        }
        let (d, heads) = (cfg.model_dim, cfg.heads());
        let hd = cfg.head_dim();
        let s = tt * hh * ww;
        let m = self.mods(t)?;
        let (cos, sin) = self.rope(tt, hh, ww)?;
        // В «фрактальный» порядок: [T, H/8, 8, W/8, 8, C] → [T, H/8, W/8, 8, 8, C].
        let xin = to_fractal(x, tt, hh, ww)?;
        let mut h = self.embed.forward(&xin.reshape(vec![1, s, dd[3]])?)?;
        drop(xin);
        let (nt, nh, nw) = (tt, hh / FRACTAL, ww / FRACTAL);
        let nb = nt * nh * nw;
        let win = (cfg.nabla_window[0] / 2, cfg.nabla_window[1] / 2, cfg.nabla_window[2] / 2);
        let scale = 1.0 / (hd as f32).sqrt();
        let mut n1 = h.dit_mod(None, None, None, Some(&m.blocks[0][1]), Some(&m.blocks[0][0]), LN_EPS, false, true)?.1.ok_or_else(|| SynaptixError::Other("dit_mod".into()))?;
        for (bi, b) in self.blocks.iter().enumerate() {
            let mb = &m.blocks[bi];
            let q = b.q.forward(&n1)?.reshape(vec![1, s, heads, hd])?;
            let k = b.k.forward(&n1)?.reshape(vec![1, s, heads, hd])?;
            let v = b.v.forward(&n1)?;
            let q = norm_rope(&q, &b.norm_q, &cos, &sin)?;
            let k = norm_rope(&k, &b.norm_k, &cos, &sin)?;
            // Карта блоков: softmax(среднее q · среднее kᵀ / √d) по блокам ключей.
            let qm = q.reshape(vec![nb, 64, heads, hd])?.to_dtype(DType::F32)?.sum_keepdim(1)?.affine(1.0 / 64.0, 0.0)?;
            let km = k.reshape(vec![nb, 64, heads, hd])?.to_dtype(DType::F32)?.sum_keepdim(1)?.affine(1.0 / 64.0, 0.0)?;
            let qm = qm.reshape(vec![nb, heads, hd])?.permute(vec![1, 0, 2])?.contiguous()?;
            let kt = km.reshape(vec![nb, heads, hd])?.permute(vec![1, 2, 0])?.contiguous()?;
            let p = synaptix_ops::attention::softmax_dim(&qm.matmul(&kt)?.affine(scale, 0.0)?, 2)?;
            let (list, count) = p.nabla_select((nt, nh, nw), win, cfg.nabla_threshold)?;
            drop(p);
            let a = q.reshape(vec![s, d])?.attention_nabla(&k.reshape(vec![s, d])?, &v.reshape(vec![s, d])?, &list, &count, heads, scale)?;
            drop((q, k, v, list, count));
            let a = b.o.forward(&a.reshape(vec![1, s, d])?)?;
            let (x2, n2) = pair(h.dit_mod(Some(&a), Some(&mb[2]), None, Some(&mb[4]), Some(&mb[3]), LN_EPS, true, true)?)?;
            drop(a);
            let f = b.ff_out.forward(&b.ff_in.forward(&n2)?.gelu_exact()?)?;
            drop(n2);
            let (ns, nsh) = match m.blocks.get(bi + 1) {
                Some(nx) => (&nx[1], &nx[0]),
                None => (&m.out[1], &m.out[0]),
            };
            let (x3, nn) = pair(x2.dit_mod(Some(&f), Some(&mb[5]), None, Some(ns), Some(nsh), LN_EPS, true, true)?)?;
            h = x3;
            n1 = nn;
        }
        drop(h);
        let y = self.out.forward(&n1)?.to_dtype(DType::F32)?;
        from_fractal(&y.reshape(vec![s, cfg.out_dim])?, tt, hh, ww)
    }
}

fn pair(t: (Option<Tensor>, Option<Tensor>)) -> Result<(Tensor, Tensor)> {
    match t {
        (Some(a), Some(b)) => Ok((a, b)),
        _ => Err(SynaptixError::Other("dit_mod: нет выхода".into())),
    }
}

/// Позиции (t, h, w) токенов во «фрактальном» порядке.
fn fractal_positions(t: usize, h: usize, w: usize) -> impl Iterator<Item = (usize, usize, usize)> {
    let (nh, nw) = (h / FRACTAL, w / FRACTAL);
    (0..t).flat_map(move |ti| {
        (0..nh).flat_map(move |bh| (0..nw).flat_map(move |bw| (0..FRACTAL).flat_map(move |ih| (0..FRACTAL).map(move |iw| (ti, bh * FRACTAL + ih, bw * FRACTAL + iw)))))
    })
}

fn to_fractal(x: &Tensor, t: usize, h: usize, w: usize) -> Result<Tensor> {
    let c = x.dims()[3];
    x.reshape(vec![t, h / FRACTAL, FRACTAL, w / FRACTAL, FRACTAL, c])?.permute(vec![0, 1, 3, 2, 4, 5])?.contiguous()
}

fn from_fractal(x: &Tensor, t: usize, h: usize, w: usize) -> Result<Tensor> {
    let c = x.dims()[1];
    x.reshape(vec![t, h / FRACTAL, w / FRACTAL, FRACTAL, FRACTAL, c])?.permute(vec![0, 1, 3, 2, 4, 5])?.contiguous()?.reshape(vec![t, h, w, c])
}

fn norm_rope(x: &Tensor, w: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
    if let Some(y) = synaptix_ops::norm::rms_norm_rope_interleaved(x, w, cos, sin, 0, QK_EPS)? {
        return Ok(y);
    }
    let n = synaptix_ops::norm::rms_norm(&x.to_dtype(DType::F32)?, w, QK_EPS)?.to_dtype(x.dtype())?;
    let dd = n.dims().to_vec();
    let xf = n.to_dtype(DType::F32)?;
    let pairs = xf.reshape(vec![dd[0], dd[1], dd[2], dd[3] / 2, 2])?;
    let even = pairs.narrow(4, 0, 1)?.contiguous()?;
    let odd = pairs.narrow(4, 1, 1)?.contiguous()?;
    let rot = Tensor::cat(&[&odd.neg()?, &even], 4)?.contiguous()?.reshape(dd.clone())?;
    xf.broadcast_mul(cos)?.add(&rot.broadcast_mul(sin)?)?.to_dtype(x.dtype())
}
