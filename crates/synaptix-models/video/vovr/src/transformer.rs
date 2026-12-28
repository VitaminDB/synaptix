//! DiT VOVR — Wan-подобный (30 блоков, d = 1536, 12 голов × 128), один шаг при t = 1:
//! временная ветка свёрнута в готовые модуляции при конвертации.
//!
//! Внимание оконно-причинное по времени: кусок из 2 латентов видит себя целиком и
//! 2 латента перед собой. Ключи прошлого куска хранятся до поворота RoPE — он зависит
//! только от разности позиций, поэтому время всегда отсчитывается от начала окна, и
//! длина видео не ограничена таблицей.

use std::collections::HashMap;
use std::sync::Mutex;

use synaptix_core::{
    device::Device,
    dtype::DType,
    error::{Result, SynaptixError},
    tensor::Tensor,
};
use synaptix_nn::{linear::Linear, module::Module};
use synaptix_ops::norm::{layer_norm, rms_norm};

use crate::dino::norm;

type Get<'a> = dyn Fn(&str, DType) -> Result<Tensor> + 'a;

const EPS: f32 = 1e-6;

#[derive(Clone, Debug)]
pub struct DitConfig {
    pub dim: usize,
    pub depth: usize,
    pub heads: usize,
    pub gan_t: f32,
    pub mean: Vec<f32>,
    pub std: Vec<f32>,
    /// Сторона плитки в пикселях (на большей сетке модель мылит).
    pub tile: usize,
}

impl DitConfig {
    pub fn from_json(b: &[u8]) -> crate::Result<Self> {
        let v: serde_json::Value = serde_json::from_slice(b).map_err(|e| crate::VovrError::Config(e.to_string()))?;
        let n = |k: &str| v[k].as_u64().map(|x| x as usize).ok_or_else(|| crate::VovrError::Config(format!("нет `{k}`")));
        let f = |k: &str| -> Vec<f32> { v[k].as_array().map(|a| a.iter().filter_map(|x| x.as_f64()).map(|x| x as f32).collect()).unwrap_or_default() };
        let c = Self {
            dim: n("dim")?,
            depth: n("depth")?,
            heads: n("num_heads")?,
            gan_t: v["gan_t"].as_f64().unwrap_or(1.0) as f32,
            mean: f("latents_mean"),
            std: f("latents_std"),
            tile: n("resolution")?,
        };
        if c.mean.len() != 16 || c.std.len() != 16 || v["chunk_attn_sizes"] != serde_json::json!([CHUNK, CHUNK, 2]) {
            return Err(crate::VovrError::Config("ожидаются 16 каналов латента и куски [2, 2, 2]".into()));
        }
        Ok(c)
    }
}

/// Латентов в куске; столько же видно в прошлом.
pub const CHUNK: usize = 2;

struct Attn {
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    nq: Tensor,
    nk: Tensor,
}

struct Block {
    sa: Attn,
    ca: Attn,
    norm3: (Tensor, Tensor),
    fc1: Linear,
    fc2: Linear,
    /// (сдвиг, множитель, вентиль) внимания, затем FF.
    m: Vec<Tensor>,
}

/// Кэш плитки: ключи (без RoPE) и значения прошлого куска по блокам.
#[derive(Default, Clone)]
pub struct KvCache {
    kv: Vec<(Tensor, Tensor)>,
    frames: usize,
}

impl KvCache {
    pub fn to_device(&self, d: Device) -> Result<Self> {
        let kv = self.kv.iter().map(|(k, v)| Ok((k.to_device(d)?, v.to_device(d)?))).collect::<Result<Vec<_>>>()?;
        Ok(Self { kv, frames: self.frames })
    }
}

pub struct Dit {
    pub cfg: DitConfig,
    device: Device,
    dtype: DType,
    patch: Linear,
    ctx_in: (Tensor, Tensor),
    ctx1: Linear,
    ctx2: Linear,
    ctx_out: (Tensor, Tensor),
    blocks: Vec<Block>,
    head_m: [Tensor; 2],
    head: Linear,
    ones: Tensor,
    rope: Mutex<HashMap<(usize, usize, usize, usize), (Tensor, Tensor)>>,
}

fn lin(g: &Get<'_>, n: &str, dt: DType) -> Result<Linear> {
    Linear::new(g(&format!("{n}.weight"), dt)?, Some(g(&format!("{n}.bias"), dt)?))
}

fn pair(t: (Option<Tensor>, Option<Tensor>)) -> Result<(Tensor, Tensor)> {
    match t {
        (Some(a), Some(b)) => Ok((a, b)),
        _ => Err(SynaptixError::Other("dit_mod: нет выхода".into())),
    }
}

impl Dit {
    pub fn load(g: &Get<'_>, cfg: DitConfig, device: Device, dtype: DType) -> Result<Self> {
        let attn = |p: String| -> Result<Attn> {
            let l = |n: &str| lin(g, &format!("{p}.{n}"), dtype);
            Ok(Attn { q: l("q")?, k: l("k")?, v: l("v")?, o: l("o")?, nq: g(&format!("{p}.norm_q.weight"), DType::F32)?, nk: g(&format!("{p}.norm_k.weight"), DType::F32)? })
        };
        let rows = |n: &str, k: usize| -> Result<Vec<Tensor>> {
            let m = g(n, DType::F32)?;
            (0..k).map(|i| m.narrow(0, i, 1)?.contiguous()?.reshape(vec![cfg.dim])).collect()
        };
        let blocks = (0..cfg.depth)
            .map(|i| {
                let p = format!("blocks.{i}");
                Ok(Block {
                    sa: attn(format!("{p}.self_attn"))?,
                    ca: attn(format!("{p}.cross_attn"))?,
                    norm3: norm(g, &format!("{p}.norm3"))?,
                    fc1: lin(g, &format!("{p}.ffn.fc1"), dtype)?,
                    fc2: lin(g, &format!("{p}.ffn.fc2"), dtype)?,
                    m: rows(&format!("{p}.modulation"), 6)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let hm = rows("head.modulation", 2)?;
        let raw = |n: &str| -> Result<(Tensor, Tensor)> { Ok((g(&format!("{n}.weight"), DType::F32)?, g(&format!("{n}.bias"), DType::F32)?)) };
        Ok(Self {
            patch: lin(g, "patch", dtype)?,
            ctx_in: raw("context.norm_in")?,
            ctx1: lin(g, "context.fc1", dtype)?,
            ctx2: lin(g, "context.fc2", dtype)?,
            ctx_out: raw("context.norm_out")?,
            blocks,
            head_m: [hm[0].clone(), hm[1].clone()],
            head: lin(g, "head", dtype)?,
            ones: Tensor::ones(vec![cfg.dim], DType::F32, device)?,
            rope: Mutex::new(HashMap::new()),
            cfg,
            device,
            dtype,
        })
    }

    /// Таблицы RoPE пар `[S, 128]` для кадров `t0..t0+f` сетки `h×w`: оси t/h/w = 44/42/42.
    fn rope(&self, t0: usize, f: usize, h: usize, w: usize) -> Result<(Tensor, Tensor)> {
        if let Some(r) = self.rope.lock().unwrap().get(&(t0, f, h, w)) {
            return Ok(r.clone());
        }
        let hd = self.cfg.dim / self.cfg.heads;
        let side = 2 * (hd / 6);
        let axes = [hd - 2 * side, side, side];
        let s = f * h * w;
        let (mut cos, mut sin) = (Vec::with_capacity(s * hd), Vec::with_capacity(s * hd));
        for i in 0..s {
            let pos = [t0 + i / (h * w), i / w % h, i % w];
            for (ax, &d) in axes.iter().enumerate() {
                for j in 0..d / 2 {
                    let a = pos[ax] as f64 / 10000f64.powf(2.0 * j as f64 / d as f64);
                    let (sn, c) = a.sin_cos();
                    cos.extend([c as f32; 2]);
                    sin.extend([sn as f32; 2]);
                }
            }
        }
        let r = (Tensor::from_vec(cos, vec![s, hd], self.device)?, Tensor::from_vec(sin, vec![s, hd], self.device)?);
        self.rope.lock().unwrap().insert((t0, f, h, w), r.clone());
        Ok(r)
    }

    /// Кусок плитки: `x [f, h, w, 32]` (латент LR и шум), `ctx [1, N, 768]` →
    /// скорость `[f, h, w, 16]` F32. Кэш читается и заменяется этим куском.
    pub fn forward(&self, x: &Tensor, ctx: &Tensor, cache: &mut KvCache) -> Result<Tensor> {
        let d = x.dims().to_vec();
        let (f, h, w) = (d[0], d[1] / 2, d[2] / 2);
        let (dim, heads) = (self.cfg.dim, self.cfg.heads);
        let (s, hd) = (f * h * w, dim / heads);
        let scale = 1.0 / (hd as f32).sqrt();
        let t0 = cache.frames;
        let (qc, qs) = self.rope(t0, f, h, w)?;
        let (kc, ks) = self.rope(0, t0 + f, h, w)?;

        let c = layer_norm(&ctx.to_dtype(self.dtype)?, Some(&self.ctx_in.0.to_dtype(self.dtype)?), Some(&self.ctx_in.1.to_dtype(self.dtype)?), 1e-5)?;
        let c = self.ctx2.forward(&self.ctx1.forward(&c)?.gelu_exact()?)?;
        let c = layer_norm(&c, Some(&self.ctx_out.0.to_dtype(self.dtype)?), Some(&self.ctx_out.1.to_dtype(self.dtype)?), 1e-5)?;
        let n_ctx = c.dims()[1];

        let x = x.reshape(vec![f, h, 2, w, 64])?.permute(vec![0, 1, 3, 2, 4])?.contiguous()?.reshape(vec![1, s, 128])?;
        let mut x = self.patch.forward(&x.to_dtype(self.dtype)?)?;
        let m0 = &self.blocks[0].m;
        let mut n = x.dit_mod(None, None, None, Some(&m0[1]), Some(&m0[0]), EPS, false, true)?.1.ok_or(SynaptixError::Unsupported("dit_mod"))?;
        let mut fresh = Vec::with_capacity(self.blocks.len());
        let split = |t: Tensor, len: usize| t.reshape(vec![1, len, heads, hd]);
        for (i, b) in self.blocks.iter().enumerate() {
            let q = split(rms_norm(&b.sa.q.forward(&n)?, &b.sa.nq, EPS)?, s)?.rope_interleaved_fused(&qc, &qs)?;
            let k = split(rms_norm(&b.sa.k.forward(&n)?, &b.sa.nk, EPS)?, s)?;
            let v = split(b.sa.v.forward(&n)?, s)?;
            let (ka, va) = match cache.kv.get(i) {
                Some((pk, pv)) => (Tensor::cat(&[pk, &k], 1)?, Tensor::cat(&[pv, &v], 1)?),
                None => (k.clone(), v.clone()),
            };
            fresh.push((k, v));
            let a = q.flash_attention_bshd(&ka.rope_interleaved_fused(&kc, &ks)?, &va, scale, false)?;
            drop((q, ka, va));
            let a = b.sa.o.forward(&a.reshape(vec![1, s, dim])?)?;
            let (y, n3) = pair(x.dit_mod(Some(&a), Some(&b.m[2]), None, Some(&b.norm3.0), Some(&b.norm3.1), EPS, true, true)?)?;
            let q = split(rms_norm(&b.ca.q.forward(&n3)?, &b.ca.nq, EPS)?, s)?;
            let k = split(rms_norm(&b.ca.k.forward(&c)?, &b.ca.nk, EPS)?, n_ctx)?;
            let v = split(b.ca.v.forward(&c)?, n_ctx)?;
            let a = b.ca.o.forward(&q.flash_attention_bshd(&k, &v, scale, false)?.reshape(vec![1, s, dim])?)?;
            let (y, n2) = pair(y.dit_mod(Some(&a), Some(&self.ones), None, Some(&b.m[4]), Some(&b.m[3]), EPS, true, true)?)?;
            let a = b.fc2.forward(&b.fc1.forward(&n2)?.gelu_tanh()?)?;
            let (ns, nsh) = match self.blocks.get(i + 1) {
                Some(nb) => (&nb.m[1], &nb.m[0]),
                None => (&self.head_m[1], &self.head_m[0]),
            };
            (x, n) = pair(y.dit_mod(Some(&a), Some(&b.m[5]), None, Some(ns), Some(nsh), EPS, true, true)?)?;
        }
        cache.kv = fresh;
        cache.frames = f;
        let y = self.head.forward(&n)?.to_dtype(DType::F32)?;
        y.reshape(vec![f, h, w, 2, 32])?.permute(vec![0, 1, 3, 2, 4])?.contiguous()?.reshape(vec![f, 2 * h, 2 * w, 16])
    }
}
