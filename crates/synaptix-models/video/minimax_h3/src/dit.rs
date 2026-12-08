use std::cell::RefCell;
use std::sync::Arc;

use synaptix_core::{device::Device, dtype::DType, error::SynaptixError, tensor::Tensor};
use synaptix_nn::module::Module as _;
use synaptix_nn::quant_linear::QuantLinear;
use synaptix_ops::attention::softmax::scaled_dot_attention;

use crate::adaln::{AdalnCache, AdalnPlan, AdalnProj, ModSegment, TimeEmbedder};
use crate::config::{ADALN_CHUNKS, FINAL_ADALN_CHUNKS, H3Config};
use crate::loader::H3Checkpoint;
use crate::rope::{read_inv_freq, RopeTables};
use crate::runtime;
use crate::H3Error;

type R<T> = Result<T, SynaptixError>;

const LIN_CHUNK_ROWS: usize = 16384;

thread_local! {
    static REF_SPANS: RefCell<Vec<(usize, usize)>> = const { RefCell::new(Vec::new()) };
}

pub struct RefSpansGuard {
    prev: Vec<(usize, usize)>,
}

impl RefSpansGuard {
    pub fn new(spans: Vec<(usize, usize)>) -> Self {
        let prev = REF_SPANS.with(|c| std::mem::replace(&mut *c.borrow_mut(), spans));
        Self { prev }
    }
}

impl Drop for RefSpansGuard {
    fn drop(&mut self) {
        let prev = std::mem::take(&mut self.prev);
        REF_SPANS.with(|c| *c.borrow_mut() = prev);
    }
}

fn has_active_ref_spans() -> bool {
    REF_SPANS.with(|c| !c.borrow().is_empty())
}

fn chunk_hits_ref_spans(off: usize, n: usize) -> bool {
    let end = off + n;
    REF_SPANS.with(|c| c.borrow().iter().any(|&(rs, re)| off.max(rs) < end.min(re)))
}

fn active_ref_overlaps(off: usize, n: usize) -> Vec<(usize, usize)> {
    let end = off + n;
    REF_SPANS.with(|c| {
        c.borrow()
            .iter()
            .filter_map(|&(rs, re)| {
                let lo = off.max(rs);
                let hi = end.min(re);
                (lo < hi).then_some((lo - off, hi - off))
            })
            .collect()
    })
}

pub struct Lin(QuantLinear, Option<Box<(Tensor, Tensor)>>, Option<Box<(Tensor, Tensor)>>);

/// Подкачать с диска страницы mmap весов блока `idx` (кроме adaLN — её
/// читает свой кэш).
fn prefetch_block(ckpt: &H3Checkpoint, idx: usize) {
    let p = format!("blocks.{idx}.");
    let names = ckpt.names();
    let ranges: Vec<&[u8]> = names
        .iter()
        .filter(|n| n.starts_with(&p) && !n.contains("adaln_proj"))
        .flat_map(|n| [n.to_string(), format!("{n}.qpacked"), format!("{n}.qscales")])
        .filter_map(|n| ckpt.raw_bytes(&n).map(|r| r.0))
        .collect();
    crate::prefetch::populate(&ranges);
}

impl Lin {
    pub fn load(
        ckpt: &H3Checkpoint,
        key: &str,
        bias: bool,
        qdt: DType,
        compute: DType,
    ) -> Result<Self, H3Error> {
        let name = format!("{key}.weight");
        let b = if bias { Some(ckpt.get_raw(&format!("{key}.bias"))?) } else { None };
        let stored = ckpt.quant_dtype(&name);
        let pair = if stored.is_some() || qdt.is_quantized() { ckpt.lora_pair(key, compute)? } else { None };
        let cond_pair = ckpt.cond_lora_pair(key, compute)?.map(Box::new);
        let has_diff = ckpt.has_lora() && ckpt.lora_diff(key, compute)?.is_some();
        if stored.is_some() && (!ckpt.has_lora() || (pair.is_some() && !has_diff)) {
            if let Some(q) = ckpt.load_quant(&name) {
                let bias = b.map(|t| t.to_dtype(compute)).transpose()?;
                return Ok(Self(QuantLinear::Quant { w: q?, bias }, pair.map(Box::new), cond_pair));
            }
        }
        if let (Some(p), false) = (pair, has_diff) {
            let w = ckpt.get_raw(&name)?;
            return Ok(Self(QuantLinear::build(w, b, stored.unwrap_or(qdt), compute).map_err(H3Error::from)?, Some(Box::new(p)), cond_pair));
        }
        let mut w = ckpt.get_raw(&name)?;
        if let Some(d) = ckpt.lora_delta(key, w.dtype())? {
            w = w.add(&d)?;
        }
        if let Some(d) = ckpt.lora_diff(key, w.dtype())? {
            w = w.add(&d)?;
        }
        Ok(Self(QuantLinear::build(w, b, stored.unwrap_or(qdt), compute).map_err(H3Error::from)?, None, cond_pair))
    }

    pub fn load_qkv(
        ckpt: &H3Checkpoint,
        key: &str,
        heads: usize,
        head_dim: usize,
        qdt: DType,
        compute: DType,
    ) -> Result<[Self; 3], H3Error> {
        let qdt = ckpt.quant_dtype(&format!("{key}.weight")).unwrap_or(qdt);
        let mut w = ckpt.get_raw(&format!("{key}.weight"))?;
        let mut pairs: Vec<Option<Box<(Tensor, Tensor)>>> = vec![None, None, None];
        if qdt.is_quantized() {
            if let Some(ps) = ckpt.lora_qkv_pairs(key, compute)? {
                pairs = ps.into_iter().map(|p| Some(Box::new(p))).collect();
            }
        }
        let mut cond_pairs: Vec<Option<Box<(Tensor, Tensor)>>> = ckpt
            .cond_lora_qkv_pairs(key, compute)?
            .into_iter()
            .map(|o| o.map(Box::new))
            .collect();
        if pairs[0].is_none() {
            if let Some(d) = ckpt.lora_delta_qkv(key, heads, head_dim, w.dtype())? {
                w = w.add(&d)?;
            }
        }
        if let Some(d) = ckpt.lora_diff(key, w.dtype())? {
            w = w.add(&d)?;
        }
        let k = w.dims()[1];
        let w = w.reshape(vec![heads, 3, head_dim, k])?;
        let mut out = Vec::with_capacity(3);
        for s in 0..3 {
            let ws = w
                .narrow(1, s, 1)?
                .contiguous()?
                .reshape(vec![heads * head_dim, k])?;
            out.push(Self(
                QuantLinear::build(ws, None, qdt, compute).map_err(H3Error::from)?,
                pairs[s].take(),
                cond_pairs[s].take(),
            ));
        }
        let [q, kk, v] = <[Self; 3]>::try_from(out).map_err(|_| H3Error::Layout("qkv split".into()))?;
        Ok([q, kk, v])
    }

    pub fn load_exact(
        ckpt: &H3Checkpoint,
        key: &str,
        bias: bool,
        dtype: DType,
    ) -> Result<Self, H3Error> {
        let mut w = ckpt.get_as(&format!("{key}.weight"), dtype)?;
        if let Some(d) = ckpt.lora_delta(key, dtype)? {
            w = w.add(&d)?;
        }
        if let Some(d) = ckpt.lora_diff(key, dtype)? {
            w = w.add(&d)?;
        }
        let b = if bias { Some(ckpt.get_as(&format!("{key}.bias"), dtype)?) } else { None };
        Ok(Self(QuantLinear::dense(w, b).map_err(H3Error::from)?, None, None))
    }

    pub fn from_quant(q: QuantLinear) -> Self {
        Self(q, None, None)
    }

    fn to_device(&self, dev: Device) -> R<Self> {
        let lora = match &self.1 {
            Some(p) => Some(Box::new((p.0.to_device(dev)?, p.1.to_device(dev)?))),
            None => None,
        };
        let cond_lora = match &self.2 {
            Some(p) => Some(Box::new((p.0.to_device(dev)?, p.1.to_device(dev)?))),
            None => None,
        };
        Ok(Self(self.0.to_device(dev)?, lora, cond_lora))
    }

    pub fn has_lora(&self) -> bool {
        self.1.is_some() || (self.2.is_some() && has_active_ref_spans())
    }

    pub fn has_any_lora_in(&self, off: usize, n: usize) -> bool {
        self.1.is_some() || (self.2.is_some() && chunk_hits_ref_spans(off, n))
    }

    fn cond_lora_add_at(&self, y: Tensor, xc: &Tensor, off: usize) -> R<Tensor> {
        let Some(p) = &self.2 else { return Ok(y) };
        let n = xc.dims()[0];
        let overlaps = active_ref_overlaps(off, n);
        if overlaps.is_empty() {
            return Ok(y);
        }
        if overlaps.len() == 1 && overlaps[0] == (0, n) {
            let xl = if xc.dtype() == p.0.dtype() { xc.clone() } else { xc.to_dtype(p.0.dtype())? };
            let lo = xl.linear(&p.0)?.linear(&p.1)?;
            let lo = if lo.dtype() == y.dtype() { lo } else { lo.to_dtype(y.dtype())? };
            return y.add(&lo);
        }
        let mut parts: Vec<Tensor> = Vec::with_capacity(overlaps.len() * 2 + 1);
        let mut cur = 0usize;
        for (lo, hi) in overlaps {
            if lo > cur {
                parts.push(y.narrow(0, cur, lo - cur)?.contiguous()?);
            }
            let len = hi - lo;
            let sub = xc.narrow(0, lo, len)?.contiguous()?;
            let xl = if sub.dtype() == p.0.dtype() { sub } else { sub.to_dtype(p.0.dtype())? };
            let delta = xl.linear(&p.0)?.linear(&p.1)?;
            let delta = if delta.dtype() == y.dtype() { delta } else { delta.to_dtype(y.dtype())? };
            let y_sub = y.narrow(0, lo, len)?.contiguous()?.add(&delta)?;
            parts.push(y_sub);
            cur = hi;
        }
        if cur < n {
            parts.push(y.narrow(0, cur, n - cur)?.contiguous()?);
        }
        let refs: Vec<&Tensor> = parts.iter().collect();
        Tensor::cat(&refs, 0)
    }

    fn lora_add_chunk_at(&self, mut y: Tensor, xc: Option<&Tensor>, off: usize) -> R<Tensor> {
        let Some(xc) = xc else { return Ok(y) };
        if let Some(p) = &self.1 {
            let xl = if xc.dtype() == p.0.dtype() { xc.clone() } else { xc.to_dtype(p.0.dtype())? };
            let lo = xl.linear(&p.0)?.linear(&p.1)?;
            let lo = if lo.dtype() == y.dtype() { lo } else { lo.to_dtype(y.dtype())? };
            y = y.add(&lo)?;
        }
        self.cond_lora_add_at(y, xc, off)
    }

    fn lora_add(&self, y: Tensor, x: Option<&Tensor>, off: usize, n: usize) -> R<Tensor> {
        if !self.has_any_lora_in(off, n) {
            return Ok(y);
        }
        let Some(x) = x else { return Ok(y) };
        let xc = x.narrow(0, off, n)?.contiguous()?;
        self.lora_add_chunk_at(y, Some(&xc), off)
    }

    pub fn forward_at(&self, x: &Tensor, off: usize) -> R<Tensor> {
        let mut y = self.forward_base(x)?;
        if let Some(p) = &self.1 {
            let xl = if x.dtype() == p.0.dtype() { x.clone() } else { x.to_dtype(p.0.dtype())? };
            let lo = xl.linear(&p.0)?.linear(&p.1)?;
            let lo = if lo.dtype() == y.dtype() { lo } else { lo.to_dtype(y.dtype())? };
            y = y.add(&lo)?;
        }
        self.cond_lora_add_at(y, x, off)
    }

    pub fn forward(&self, x: &Tensor) -> R<Tensor> {
        self.forward_at(x, 0)
    }

    fn forward_base(&self, x: &Tensor) -> R<Tensor> {
        let rows = x.dims()[0];
        if rows <= LIN_CHUNK_ROWS || !self.0.is_quant() {
            return self.0.forward(x);
        }
        let mut out: Option<Tensor> = None;
        let mut cols = 0;
        let mut off = 0;
        while off < rows {
            let n = LIN_CHUNK_ROWS.min(rows - off);
            let chunk = x.narrow(0, off, n)?.contiguous()?;
            let y = self.0.forward(&chunk)?;
            drop(chunk);
            cols = y.dims()[1];
            if out.is_none() {
                out = Some(Tensor::empty_uninit(vec![1, rows, cols], y.dtype(), y.device())?);
            }
            out.as_mut()
                .unwrap()
                .copy_rows_from(off, &y.reshape(vec![1, n, cols])?)?;
            off += n;
        }
        out.unwrap().reshape(vec![rows, cols])
    }
}

fn rms_norm(x: &Tensor, weight: &Tensor, eps: f32) -> R<Tensor> {
    if let Ok(y) = x.rms_norm_fused(weight, eps, false) {
        return Ok(y);
    }
    synaptix_ops::norm::rms_norm::rms_norm(x, weight, eps)
}

pub struct Attention {
    q_proj: Lin,
    k_proj: Lin,
    v_proj: Lin,
    out: Lin,
    q_norm: Tensor,
    k_norm: Tensor,
    heads: usize,
    head_dim: usize,
    eps: f32,
    scale: f32,
}

impl Attention {
    fn to_device(&self, dev: Device) -> R<Self> {
        Ok(Self {
            q_proj: self.q_proj.to_device(dev)?,
            k_proj: self.k_proj.to_device(dev)?,
            v_proj: self.v_proj.to_device(dev)?,
            out: self.out.to_device(dev)?,
            q_norm: self.q_norm.to_device(dev)?,
            k_norm: self.k_norm.to_device(dev)?,
            heads: self.heads,
            head_dim: self.head_dim,
            eps: self.eps,
            scale: self.scale,
        })
    }

    pub fn load(
        ckpt: &H3Checkpoint,
        prefix: &str,
        cfg: &H3Config,
        qdt: DType,
        compute: DType,
    ) -> Result<Self, H3Error> {
        let heads = cfg.num_attention_heads;
        let head_dim = cfg.attention_head_dim;
        let [q_proj, k_proj, v_proj] =
            Lin::load_qkv(ckpt, &format!("{prefix}.qkv_proj"), heads, head_dim, qdt, compute)?;
        Ok(Self {
            q_proj,
            k_proj,
            v_proj,
            out: Lin::load(ckpt, &format!("{prefix}.out_proj"), false, qdt, compute)?,
            q_norm: ckpt.get_as(&format!("{prefix}.q_norm.weight"), compute)?,
            k_norm: ckpt.get_as(&format!("{prefix}.k_norm.weight"), compute)?,
            heads,
            head_dim,
            eps: cfg.qk_norm_eps,
            scale: 1.0 / (head_dim as f32).sqrt(),
        })
    }

    /// qk-норма голов (вес F32) + RoPE с позиции `off`: одно слитое ядро в
    /// dtype входа (бит-в-бит с F32-цепочкой ниже, она — фолбэк).
    fn norm_rope(&self, x: Tensor, w: &Tensor, rt: &RopeTables, off: usize) -> R<Tensor> {
        if matches!(x.dtype(), DType::BF16 | DType::F16) && rt.cos.dtype() == DType::F32 {
            if let Ok(y) = x.qk_norm_rope(w, &rt.cos, &rt.sin, off, rt.rot_dim, self.eps) {
                return Ok(y);
            }
        }
        let dt = x.dtype();
        let y = rms_norm(&x.to_dtype(DType::F32)?, w, self.eps)?;
        rt.apply_bshd_at(&y, off).map_err(to_tensor_err)?.to_dtype(dt)
    }

    fn stream_bshd(
        &self,
        x: &Tensor,
        proj: &Lin,
        norm: Option<&Tensor>,
        rt: Option<&RopeTables>,
    ) -> R<Tensor> {
        let s = x.dims()[0];
        let mut out: Option<Tensor> = None;
        let mut off = 0;
        while off < s {
            let n = LIN_CHUNK_ROWS.min(s - off);
            let xc = x.narrow(0, off, n)?.contiguous()?;
            let mut p = proj.forward_at(&xc, off)?.reshape(vec![1, n, self.heads, self.head_dim])?;
            drop(xc);
            match (norm, rt) {
                (Some(w), Some(rt)) => p = self.norm_rope(p, w, rt, off)?,
                (Some(w), None) => p = rms_norm(&p.to_dtype(DType::F32)?, w, self.eps)?,
                (None, Some(rt)) => p = rt.apply_bshd_at(&p, off).map_err(to_tensor_err)?,
                (None, None) => {}
            }
            if p.dtype() != x.dtype() {
                p = p.to_dtype(x.dtype())?;
            }
            if out.is_none() {
                out = Some(Tensor::empty_uninit(
                    vec![1, s, self.heads, self.head_dim],
                    p.dtype(),
                    p.device(),
                )?);
            }
            out.as_mut().unwrap().copy_rows_from(off, &p)?;
            off += n;
        }
        Ok(out.unwrap())
    }

    fn forward_bshd(&self, x: &Tensor, rt: &RopeTables) -> R<Tensor> {
        let s = x.dims()[0];
        let inner = self.heads * self.head_dim;
        let q_norm = self.q_norm.to_dtype(DType::F32)?;
        let k_norm = self.k_norm.to_dtype(DType::F32)?;
        let k = self.stream_bshd(x, &self.k_proj, Some(&k_norm), Some(rt))?;
        let v = self.stream_bshd(x, &self.v_proj, None, None)?;

        let _kv_cache = synaptix_core::precision::FlashFp8KvGuard::new();
        let mut res: Option<Tensor> = None;
        let mut cols = 0;
        let mut off = 0;
        while off < s {
            let n = LIN_CHUNK_ROWS.min(s - off);
            let xq = x.narrow(0, off, n)?.contiguous()?;
            let q = self.q_proj.forward_at(&xq, off)?.reshape(vec![1, n, self.heads, self.head_dim])?;
            drop(xq);
            let q = self.norm_rope(q, &q_norm, rt, off)?;
            let q = q.to_dtype(x.dtype())?;
            let _sp_off = synaptix_core::precision::attention_sparse().map(|mut sp| {
                sp.q_offset = off;
                synaptix_core::precision::AttentionSparseGuard::new(Some(sp))
            });
            let a = q.flash_attention_bshd(&k, &v, self.scale, false)?;
            drop(_sp_off);
            drop(q);
            let y = self.out.forward_at(&a.reshape(vec![n, inner])?, off)?;
            drop(a);
            cols = y.dims()[1];
            if res.is_none() {
                res = Some(Tensor::empty_uninit(vec![1, s, cols], y.dtype(), y.device())?);
            }
            res.as_mut()
                .unwrap()
                .copy_rows_from(off, &y.reshape(vec![1, n, cols])?)?;
            off += n;
        }
        drop(k);
        drop(v);
        res.unwrap().reshape(vec![s, cols])
    }

    fn forward_bshd_prequant(
        &self,
        chunks: &[(Tensor, Tensor, usize, usize)],
        s: usize,
        rt: &RopeTables,
        out_dt: DType,
        lin: Option<&Tensor>,
    ) -> R<Tensor> {
        let attn_dt = if runtime::h3_attn_f16() { DType::F16 } else { out_dt };
        let inner = self.heads * self.head_dim;
        let q_norm = self.q_norm.to_dtype(DType::F32)?;
        let k_norm = self.k_norm.to_dtype(DType::F32)?;
        let mut k_full: Option<Tensor> = None;
        let mut v_full: Option<Tensor> = None;
        for (packed, scales, off, n) in chunks {
            let shape = vec![1, *n, self.heads, self.head_dim];
            let xc = match lin {
                Some(l) if self.k_proj.has_any_lora_in(*off, *n) || self.v_proj.has_any_lora_in(*off, *n) => {
                    Some(l.narrow(0, *off, *n)?.contiguous()?)
                }
                _ => None,
            };
            let k = self.k_proj.0.forward_prequant(packed, scales, *n, attn_dt)?;
            let k = self.k_proj.lora_add_chunk_at(k, xc.as_ref(), *off)?.reshape(shape.clone())?;
            let k = self.norm_rope(k, &k_norm, rt, *off)?;
            let v = if attn_dt == DType::F16 && out_dt != DType::F16 {
                self.v_proj.lora_add_chunk_at(self.v_proj.0.forward_prequant(packed, scales, *n, out_dt)?, xc.as_ref(), *off)?
                    .mul_scalar(1.0 / 16.0)?
                    .clamp(-60000.0, 60000.0)?
                    .to_dtype(DType::F16)?
                    .reshape(shape)?
            } else {
                self.v_proj.lora_add_chunk_at(self.v_proj.0.forward_prequant(packed, scales, *n, attn_dt)?, xc.as_ref(), *off)?.reshape(shape)?
            };
            drop(xc);
            if k_full.is_none() {
                k_full = Some(Tensor::empty_uninit(vec![1, s, self.heads, self.head_dim], attn_dt, k.device())?);
                v_full = Some(Tensor::empty_uninit(vec![1, s, self.heads, self.head_dim], attn_dt, v.device())?);
            }
            k_full.as_mut().unwrap().copy_rows_from(*off, &k)?;
            v_full.as_mut().unwrap().copy_rows_from(*off, &v)?;
        }
        let k_full = k_full.ok_or_else(|| SynaptixError::Other("prequant: пустые чанки".into()))?;
        let v_full = v_full.unwrap();

        let _kv_cache = synaptix_core::precision::FlashFp8KvGuard::new();
        let mut res: Option<Tensor> = None;
        for (packed, scales, off, n) in chunks {
            let shape = vec![1, *n, self.heads, self.head_dim];
            let q = self.q_proj.0.forward_prequant(packed, scales, *n, attn_dt)?;
            let q = self.q_proj.lora_add(q, lin, *off, *n)?.reshape(shape)?;
            let q = self.norm_rope(q, &q_norm, rt, *off)?;
            let _sp_off = synaptix_core::precision::attention_sparse().map(|mut sp| {
                sp.q_offset = *off;
                synaptix_core::precision::AttentionSparseGuard::new(Some(sp))
            });
            let a = q.flash_attention_bshd(&k_full, &v_full, self.scale, false)?;
            drop(_sp_off);
            drop(q);
            let y = self.out.forward_at(&a.reshape(vec![*n, inner])?, *off)?;
            drop(a);
            let y = if y.dtype() == out_dt { y } else { y.to_dtype(out_dt)? };
            let y = if attn_dt == DType::F16 && out_dt != DType::F16 {
                y.mul_scalar(16.0)?
            } else {
                y
            };
            if res.is_none() {
                res = Some(Tensor::empty_uninit(vec![1, s, y.dims()[1]], y.dtype(), y.device())?);
            }
            let cols = y.dims()[1];
            res.as_mut().unwrap().copy_rows_from(*off, &y.reshape(vec![1, *n, cols])?)?;
        }
        let res = res.unwrap();
        let cols = res.dims()[2];
        res.reshape(vec![s, cols])
    }

    pub fn forward(&self, x: &Tensor, rope: Option<&RopeTables>) -> R<Tensor> {
        let s = x.dims()[0];
        let inner = self.heads * self.head_dim;

        if let Some(rt) = rope {
            if x.dtype() == DType::BF16 {
                match self.forward_bshd(x, rt) {
                    Ok(out) => return Ok(out),
                    Err(e) => {
                        static ONCE: std::sync::Once = std::sync::Once::new();
                        ONCE.call_once(|| eprintln!("[h3-attn] bshd-путь недоступен: {e}"));
                    }
                }
            }
        }

        let to_hsd = |t: Tensor| -> R<Tensor> {
            t.reshape(vec![s, self.heads, self.head_dim])?
                .transpose(0, 1)?
                .contiguous()
        };

        let q = self.q_proj.forward(x)?;
        let q = rms_norm(&q.reshape(vec![s, self.heads, self.head_dim])?, &self.q_norm, self.eps)?;
        let mut q = q.transpose(0, 1)?.contiguous()?;
        let k = self.k_proj.forward(x)?;
        let k = rms_norm(&k.reshape(vec![s, self.heads, self.head_dim])?, &self.k_norm, self.eps)?;
        let mut k = k.transpose(0, 1)?.contiguous()?;
        let v = to_hsd(self.v_proj.forward(x)?)?;

        if let Some(rt) = rope {
            q = rt.apply(&q).map_err(to_tensor_err)?;
            k = rt.apply(&k).map_err(to_tensor_err)?;
        }

        let q = q.reshape(vec![1, self.heads, s, self.head_dim])?;
        let k = k.reshape(vec![1, self.heads, s, self.head_dim])?;
        let v = v.reshape(vec![1, self.heads, s, self.head_dim])?;
        if runtime::h3_attn_prof() {
            let st = crate::pipeline::tensor_stats;
            eprintln!("[h3-attn] {} · {} · {}", st("q", &q), st("k", &k), st("v", &v));
        }

        let attn = match q.dtype() {
            DType::BF16 | DType::F16 => q
                .flash_attention(&k, &v, self.scale, false)
                .or_else(|_| scaled_dot_attention(&q, &k, &v, self.scale, None))?,
            _ => scaled_dot_attention(&q, &k, &v, self.scale, None)?,
        };
        drop(q);
        drop(k);
        drop(v);
        let attn = attn
            .reshape(vec![self.heads, s, self.head_dim])?
            .transpose(0, 1)?
            .contiguous()?
            .reshape(vec![s, inner])?;
        self.out.forward(&attn)
    }
}

fn to_tensor_err(e: H3Error) -> SynaptixError {
    match e {
        H3Error::Tensor(t) => t,
        other => SynaptixError::Other(other.to_string()),
    }
}

pub struct Mlp {
    fc1: Lin,
    fc2: Lin,
    ffn: usize,
}

impl Mlp {
    fn to_device(&self, dev: Device) -> R<Self> {
        Ok(Self { fc1: self.fc1.to_device(dev)?, fc2: self.fc2.to_device(dev)?, ffn: self.ffn })
    }

    pub fn load(
        ckpt: &H3Checkpoint,
        prefix: &str,
        cfg: &H3Config,
        qdt: DType,
        compute: DType,
    ) -> Result<Self, H3Error> {
        Ok(Self {
            fc1: Lin::load(ckpt, &format!("{prefix}.fc1"), false, qdt, compute)?,
            fc2: Lin::load(ckpt, &format!("{prefix}.fc2"), false, qdt, compute)?,
            ffn: cfg.ffn_hidden_size,
        })
    }

    pub fn forward(&self, x: &Tensor) -> R<Tensor> {
        let rows = x.dims()[0];
        if rows <= LIN_CHUNK_ROWS {
            return self.forward_chunk_at(x, 0);
        }
        let mut parts = Vec::with_capacity(rows.div_ceil(LIN_CHUNK_ROWS));
        let mut off = 0;
        while off < rows {
            let n = LIN_CHUNK_ROWS.min(rows - off);
            let chunk = x.narrow(0, off, n)?.contiguous()?;
            parts.push(self.forward_chunk_at(&chunk, off)?);
            off += n;
        }
        let refs: Vec<&Tensor> = parts.iter().collect();
        Tensor::cat(&refs, 0)
    }

    fn forward_prequant(&self, chunks: &[(Tensor, Tensor, usize, usize)], rows: usize, out_dt: DType, lin: Option<&Tensor>) -> R<Tensor> {
        let mut res: Option<Tensor> = None;
        for (packed, scales, off, n) in chunks {
            let h = self.fc1.0.forward_prequant(packed, scales, *n, out_dt)?;
            let h = self.fc1.lora_add(h, lin, *off, *n)?;
            let fc2_lora = self.fc2.has_any_lora_in(*off, *n);
            let fused_mx = if self.fc2.0.takes_mxfp8_act() && !fc2_lora { h.silu_mul_quant_mxfp8().ok() } else { None };
            let y = if let Some((p2, s2)) = fused_mx {
                drop(h);
                self.fc2.0.forward_prequant(&p2, &s2, *n, out_dt)?
            } else if self.fc2.0.is_nvfp4() && !fc2_lora {
                match h.silu_mul_quant_nvfp4(1.0 / 32.0) {
                    Ok((p2, s2)) => {
                        drop(h);
                        self.fc2.0.forward_prequant(&p2, &s2, *n, out_dt)?.mul_scalar(32.0)?
                    }
                    Err(_) => {
                        let gate = h.narrow(1, 0, self.ffn)?.contiguous()?;
                        let up = h.narrow(1, self.ffn, self.ffn)?.contiguous()?;
                        drop(h);
                        let act = gate.silu_and_mul(&up)?;
                        self.fc2.forward_at(&act, *off)?
                    }
                }
            } else {
                let gate = h.narrow(1, 0, self.ffn)?.contiguous()?;
                let up = h.narrow(1, self.ffn, self.ffn)?.contiguous()?;
                drop(h);
                let act = gate.silu_and_mul(&up)?;
                drop(gate);
                drop(up);
                self.fc2.forward_at(&act, *off)?
            };
            if res.is_none() {
                res = Some(Tensor::empty_uninit(vec![1, rows, y.dims()[1]], y.dtype(), y.device())?);
            }
            let cols = y.dims()[1];
            res.as_mut().unwrap().copy_rows_from(*off, &y.reshape(vec![1, *n, cols])?)?;
        }
        let res = res.ok_or_else(|| SynaptixError::Other("mlp prequant: пустые чанки".into()))?;
        let cols = res.dims()[2];
        res.reshape(vec![rows, cols])
    }

    fn forward_chunk_at(&self, x: &Tensor, off: usize) -> R<Tensor> {
        let h = self.fc1.forward_at(x, off)?;
        let gate = h.narrow(1, 0, self.ffn)?.contiguous()?;
        let up = h.narrow(1, self.ffn, self.ffn)?.contiguous()?;
        drop(h);
        let act = gate.silu_and_mul(&up)?;
        if runtime::h3_mlp_prof() {
            let st = crate::pipeline::tensor_stats;
            eprintln!("[h3-mlp] {} · {} · {} · {}", st("вход", x), st("gate", &gate), st("up", &up), st("act", &act));
            if x.dims()[0] > 1000 {
                crate::pipeline::dump_tensor("mlp_in", x);
                crate::pipeline::dump_tensor("mlp_gate", &gate);
                crate::pipeline::dump_tensor("mlp_up", &up);
                crate::pipeline::dump_tensor("mlp_act", &act);
            }
        }
        self.fc2.forward_at(&act, off)
    }
}

pub struct RefinerBlock {
    norm1: Tensor,
    norm2: Tensor,
    attn: Attention,
    mlp: Mlp,
    eps: f32,
}

impl RefinerBlock {
    pub fn load(
        ckpt: &H3Checkpoint,
        idx: usize,
        cfg: &H3Config,
        qdt: DType,
        compute: DType,
    ) -> Result<Self, H3Error> {
        let p = format!("token_refiner.blocks.{idx}");
        Ok(Self {
            norm1: ckpt.get_as(&format!("{p}.norm1.weight"), compute)?,
            norm2: ckpt.get_as(&format!("{p}.norm2.weight"), compute)?,
            attn: Attention::load(ckpt, &format!("{p}.attn"), cfg, qdt, compute)?,
            mlp: Mlp::load(ckpt, &format!("{p}.mlp"), cfg, qdt, compute)?,
            eps: cfg.norm_eps,
        })
    }

    pub fn forward(&self, x: &Tensor) -> R<Tensor> {
        let h = rms_norm(x, &self.norm1, self.eps)?;
        let x = self.attn.forward(&h, None)?.add(x)?;
        let h = rms_norm(&x, &self.norm2, self.eps)?;
        self.mlp.forward(&h)?.add(&x)
    }
}

pub struct TokenRefiner {
    blocks: Vec<RefinerBlock>,
    final_norm: Tensor,
    eps: f32,
}

impl TokenRefiner {
    pub fn load(
        ckpt: &H3Checkpoint,
        cfg: &H3Config,
        qdt: DType,
        compute: DType,
    ) -> Result<Self, H3Error> {
        let mut blocks = Vec::with_capacity(cfg.token_refiner_num_layers);
        for i in 0..cfg.token_refiner_num_layers {
            blocks.push(RefinerBlock::load(ckpt, i, cfg, qdt, compute)?);
        }
        Ok(Self {
            blocks,
            final_norm: ckpt.get_as("token_refiner.final_norm.weight", compute)?,
            eps: cfg.final_norm_eps,
        })
    }

    pub fn forward(&self, x: &Tensor) -> R<Tensor> {
        let mut h = x.clone();
        for b in &self.blocks {
            h = b.forward(&h)?;
        }
        rms_norm(&h, &self.final_norm, self.eps)
    }
}

pub struct DiTBlock {
    norm1: Tensor,
    norm2: Tensor,
    attn: Attention,
    mlp: Mlp,
    eps: f32,
}

impl DiTBlock {
    /// Копия блока на другом устройстве: выселение на хост и обратный ввоз
    /// при стриминге (см. [`H3Dit::for_each_block`]).
    pub fn to_device(&self, dev: Device) -> R<Self> {
        Ok(Self {
            norm1: self.norm1.to_device(dev)?,
            norm2: self.norm2.to_device(dev)?,
            attn: self.attn.to_device(dev)?,
            mlp: self.mlp.to_device(dev)?,
            eps: self.eps,
        })
    }

    pub fn load(
        ckpt: &H3Checkpoint,
        idx: usize,
        cfg: &H3Config,
        qdt: DType,
        compute: DType,
    ) -> Result<Self, H3Error> {
        let p = format!("blocks.{idx}");
        Ok(Self {
            norm1: ckpt.get_as(&format!("{p}.norm1.weight"), compute)?,
            norm2: ckpt.get_as(&format!("{p}.norm2.weight"), compute)?,
            attn: Attention::load(ckpt, &format!("{p}.attn"), cfg, qdt, compute)?,
            mlp: Mlp::load(ckpt, &format!("{p}.mlp"), cfg, qdt, compute)?,
            eps: cfg.norm_eps,
        })
    }

    pub fn forward(
        &self,
        x: &Tensor,
        mods: &BlockMods,
        segments: &[ModSegment],
        rope: &RopeTables,
        idx: usize,
    ) -> R<Tensor> {
        let prof = runtime::h3_adaln_prof() && idx == runtime::prof_block();
        let st = crate::pipeline::tensor_stats;
        if prof {
            eprintln!("[h3-mod] {} · {}", st("shift_msa", &mods.shift_msa), st("scale_msa", &mods.scale_msa));
            eprintln!("[h3-mod] {} · {}", st("gate_msa", &mods.gate_msa), st("gate_mlp", &mods.gate_mlp));
            eprintln!("[h3-mod] {} · {}", st("shift_mlp", &mods.shift_mlp), st("scale_mlp", &mods.scale_mlp));
        }
        let fmt_a = quant_fused_fmt(&self.attn.q_proj);
        let fmt_m = quant_fused_fmt(&self.mlp.fc1);
        if !prof && x.dtype() == DType::BF16 && (fmt_a.is_some() || fmt_m.is_some()) {
            if let Some(y) = self.forward_fused(x, mods, segments, rope, fmt_a, fmt_m)? {
                return Ok(y);
            }
        }
        let hn = rms_norm(x, &self.norm1, self.eps)?;
        if prof {
            eprintln!("[h3-mod] {}", st("norm1", &hn));
        }
        let h = mod_scale_shift(&hn, &mods.shift_msa, &mods.scale_msa, segments)?;
        drop(hn);
        if prof {
            eprintln!("[h3-mod] {}", st("после mod1", &h));
        }
        let a = self.attn.forward(&h, Some(rope))?;
        drop(h);
        if prof {
            eprintln!("[h3-mod] {}", st("attn", &a));
        }
        let x = mod_gate(x, &a, &mods.gate_msa, segments)?;
        drop(a);
        if prof {
            eprintln!("[h3-mod] {}", st("x после attn", &x));
        }

        let hn = rms_norm(&x, &self.norm2, self.eps)?;
        let h = mod_scale_shift(&hn, &mods.shift_mlp, &mods.scale_mlp, segments)?;
        drop(hn);
        let m = self.mlp.forward(&h)?;
        drop(h);
        if prof {
            eprintln!("[h3-mod] {}", st("mlp", &m));
        }
        mod_gate(&x, &m, &mods.gate_mlp, segments)
    }

    fn forward_fused(
        &self,
        x: &Tensor,
        mods: &BlockMods,
        segments: &[ModSegment],
        rope: &RopeTables,
        fmt_a: Option<DType>,
        fmt_m: Option<DType>,
    ) -> R<Option<Tensor>> {
        let s = x.dims()[0];
        let a = if let Some(fa) = fmt_a {
            let Some(chunks) = self.quant_chunks(x, &mods.scale_msa, &mods.shift_msa, &self.norm1, segments, fa)? else {
                return Ok(None);
            };
            let attn_lora = self.attn.q_proj.has_lora() || self.attn.k_proj.has_lora() || self.attn.v_proj.has_lora();
            let h1 = if attn_lora {
                Some(mod_scale_shift(&rms_norm(x, &self.norm1, self.eps)?, &mods.shift_msa, &mods.scale_msa, segments)?)
            } else {
                None
            };
            let out = self.attn.forward_bshd_prequant(&chunks, s, rope, x.dtype(), h1.as_ref())?;
            drop(h1);
            drop(chunks);
            out
        } else {
            let hn = rms_norm(x, &self.norm1, self.eps)?;
            let h = mod_scale_shift(&hn, &mods.shift_msa, &mods.scale_msa, segments)?;
            drop(hn);
            self.attn.forward(&h, Some(rope))?
        };
        let x = mod_gate(x, &a, &mods.gate_msa, segments)?;
        drop(a);

        let m = if let Some(fm) = fmt_m {
            let Some(chunks) = self.quant_chunks(&x, &mods.scale_mlp, &mods.shift_mlp, &self.norm2, segments, fm)? else {
                let hn = rms_norm(&x, &self.norm2, self.eps)?;
                let h = mod_scale_shift(&hn, &mods.shift_mlp, &mods.scale_mlp, segments)?;
                let m = self.mlp.forward(&h)?;
                return Ok(Some(mod_gate(&x, &m, &mods.gate_mlp, segments)?));
            };
            let h2 = if self.mlp.fc1.has_lora() {
                Some(mod_scale_shift(&rms_norm(&x, &self.norm2, self.eps)?, &mods.shift_mlp, &mods.scale_mlp, segments)?)
            } else {
                None
            };
            let out = self.mlp.forward_prequant(&chunks, s, x.dtype(), h2.as_ref())?;
            drop(h2);
            drop(chunks);
            out
        } else {
            let hn = rms_norm(&x, &self.norm2, self.eps)?;
            let h = mod_scale_shift(&hn, &mods.shift_mlp, &mods.scale_mlp, segments)?;
            drop(hn);
            self.mlp.forward(&h)?
        };
        Ok(Some(mod_gate(&x, &m, &mods.gate_mlp, segments)?))
    }

    fn quant_chunks(
        &self,
        x: &Tensor,
        scale_rows: &Tensor,
        shift_rows: &Tensor,
        norm_w: &Tensor,
        segments: &[ModSegment],
        fmt: DType,
    ) -> R<Option<Vec<(Tensor, Tensor, usize, usize)>>> {
        let s = x.dims()[0];
        let hidden = x.dims()[1];
        check_coverage(s, segments)?;
        let dt = x.dtype();
        let w = norm_w.to_dtype(dt)?.reshape(vec![1, hidden])?;
        // Таблица модуляции [R, hidden] и строка на токен: одно ядро на кусок,
        // без развёрнутых по-токенных scale/shift (те же значения поэлементно).
        let ridx = seg_index(segments, s, x.device())?;
        let sc_t = w.broadcast_mul(&scale_rows.to_dtype(dt)?.add_scalar(1.0)?)?.add_scalar(-1.0)?;
        let sh_t = shift_rows.to_dtype(dt)?.contiguous()?;
        let act_fmt = if fmt == DType::MXFP6 { DType::MXFP8 } else { fmt };
        let mut out = Vec::with_capacity(s.div_ceil(LIN_CHUNK_ROWS));
        let mut off = 0;
        let mut seg_ok = true;
        while off < s {
            let n = LIN_CHUNK_ROWS.min(s - off);
            match x.narrow(0, off, n)?.rms_segmod_quant(&sc_t, &sh_t, &ridx.narrow(0, off, n)?, self.eps, act_fmt) {
                Ok((packed, scales)) => out.push((packed, scales, off, n)),
                Err(_) => {
                    seg_ok = false;
                    break;
                }
            }
            off += n;
        }
        if seg_ok {
            return Ok(Some(out));
        }
        if fmt != DType::NVFP4 {
            return Ok(None);
        }
        out.clear();
        let mut off = 0;
        while off < s {
            let n = LIN_CHUNK_ROWS.min(s - off);
            let (sc, sh) = expand_mod_range(scale_rows, shift_rows, &w, segments, off, n, hidden, dt)?;
            let xc = x.narrow(0, off, n)?.contiguous()?;
            let Ok((_, packed, scales)) = xc.rms_mod_quant_nvfp4(&sc, &sh, self.eps) else {
                return Ok(None);
            };
            out.push((packed, scales, off, n));
            off += n;
        }
        Ok(Some(out))
    }
}

fn expand_mod_range(
    scale_rows: &Tensor,
    shift_rows: &Tensor,
    norm_w: &Tensor,
    segments: &[ModSegment],
    off: usize,
    n: usize,
    hidden: usize,
    dt: DType,
) -> R<(Tensor, Tensor)> {
    let mut sc_parts: Vec<Tensor> = Vec::new();
    let mut sh_parts: Vec<Tensor> = Vec::new();
    for seg in segments {
        let a = seg.start.max(off);
        let b = seg.stop.min(off + n);
        if a >= b {
            continue;
        }
        let len = b - a;
        let sc = scale_rows.narrow(0, seg.row, 1)?.to_dtype(dt)?;
        let sc = norm_w.broadcast_mul(&sc.add_scalar(1.0)?)?.add_scalar(-1.0)?;
        sc_parts.push(sc.broadcast_as(vec![len, hidden])?.contiguous()?);
        let sh = shift_rows.narrow(0, seg.row, 1)?.to_dtype(dt)?;
        sh_parts.push(sh.broadcast_as(vec![len, hidden])?.contiguous()?);
    }
    let sc_refs: Vec<&Tensor> = sc_parts.iter().collect();
    let sh_refs: Vec<&Tensor> = sh_parts.iter().collect();
    Ok((Tensor::cat(&sc_refs, 0)?, Tensor::cat(&sh_refs, 0)?))
}

pub struct BlockMods {
    pub shift_msa: Tensor,
    pub scale_msa: Tensor,
    pub gate_msa: Tensor,
    pub shift_mlp: Tensor,
    pub scale_mlp: Tensor,
    pub gate_mlp: Tensor,
}

impl BlockMods {
    pub fn from_cache(cache: &AdalnCache, block: usize, step: usize) -> R<Self> {
        Ok(Self {
            shift_msa: cache.chunk(block, step, 0)?,
            scale_msa: cache.chunk(block, step, 1)?,
            gate_msa: cache.chunk(block, step, 2)?,
            shift_mlp: cache.chunk(block, step, 3)?,
            scale_mlp: cache.chunk(block, step, 4)?,
            gate_mlp: cache.chunk(block, step, 5)?,
        })
    }
}

fn row_of(t: &Tensor, row: usize) -> R<Tensor> {
    t.narrow(0, row, 1)?.contiguous()
}

/// Строка модуляции каждого токена (I32 `[s]`) по сегментам — для слитых
/// ядер с таблицей модуляции. Сегменты одинаковы для всех блоков и шагов
/// прогона: тензор кэшируется, пока они не изменятся.
fn seg_index(segments: &[ModSegment], s: usize, device: Device) -> R<Tensor> {
    type Key = (Vec<(usize, usize, usize)>, usize, Device);
    static CACHE: std::sync::Mutex<Option<(Key, Tensor)>> = std::sync::Mutex::new(None);
    let key: Key = (segments.iter().map(|g| (g.start, g.stop, g.row)).collect(), s, device);
    let mut g = CACHE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((k, t)) = g.as_ref() {
        if *k == key {
            return Ok(t.clone());
        }
    }
    check_coverage(s, segments)?;
    let mut idx = vec![0i32; s];
    for seg in segments {
        for v in &mut idx[seg.start..seg.stop] {
            *v = seg.row as i32;
        }
    }
    let t = Tensor::from_vec(idx, vec![s], device)?;
    *g = Some((key, t.clone()));
    Ok(t)
}

/// Формат слитого квант-пути блока: q-проекция и fc1 в одном block-scale
/// кванте (NVFP4 или MXFP8).
fn quant_fused_fmt(l: &Lin) -> Option<DType> {
    l.0.quant_dtype().filter(|x| matches!(x, DType::NVFP4 | DType::MXFP6 | DType::MXFP8))
}

fn check_coverage(rows: usize, segments: &[ModSegment]) -> R<()> {
    let mut cursor = 0usize;
    for seg in segments {
        if seg.start != cursor {
            return Err(SynaptixError::Other(format!(
                "модуляция: разрыв сегментов, ожидалось {cursor}, получено {}",
                seg.start
            )));
        }
        cursor = seg.stop;
    }
    if cursor != rows {
        return Err(SynaptixError::Other(format!(
            "модуляция: сегменты покрывают {cursor} строк из {rows}"
        )));
    }
    Ok(())
}

const MOD_CHUNK_ROWS: usize = 16384;

fn mod_scale_shift(
    h: &Tensor,
    shift: &Tensor,
    scale: &Tensor,
    segments: &[ModSegment],
) -> R<Tensor> {
    let dims = h.dims().to_vec();
    check_coverage(dims[0], segments)?;
    let mut out = Tensor::empty_uninit(vec![1, dims[0], dims[1]], h.dtype(), h.device())?;
    for seg in segments {
        if seg.stop == seg.start {
            continue;
        }
        let s = row_of(scale, seg.row)?;
        let sh = row_of(shift, seg.row)?;
        let mut off = seg.start;
        while off < seg.stop {
            let n = MOD_CHUNK_ROWS.min(seg.stop - off);
            let part = h.narrow(0, off, n)?.contiguous()?;
            let y = match part.fused_mod_row(&s, &sh) {
                Ok(y) => y,
                Err(_) => part.broadcast_mul(&s.add_scalar(1.0)?)?.broadcast_add(&sh)?,
            };
            out.copy_rows_from(off, &y.reshape(vec![1, n, dims[1]])?)?;
            off += n;
        }
    }
    out.reshape(dims)
}

fn mod_gate(x: &Tensor, other: &Tensor, gate: &Tensor, segments: &[ModSegment]) -> R<Tensor> {
    let dims = x.dims().to_vec();
    check_coverage(dims[0], segments)?;
    // Одним запуском по таблице gate (то же округление, что fused_gate_residual).
    if matches!(x.device(), Device::Cuda(_)) && gate.dtype() == x.dtype() && other.dtype() == x.dtype() {
        if let Ok(ridx) = seg_index(segments, dims[0], x.device()) {
            if let Ok(y) = x.gate_residual_seg(&other.reshape(dims.clone())?, gate, &ridx) {
                return Ok(y);
            }
        }
    }
    let mut out = Tensor::empty_uninit(vec![1, dims[0], dims[1]], x.dtype(), x.device())?;
    for seg in segments {
        if seg.stop == seg.start {
            continue;
        }
        let g = row_of(gate, seg.row)?;
        let mut off = seg.start;
        while off < seg.stop {
            let n = MOD_CHUNK_ROWS.min(seg.stop - off);
            let xp = x.narrow(0, off, n)?.contiguous()?;
            let op = other.narrow(0, off, n)?.contiguous()?;
            let y = match xp.fused_gate_residual(&op, &g) {
                Ok(y) => y,
                Err(_) => xp.add(&op.broadcast_mul(&g)?)?,
            };
            out.copy_rows_from(off, &y.reshape(vec![1, n, dims[1]])?)?;
            off += n;
        }
    }
    out.reshape(dims)
}

pub struct FinalLayer {
    norm: Tensor,
    video_out: Lin,
    audio_out: Lin,
    eps: f32,
}

impl FinalLayer {
    pub fn load(ckpt: &H3Checkpoint, cfg: &H3Config, compute: DType) -> Result<Self, H3Error> {
        Ok(Self {
            norm: ckpt.get_as("final_layer.norm.weight", compute)?,
            video_out: Lin::load_exact(ckpt, "final_layer.video_out", true, DType::F32)?,
            audio_out: Lin::load_exact(ckpt, "final_layer.audio_out", true, DType::F32)?,
            eps: cfg.final_norm_eps,
        })
    }

    pub fn forward(
        &self,
        x: &Tensor,
        shift: &Tensor,
        scale: &Tensor,
        video_seg: (usize, usize, usize),
        audio_seg: (usize, usize, usize),
    ) -> R<(Tensor, Tensor)> {
        let head = |seg: (usize, usize, usize), lin: &Lin| -> R<Tensor> {
            let (a, b, row) = seg;
            let part = x.narrow(0, a, b - a)?.contiguous()?;
            let n = rms_norm(&part, &self.norm, self.eps)?;
            let s = row_of(scale, row)?;
            let sh = row_of(shift, row)?;
            let m = match n.fused_mod_row(&s, &sh) {
                Ok(y) => y,
                Err(_) => n.broadcast_mul(&s.add_scalar(1.0)?)?.broadcast_add(&sh)?,
            };
            lin.forward(&m.to_dtype(DType::F32)?)
        };
        Ok((head(video_seg, &self.video_out)?, head(audio_seg, &self.audio_out)?))
    }
}

pub struct H3Dit {
    pub cfg: H3Config,
    video_patch: Lin,
    audio_patch: Lin,
    condition: Lin,
    token_refiner: TokenRefiner,
    blocks: Vec<DiTBlock>,
    final_layer: FinalLayer,
    time_embedder: TimeEmbedder,
    adaln_blocks: Vec<AdalnProj>,
    adaln_final: AdalnProj,
    inv_freq: Vec<f32>,
    device: Device,
    compute: DType,
    stream: Option<Arc<H3Checkpoint>>,
    /// Блоки `host_from..` лежат на хосте и стримятся в forward.
    host_from: usize,
    /// Pinned-зеркало хостовых блоков: подкачка — DMA прямо из него, без
    /// копии через staging-буфер на каждом шаге (её делал процессор, ~5 ГБ/с).
    mirror: Option<synaptix_core::device::cuda::PinMirrorGuard>,
    /// Копии хостовых блоков `host_from..host_from+len` на карте, поднятые
    /// по ходу денойза ([`H3Dit::adapt_resident`]): запас под активации
    /// меряется по факту шага, а не задаётся числом при загрузке.
    promoted: std::sync::RwLock<Vec<DiTBlock>>,
    /// Размер блока на карте (оценка), байт.
    blk_bytes: usize,
    /// Потолок поднятых блоков после нехватки памяти на шаге (иначе повтор
    /// шага поднял бы их снова).
    promote_cap: std::sync::atomic::AtomicUsize,
    /// Разрешён ли автоподъём блоков (приостанавливается на грубой стадии SPEED,
    /// чтобы не поднять лишнего под меньшее разрешение).
    adapt_enabled: std::sync::atomic::AtomicBool,
    /// Минимум свободной видеопамяти у драйвера с прошлого замера (поток
    /// [`FreeWatch`]): пик шага по факту, вместе с буферами вне пула
    /// (FP8-внимание берёт их у драйвера напрямую).
    free_watch: Option<FreeWatch>,
    /// Путь к модели на диске (для автопоиска предиктора Veda-Sparse рядом с ней).
    source_path: std::path::PathBuf,
    /// Вариант модели (`Ref2va` / `Fl2va`).
    variant: crate::config::H3Variant,
}

/// Фоновый замер минимума свободной видеопамяти (раз в 10 мс).
struct FreeWatch {
    min_free: Arc<std::sync::atomic::AtomicUsize>,
    stop: Arc<std::sync::atomic::AtomicBool>,
}

impl FreeWatch {
    fn start(device: Device) -> Option<Self> {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        let Device::Cuda(_) = device else { return None };
        let min_free = Arc::new(AtomicUsize::new(usize::MAX));
        let stop = Arc::new(AtomicBool::new(false));
        let (m, st) = (min_free.clone(), stop.clone());
        std::thread::Builder::new()
            .name("h3-free-watch".into())
            .spawn(move || {
                while !st.load(Ordering::Relaxed) {
                    let f = crate::memory::free_vram(device);
                    if f > 0 {
                        m.fetch_min(f, Ordering::Relaxed);
                    }
                    std::thread::sleep(std::time::Duration::from_millis(10));
                }
            })
            .ok()?;
        Some(Self { min_free, stop })
    }

    /// Минимум свободного с прошлого вызова; замер начинается заново.
    fn take(&self) -> Option<usize> {
        match self.min_free.swap(usize::MAX, std::sync::atomic::Ordering::Relaxed) {
            usize::MAX => None,
            v => Some(v),
        }
    }
}

impl Drop for FreeWatch {
    fn drop(&mut self) {
        self.stop.store(true, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Запас сверх замеренного пика, когда блоки поднимаются на карту (покрывает
/// два буфера стриминга блоков + кэш FP8 KV и буферы sparse-роутинга).
const ADAPT_MARGIN: usize = 2 << 30;

impl H3Dit {
    pub fn load(
        ckpt: &H3Checkpoint,
        device: Device,
        compute: DType,
        quant: DType,
    ) -> Result<Self, H3Error> {
        Self::load_with(ckpt, device, compute, quant, false)
    }

    pub fn load_with(
        ckpt: &H3Checkpoint,
        device: Device,
        compute: DType,
        quant: DType,
        keep_adaln: bool,
    ) -> Result<Self, H3Error> {
        let cfg = ckpt.config.clone();
        let nblocks = runtime::nblocks_cap().unwrap_or(cfg.num_layers).min(cfg.num_layers);

        let video_patch = Lin::load_exact(ckpt, "video_patch_proj", true, DType::F32)?;
        let audio_patch = Lin::load_exact(ckpt, "audio_patch_proj", true, DType::F32)?;
        let condition = Lin::load(ckpt, "condition_proj", true, quant, compute)?;
        let token_refiner = TokenRefiner::load(ckpt, &cfg, quant, compute)?;

        // Блоки, которым не хватило VRAM, уезжают на хост и стримятся в
        // forward. Раньше режим памяти на загрузку не влиял: MXFP8 (~20 ГБ)
        // и dense (~38 ГБ) на карте 24 ГБ падали OOM посреди загрузки.
        let mode = crate::memory::H3MemoryMode::current();
        let cuda = matches!(device, Device::Cuda(_));
        let (blk_q, blk_dense) = block_bytes(ckpt, quant, compute);
        // Место, которое должно остаться после резидентных блоков: два
        // стримящихся блока (текущий + префетч), сырой вес под квантование
        // и запас на хвост модели.
        // LoRA резидентных блоков уже вычтена из free_vram по ходу загрузки, а
        // хостовые уедут на хост; в запасе нужны только 2 стримящихся блока LoRA (~60 МБ).
        let lora = if ckpt.has_lora() { 64usize << 20 } else { 0 };
        let reserve = 2 * blk_q + blk_dense / 2 + (1usize << 30) + runtime::load_reserve_bytes() + lora;
        let mut host_from = match mode {
            crate::memory::H3MemoryMode::BlockOffload if cuda => 0,
            _ => nblocks,
        };
        let mut blocks = Vec::with_capacity(nblocks);
        let mut mirror: Option<synaptix_core::device::cuda::PinMirrorGuard> = None;
        for i in 0..nblocks {
            synaptix_core::gen_status::phase(format!("загрузка DiT: блок {}/{nblocks}", i + 1));
            synaptix_core::gen_status::blocks(host_from.min(i), nblocks);
            if cuda
                && host_from == nblocks
                && mode == crate::memory::H3MemoryMode::Auto
                && crate::memory::free_vram(device) < reserve + blk_q
            {
                host_from = i;
                eprintln!(
                    "[h3] VRAM кончилась на блоке {i}/{nblocks} — блоки {i}..{nblocks} на хост, стримятся в forward"
                );
                // Хостовые блоки лежат дважды (pageable и pinned) — зеркало,
                // только если RAM хватает с запасом.
                let need = (nblocks - i) * blk_q;
                if crate::memory::mem_available() > 2 * need + (8usize << 30) {
                    mirror = Some(synaptix_core::device::cuda::PinMirrorGuard::new());
                } else {
                    eprintln!("[h3] RAM мало для pinned-зеркала блоков ({:.1} ГБ) — подкачка через staging", need as f64 / 1e9);
                }
            }
            // Сырые bf16-веса блока (~0.5 ГБ) — H2D через pinned-конвейер,
            // а не pageable-копией из mmap (1.7 ГБ/с на всю загрузку).
            // Пока блок едет на карту, страницы следующего подкачиваются с
            // диска в page cache — чтение mmap перекрывается с H2D.
            let blk = std::thread::scope(|sc| {
                if i + 1 < nblocks {
                    sc.spawn(|| prefetch_block(ckpt, i + 1));
                }
                synaptix_core::device::cuda::set_offload_pinned(true);
                let r = DiTBlock::load(ckpt, i, &cfg, quant, compute);
                synaptix_core::device::cuda::set_offload_pinned(false);
                r
            })?;
            if i >= host_from {
                synaptix_core::device::cuda::set_offload_pinned(true);
                let host = blk.to_device(Device::Cpu);
                synaptix_core::device::cuda::set_offload_pinned(false);
                blocks.push(host?);
                drop(blk);
                if mirror.is_some() {
                    // Прогрев: копия в зеркало сейчас, а не на первом шаге.
                    synaptix_core::device::cuda::set_pin_mirror(true);
                    let warm = blocks[i].to_device(device);
                    synaptix_core::device::cuda::set_pin_mirror(false);
                    drop(warm?);
                }
            } else {
                blocks.push(blk);
            }
            crate::memory::trim_pool(device);
        }
        let fmt = ckpt
            .infos()
            .find(|(n, _, _)| n.starts_with("blocks.0.") && n.contains(".mlp.") && n.ends_with(".weight"))
            .map(|(_, dt, _)| if dt.is_quantized() { dt } else { quant })
            .unwrap_or(quant);
        let resident = host_from.min(nblocks);
        eprintln!(
            "[h3] DiT {fmt:?}/{compute:?}: блоков на карте {resident}, на хосте {} (блок {:.2} ГБ), запас под денойз {:.1} ГБ, свободно {:.1} ГБ{}",
            nblocks - resident,
            blk_q as f64 / 1e9,
            reserve as f64 / 1e9,
            crate::memory::free_vram(device) as f64 / 1e9,
            if mirror.is_some() { ", хост — pinned-зеркало" } else { "" }
        );
        let final_layer = FinalLayer::load(ckpt, &cfg, compute)?;

        let time_embedder = TimeEmbedder::new(
            ckpt.get_as("time_embedder.proj_in.weight", DType::F32)?,
            ckpt.get_as("time_embedder.proj_in.bias", DType::F32)?,
            ckpt.get_as("time_embedder.proj_out.weight", DType::F32)?,
            ckpt.get_as("time_embedder.proj_out.bias", DType::F32)?,
            cfg.timestep_input_dim,
        );

        let mut adaln_blocks = Vec::new();
        if keep_adaln {
            for i in 0..nblocks {
                adaln_blocks.push(load_adaln(ckpt, &format!("blocks.{i}.adaln_proj"), &cfg, ADALN_CHUNKS, crate::config::ADALN_MODALITIES)?);
            }
        }
        let adaln_final = load_adaln(
            ckpt,
            "final_layer.adaln_proj",
            &cfg,
            FINAL_ADALN_CHUNKS,
            1,
        )?;

        let inv_freq = read_inv_freq(&ckpt.get_as("rope.inv_freq", DType::F32)?)?;

        Ok(Self {
            cfg,
            video_patch,
            audio_patch,
            condition,
            token_refiner,
            blocks,
            final_layer,
            time_embedder,
            adaln_blocks,
            adaln_final,
            inv_freq,
            device,
            compute,
            stream: None,
            host_from,
            mirror,
            promoted: std::sync::RwLock::new(Vec::new()),
            blk_bytes: blk_q,
            promote_cap: std::sync::atomic::AtomicUsize::new(usize::MAX),
            adapt_enabled: std::sync::atomic::AtomicBool::new(true),
            free_watch: if host_from < nblocks { FreeWatch::start(device) } else { None },
            source_path: match &ckpt.source {
                crate::source::H3Source::Dir { root, .. } => root.clone(),
                crate::source::H3Source::Bundle { path, .. } => path.clone(),
            },
            variant: match &ckpt.source {
                crate::source::H3Source::Dir { variant, .. }
                | crate::source::H3Source::Bundle { variant, .. } => *variant,
            },
        })
    }

    pub fn source_path(&self) -> &std::path::Path {
        &self.source_path
    }

    pub fn variant(&self) -> crate::config::H3Variant {
        self.variant
    }

    /// Сколько блоков лежит на устройстве (с поднятыми по ходу); остальные
    /// стримятся с хоста.
    pub fn resident_blocks(&self) -> usize {
        let extra = self.promoted.read().map(|p| p.len()).unwrap_or(0);
        (self.host_from + extra).min(self.blocks.len())
    }

    /// Подстройка раскладки после шага денойза по факту: пик пула за шаг
    /// минус живое сейчас — временные активации шага; свободное у драйвера
    /// сверх них и запаса `margin` занимают блоки с хоста (каждый — минус
    /// подкачка на всех следующих шагах). Сбрасывает счётчик пика под
    /// следующий шаг. Возвращает, сколько блоков поднято.
    pub fn adapt_resident(&self, margin: usize) -> R<usize> {
        if !self.adapt_enabled.load(std::sync::atomic::Ordering::Relaxed) {
            return Ok(0);
        }
        let Device::Cuda(_) = self.device else { return Ok(0) };
        let Some(watch) = &self.free_watch else { return Ok(0) };
        let n = self.blocks.len();
        let Some(min_free) = watch.take() else { return Ok(0) };
        crate::memory::trim_pool(self.device);
        let mut promoted = self.promoted.write().map_err(|_| SynaptixError::Other("h3: promoted отравлен".into()))?;
        let next = self.host_from + promoted.len();
        let blk = self.blk_bytes.max(1);
        // Пока на хосте что-то остаётся, двое буферов подкачки нужны; когда
        // поднимается всё — они освобождаются, это запас сверху.
        let room = min_free.saturating_sub(margin);
        let cap = self.promote_cap.load(std::sync::atomic::Ordering::Relaxed);
        let k = (room / blk).min(n.saturating_sub(next)).min(cap.saturating_sub(promoted.len()));
        let mirror = self.mirror.is_some();
        let mut up = 0;
        for i in next..next + k {
            synaptix_core::device::cuda::set_offload_pinned(true);
            synaptix_core::device::cuda::set_pin_mirror(mirror);
            let b = self.blocks[i].to_device(self.device);
            synaptix_core::device::cuda::set_pin_mirror(false);
            synaptix_core::device::cuda::set_offload_pinned(false);
            match b {
                Ok(b) => {
                    promoted.push(b);
                    up += 1;
                }
                Err(_) => break,
            }
        }
        drop(promoted);
        if up > 0 {
            eprintln!(
                "[h3] по факту шага: минимум свободного {:.1} ГБ → ещё {up} блоков на карту, на карте {}/{n}",
                min_free as f64 / 1e9,
                self.resident_blocks()
            );
            // Замер — уже с новыми блоками.
            watch.take();
        }
        synaptix_core::gen_status::blocks(self.resident_blocks(), n);
        Ok(up)
    }

    /// Замер пика заново (перед денойзом: загрузка и adaLN не в счёт).
    pub fn reset_free_watch(&self) {
        if let Some(w) = &self.free_watch {
            w.take();
        }
    }

    /// Включить/приостановить автоподъём блоков с хоста.
    pub fn set_adapt_resident(&self, on: bool) {
        self.adapt_enabled.store(on, std::sync::atomic::Ordering::Relaxed);
    }

    /// Нехватка видеопамяти на шаге: вернуть на хост половину поднятых по
    /// ходу блоков (не меньше одного). `false` — отдавать нечего.
    pub fn shed_promoted(&self) -> bool {
        let Ok(mut p) = self.promoted.write() else { return false };
        if p.is_empty() {
            return false;
        }
        let keep = p.len() / 2;
        p.truncate(keep);
        self.promote_cap.store(keep, std::sync::atomic::Ordering::Relaxed);
        drop(p);
        crate::memory::trim_pool(self.device);
        if let Some(w) = &self.free_watch {
            w.take();
        }
        eprintln!("[h3] видеопамять кончилась на шаге — часть поднятых блоков снова на хосте, на карте {}/{}", self.resident_blocks(), self.blocks.len());
        synaptix_core::gen_status::blocks(self.resident_blocks(), self.blocks.len());
        true
    }

    /// Проход по блокам: резидентные как есть, остальные приезжают с хоста,
    /// следующий префетчится на loader-стриме во время счёта текущего
    /// (та же схема, что `DecoderModel::for_each_block` у LLM).
    fn for_each_block<F>(&self, mut body: F) -> R<()>
    where
        F: FnMut(usize, &DiTBlock) -> R<()>,
    {
        let n = self.blocks.len();
        let base = self.host_from.min(n);
        let ord = match self.device {
            Device::Cuda(o) if base < n => o,
            _ => {
                for (i, b) in self.blocks.iter().enumerate() {
                    body(i, b)?;
                }
                return Ok(());
            }
        };
        let poisoned = || SynaptixError::Other("h3: promoted отравлен".into());
        // Блоки на карте (свои и поднятые раньше) — подряд.
        let done = {
            let p = self.promoted.read().map_err(|_| poisoned())?;
            for (i, b) in self.blocks[..base].iter().enumerate() {
                body(i, b)?;
            }
            for (k, b) in p.iter().enumerate() {
                body(base + k, b)?;
            }
            (base + p.len()).min(n)
        };
        // Пик шага уже виден по пройденным блокам (все блоки одной формы):
        // свободное сверх него занимают блоки с хоста — с этого же прохода.
        if done < n {
            self.adapt_resident(ADAPT_MARGIN)?;
        }
        let first = {
            let p = self.promoted.read().map_err(|_| poisoned())?;
            let upto = (base + p.len()).min(n);
            for i in done..upto {
                body(i, &p[i - base])?;
            }
            upto
        };
        if first >= n {
            return Ok(());
        }
        let dev = self.device;
        let ls = synaptix_core::device::cuda::loader_stream(ord)?;
        let mirror = self.mirror.is_some();
        synaptix_core::device::cuda::set_offload_pinned(true);
        synaptix_core::device::cuda::set_pin_mirror(mirror);
        let mut staged = Some(self.blocks[first].to_device(dev));
        synaptix_core::device::cuda::set_pin_mirror(false);
        let mut result = Ok(());
        for idx in first..n {
            let cur = match staged.take() {
                Some(Ok(b)) => b,
                Some(Err(e)) => {
                    result = Err(e);
                    break;
                }
                None => unreachable!(),
            };
            let lsc = ls.clone();
            let (step, next) = std::thread::scope(|sp| {
                let h = (idx + 1 < n).then(|| {
                    sp.spawn(move || {
                        synaptix_core::device::cuda::set_alloc_stream(Some(lsc.clone()));
                        synaptix_core::device::cuda::set_offload_pinned(true);
                        synaptix_core::device::cuda::set_pin_mirror(mirror);
                        let r = self.blocks[idx + 1].to_device(dev);
                        let _ = lsc.synchronize();
                        synaptix_core::device::cuda::set_pin_mirror(false);
                        synaptix_core::device::cuda::set_offload_pinned(false);
                        synaptix_core::device::cuda::set_alloc_stream(None);
                        r
                    })
                });
                let step = body(idx, &cur);
                let next = h.map(|h| {
                    h.join().unwrap_or_else(|_| {
                        Err(SynaptixError::Other("h3: поток префетча блока упал".into()))
                    })
                });
                (step, next)
            });
            // Освобождение буферов блока стоит в хвосте compute-стрима: без
            // синка пул считает их занятыми и берёт под следующий блок новые
            // сегменты (см. тот же комментарий у LLM).
            if let Ok(cs) = synaptix_core::device::cuda::default_stream(ord) {
                let _ = cs.synchronize();
            }
            drop(cur);
            if let Err(e) = step {
                result = Err(e);
                break;
            }
            staged = next;
        }
        synaptix_core::device::cuda::set_offload_pinned(false);
        result
    }

    pub fn with_stream(mut self, ckpt: Arc<H3Checkpoint>) -> Self {
        self.stream = Some(ckpt);
        self
    }

    pub fn num_blocks(&self) -> usize {
        self.blocks.len()
    }

    pub fn compute_dtype(&self) -> DType {
        self.compute
    }

    pub fn device(&self) -> Device {
        self.device
    }

    pub fn inv_freq(&self) -> &[f32] {
        &self.inv_freq
    }

    pub fn rope_tables(&self, positions: &[[f64; 3]]) -> Result<RopeTables, H3Error> {
        RopeTables::build(positions, &self.inv_freq, self.device)
    }

    pub fn refine_text(&self, states: &Tensor) -> R<Tensor> {
        if states.dims()[states.rank() - 1] == self.cfg.hidden_size {
            return Ok(states.clone());
        }
        let x = states.to_dtype(self.compute)?;
        let x = if x.rank() == 3 {
            x.reshape(vec![x.dims()[1], x.dims()[2]])?
        } else {
            x
        };
        let h = self.condition.forward(&x)?;
        self.token_refiner.forward(&h)
    }

    pub fn embed_video(&self, rows: &Tensor) -> R<Tensor> {
        self.video_patch.forward(&rows.to_dtype(DType::F32)?)?.to_dtype(self.compute)
    }

    pub fn embed_audio(&self, rows: &Tensor) -> R<Tensor> {
        self.audio_patch.forward(&rows.to_dtype(DType::F32)?)?.to_dtype(self.compute)
    }

    pub fn time_embed(&self, vals: &[f32]) -> R<Tensor> {
        self.time_embedder.forward(vals, self.device)
    }

    pub fn adaln_block(&self, idx: usize) -> Option<&AdalnProj> {
        self.adaln_blocks.get(idx)
    }

    pub fn adaln_final(&self) -> &AdalnProj {
        &self.adaln_final
    }

    pub fn checkpoint(&self) -> Option<&Arc<H3Checkpoint>> {
        self.stream.as_ref()
    }

    pub fn build_adaln_cache(
        &self,
        plan: &AdalnPlan,
        ckpt: &H3Checkpoint,
        cache_dtype: DType,
    ) -> Result<AdalnCache, H3Error> {
        let steps = plan.steps();
        let rows = plan.rows();
        let hidden = self.cfg.hidden_size;
        let nblocks = self.blocks.len();
        // Шаги, чьи выходы уже на диске, берутся оттуда; веса проекций
        // читаются, только если недостаёт хоть одного шага.
        let disk = crate::adaln_disk::DiskCache::open(ckpt, cache_dtype);
        let mut per_step: Vec<Option<Vec<Tensor>>> = plan
            .timesteps
            .iter()
            .map(|v| disk.as_ref().and_then(|d| d.load(v, nblocks + 1, self.device)))
            .collect();
        let missing: Vec<usize> = (0..steps).filter(|&s| per_step[s].is_none()).collect();
        if !missing.is_empty() {
            let t_embs: Vec<Tensor> = missing
                .iter()
                .map(|&s| self.time_embed(&plan.timesteps[s]).map_err(H3Error::from))
                .collect::<Result<_, _>>()?;
            let mut computed: Vec<Vec<Tensor>> = missing.iter().map(|_| Vec::with_capacity(nblocks + 1)).collect();
            for i in 0..nblocks {
                // Проекция adaLN блока — 520М параметров (1 ГБ bf16): H2D через
                // pinned-конвейер (многопоточный memcpy mmap→pinned + async DMA),
                // а не pageable-копией прямо из mmap (~3.6 ГБ/с).
                let loaded;
                let proj = match self.adaln_blocks.get(i) {
                    Some(p) => p,
                    None => {
                        synaptix_core::device::cuda::set_offload_pinned(true);
                        let r = load_adaln(
                            ckpt,
                            &format!("blocks.{i}.adaln_proj"),
                            &self.cfg,
                            ADALN_CHUNKS,
                            crate::config::ADALN_MODALITIES,
                        );
                        synaptix_core::device::cuda::set_offload_pinned(false);
                        loaded = r?;
                        &loaded
                    }
                };
                for (k, t) in t_embs.iter().enumerate() {
                    computed[k].push(cast(proj.forward(t)?, cache_dtype)?);
                }
            }
            for (k, t) in t_embs.iter().enumerate() {
                computed[k].push(cast(self.adaln_final.forward(t)?, cache_dtype)?);
            }
            for (k, out) in computed.into_iter().enumerate() {
                let s = missing[k];
                if let Some(d) = &disk {
                    d.store(&plan.timesteps[s], &out);
                }
                per_step[s] = Some(out);
            }
        }
        let per_step: Vec<Vec<Tensor>> = per_step.into_iter().map(|o| o.unwrap_or_default()).collect();
        let column = |i: usize| -> Result<Tensor, H3Error> {
            crate::adaln::stack_steps(per_step.iter().map(|v| v[i].clone()).collect(), cache_dtype)
        };
        let blocks = (0..nblocks).map(column).collect::<Result<Vec<_>, _>>()?;
        let final_layer = column(nblocks)?;

        Ok(AdalnCache::new(blocks, final_layer, rows, plan.final_rows(), hidden, steps))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        hidden: &Tensor,
        cache: &AdalnCache,
        step: usize,
        segments: &[ModSegment],
        rope: &RopeTables,
        video_seg: (usize, usize, usize),
        audio_seg: (usize, usize, usize),
    ) -> R<(Tensor, Tensor)> {
        let prof = runtime::h3_blk_prof();
        if prof {
            eprintln!("[h3-blk] вход · {}", crate::pipeline::tensor_stats("hidden", hidden));
        }
        if step == crate::pipeline::dump_step() {
            crate::pipeline::dump_tensor("hidden", hidden);
            crate::pipeline::dump_tensor("rope_cos", &rope.cos);
            crate::pipeline::dump_tensor("rope_sin", &rope.sin);
            crate::pipeline::dump_text(
                "layout",
                &format!(
                    "{{\"segments\": {:?}, \"video_seg\": {:?}, \"audio_seg\": {:?}, \"rot_dim\": {}}}",
                    segments.iter().map(|s| [s.start, s.stop, s.row]).collect::<Vec<_>>(),
                    [video_seg.0, video_seg.1, video_seg.2],
                    [audio_seg.0, audio_seg.1, audio_seg.2],
                    rope.rot_dim
                ),
            );
            for i in 0..self.blocks.len() {
                for c in 0..ADALN_CHUNKS {
                    crate::pipeline::dump_tensor(
                        &format!("mod_b{i}_c{c}"),
                        &cache.chunk(i, step, c)?,
                    );
                }
            }
        }
        let mut h = hidden.clone();
        self.for_each_block(|i, block| {
            let _veda_sp = crate::veda::layer_ptrs(i).and_then(|(pq, pqs, pk, pks)| {
                synaptix_core::precision::attention_sparse().map(|mut sp| {
                    sp.veda_pq = pq;
                    sp.veda_pqs = pqs;
                    sp.veda_pk = pk;
                    sp.veda_pks = pks;
                    synaptix_core::precision::AttentionSparseGuard::new(Some(sp))
                })
            });
            let mods = BlockMods::from_cache(cache, i, step)?;
            h = block.forward(&h, &mods, segments, rope, i)?;
            if step == crate::pipeline::dump_step() && (i < 2 || i % 5 == 0) {
                crate::pipeline::dump_tensor(&format!("blk_{i}"), &h);
            }
            if prof {
                eprintln!("[h3-blk] блок {i} · {}", crate::pipeline::tensor_stats("h", &h));
            }
            Ok(())
        })?;
        let shift = cache.final_chunk(step, 0)?;
        let scale = cache.final_chunk(step, 1)?;
        let (v, a) = self.final_layer.forward(&h, &shift, &scale, video_seg, audio_seg)?;
        if step == crate::pipeline::dump_step() {
            crate::pipeline::dump_tensor("h_last", &h);
            crate::pipeline::dump_tensor("v_out", &v);
            crate::pipeline::dump_tensor("a_out", &a);
            crate::pipeline::dump_tensor("final_shift", &shift);
            crate::pipeline::dump_tensor("final_scale", &scale);
        }
        if prof {
            eprintln!(
                "[h3-blk] голова video_seg {video_seg:?} audio_seg {audio_seg:?} · {} · {}",
                crate::pipeline::tensor_stats("v_out", &v),
                crate::pipeline::tensor_stats("a_out", &a)
            );
        }
        Ok((v, a))
    }
}

/// Привести выход adaLN к dtype кэша (поэлементно — тот же результат, что
/// приведение после склейки шагов).
fn cast(t: Tensor, dtype: DType) -> R<Tensor> {
    if t.dtype() == dtype { Ok(t) } else { t.to_dtype(dtype) }
}

fn load_adaln(
    ckpt: &H3Checkpoint,
    prefix: &str,
    cfg: &H3Config,
    expand: usize,
    modalities: usize,
) -> Result<AdalnProj, H3Error> {
    let mut w = ckpt.get_as(&format!("{prefix}.linear.weight"), DType::F32)?;
    let mut b = ckpt.get_as(&format!("{prefix}.linear.bias"), DType::F32)?;
    let folded = w.dims().get(1).copied() != Some(cfg.hidden_size)
        && ckpt.infos().any(|(n, _, _)| n == "adaln_basis")
        && ckpt.infos().any(|(n, _, _)| n == "adaln_mean");
    if folded {
        let basis = ckpt.get_as("adaln_basis", DType::F32)?;
        let mean = ckpt.get_as("adaln_mean", DType::F32)?;
        let bt = basis.transpose(0, 1)?.contiguous()?;
        let mean_col = mean.reshape(vec![mean.dims()[0], 1])?;
        if let Some((a, b_lora)) = ckpt.lora_pair(&format!("{prefix}.linear"), DType::F32)? {
            let a_proj = a.matmul(&bt)?;
            w = w.add(&b_lora.matmul(&a_proj)?)?;
            let a_mean = a.matmul(&mean_col)?;
            let b_delta = b_lora.matmul(&a_mean)?.reshape(vec![b.dims()[0]])?;
            b = b.add(&b_delta)?;
        }
        if let Some(d) = ckpt.lora_diff(&format!("{prefix}.linear"), DType::F32)? {
            w = w.add(&d.matmul(&bt)?)?;
            let b_delta = d.matmul(&mean_col)?.reshape(vec![b.dims()[0]])?;
            b = b.add(&b_delta)?;
        }
        return Ok(AdalnProj::new_folded(w, b, expand, modalities, cfg.hidden_size, basis, mean));
    }
    if let Some(d) = ckpt.lora_delta(&format!("{prefix}.linear"), DType::F32)? {
        w = w.add(&d)?;
    }
    if let Some(d) = ckpt.lora_diff(&format!("{prefix}.linear"), DType::F32)? {
        w = w.add(&d)?;
    }
    Ok(AdalnProj::new(w, b, expand, modalities, cfg.hidden_size))
}

/// Размер одного DiT-блока: (в выбранном кванте, плотный в `compute`).
pub fn block_bytes(ckpt: &H3Checkpoint, quant: DType, compute: DType) -> (usize, usize) {
    let cbytes = compute.bytes_for_numel(1).max(1);
    let (mut q, mut dense) = (0usize, 0usize);
    for (name, dt, shape) in ckpt.infos() {
        if !name.starts_with("blocks.0.") || name.contains("adaln_proj") {
            continue;
        }
        let numel: usize = shape.iter().product();
        let d = numel * cbytes;
        dense += d;
        let quantizable = shape.len() == 2
            && name.ends_with(".weight")
            && (name.contains(".attn.") || name.contains(".mlp."))
            && dt != DType::F32;
        // квантованный бандл: формат веса — как лежит в файле
        let fmt = if dt.is_quantized() { dt } else { quant };
        q += match fmt {
            DType::NVFP4 if quantizable => numel / 2 + numel / 16,
            DType::MXFP6 if quantizable => numel * 3 / 4 + numel / 32,
            DType::MXFP8 if quantizable => numel + numel / 32,
            _ => d,
        };
    }
    (q, dense)
}

pub fn dit_resident_bytes(
    ckpt: &H3Checkpoint,
    quant: DType,
    compute: DType,
    include_adaln: bool,
) -> usize {
    let qbits = |n: usize, k: usize, dt: DType| -> Option<usize> {
        match if dt.is_quantized() { dt } else { quant } {
            DType::NVFP4 if n % 64 == 0 && k % 64 == 0 => Some(n * k / 2 + n * k / 16),
            DType::MXFP6 if k % 32 == 0 => Some(n * k * 3 / 4 + n * k / 32),
            DType::MXFP8 if k % 32 == 0 => Some(n * k + n * k / 32),
            _ => None,
        }
    };
    let cbytes = compute.bytes_for_numel(1).max(1);
    let mut total = 0usize;
    for (name, dt, shape) in ckpt.infos() {
        if !include_adaln && name.contains("adaln_proj") && name.contains("blocks.") {
            continue;
        }
        let numel: usize = shape.iter().product();
        let quantizable = shape.len() == 2
            && name.ends_with(".weight")
            && (name.contains(".attn.") || name.contains(".mlp."))
            && dt != DType::F32;
        total += if quantizable {
            qbits(shape[0], shape[1], dt).unwrap_or(numel * cbytes)
        } else if dt == DType::F32 {
            numel * 4
        } else {
            numel * cbytes
        };
    }
    total
}
