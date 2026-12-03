//! K-VAE в раскладке «каналы последними» `[T, H, W, C]` (батч 1) для карты в
//! BF16/F16: та же математика, что [`crate::vae`], без перестановок
//! NCHW↔NHWC на каждой свёртке.
//! - 3×3×3 и 1×3×3 — `conv3d_ndhwc` (сумма 2D-свёрток по кадрам-батчу);
//! - свёртки только по времени (2×1×1, 3×1×1, в т. ч. шаг 2) и 1×1×1 — один GEMM
//!   по склейке соседних кадров вдоль каналов;
//! - нормы — `chan_rms_mod_cl` (норма по каналам + модуляция латентом + SiLU);
//! - вход энкодера (3 канала) и выход декодера (3 канала) — через NCDHW-путь.

use std::cell::RefCell;

use synaptix_core::{
    error::{Result, SynaptixError},
    tensor::Tensor,
};
use synaptix_nn::linear::Linear;
use synaptix_nn::module::Module;
use synaptix_ops::conv::conv3d::conv3d;

use crate::vae::{SEGMENT_FRAMES, TEMPORAL};

type Get<'a> = dyn Fn(&str) -> Result<Tensor> + 'a;

/// `[1, C, T, H, W]` → `[T, H, W, C]`.
pub fn to_cl(x: &Tensor) -> Result<Tensor> {
    let d = x.dims();
    x.reshape(vec![d[1], d[2], d[3], d[4]])?.permute(vec![1, 2, 3, 0])?.contiguous()
}

/// `[T, H, W, C]` → `[1, C, T, H, W]`.
pub fn from_cl(x: &Tensor) -> Result<Tensor> {
    let d = x.dims();
    x.permute(vec![3, 0, 1, 2])?.contiguous()?.reshape(vec![1, d[3], d[0], d[1], d[2]])
}

fn cat0(parts: &[&Tensor]) -> Result<Tensor> {
    if parts.len() == 1 {
        return Ok(parts[0].clone());
    }
    Tensor::cat(parts, 0)
}

/// Свёртка: пространственная — `conv3d_ndhwc`, только по времени или 1×1×1 —
/// GEMM по склейке `kt` соседних кадров вдоль каналов (шаг по времени `st`).
enum ConvK {
    Spatial { w: Tensor, b: Tensor, stride_hw: (usize, usize), pad_hw: (usize, usize) },
    /// `W [Cout, kt·Cin]`: столбец `k·Cin + c` ← `w[:, c, k]`.
    Temporal { lin: Linear, kt: usize },
}

struct Conv {
    k: ConvK,
    st: usize,
}

impl Conv {
    fn load(g: &Get<'_>, name: &str, st: usize, stride_hw: (usize, usize), pad_hw: (usize, usize)) -> Result<Self> {
        let w = g(&format!("{name}.weight"))?;
        let b = g(&format!("{name}.bias"))?;
        let d = w.dims().to_vec();
        let (co, ci, kt, kh, kw) = (d[0], d[1], d[2], d[3], d[4]);
        let k = if kh == 1 && kw == 1 && stride_hw == (1, 1) {
            let wc = w.reshape(vec![co, ci, kt])?.permute(vec![0, 2, 1])?.contiguous()?.reshape(vec![co, kt * ci])?;
            ConvK::Temporal { lin: Linear::new(wc, Some(b))?, kt }
        } else {
            if st != 1 {
                return Err(SynaptixError::Unsupported("k-vae cl: пространственная свёртка с шагом по времени"));
            }
            ConvK::Spatial { w, b, stride_hw, pad_hw }
        };
        Ok(Self { k, st })
    }

    fn kt(&self) -> usize {
        match &self.k {
            ConvK::Spatial { w, .. } => w.dims()[2],
            ConvK::Temporal { kt, .. } => *kt,
        }
    }

    /// Свёртка без дополнения по времени: `x [L, H, W, C]` → `[(L − kt)/st + 1, …]`.
    fn fwd(&self, x: &Tensor) -> Result<Tensor> {
        match &self.k {
            ConvK::Spatial { w, b, stride_hw, pad_hw } => match x.conv3d_ndhwc(w, Some(b), *stride_hw, *pad_hw) {
                Ok(t) => Ok(t),
                // Implicit-ядру нужен K = Kh·Kw·Cin кратный 32 (у 16 каналов — 144):
                // такие свёртки — через NCDHW (im2col + GEMM).
                Err(SynaptixError::Unsupported(_)) => {
                    let y = conv3d(&from_cl(x)?, w, Some(b), (1, stride_hw.0, stride_hw.1), (0, pad_hw.0, pad_hw.1), (1, 1, 1))?;
                    to_cl(&y)
                }
                Err(e) => Err(e),
            },
            ConvK::Temporal { lin, kt } => {
                let d = x.dims().to_vec();
                let (l, h, w, c) = (d[0], d[1], d[2], d[3]);
                let n = (l - kt) / self.st + 1;
                let xin = if *kt == 1 && self.st == 1 {
                    x.clone()
                } else if self.st == *kt {
                    // Окна не перекрываются: [n, kt, H, W, C] → [n, H, W, kt·C].
                    x.narrow(0, 0, n * kt)?.contiguous()?.reshape(vec![n, *kt, h, w, c])?.permute(vec![0, 2, 3, 1, 4])?.contiguous()?.reshape(vec![n, h, w, kt * c])?
                } else {
                    let parts: Vec<Tensor> = (0..*kt).map(|k| x.narrow(0, k, n).and_then(|t| t.contiguous())).collect::<Result<_>>()?;
                    let refs: Vec<&Tensor> = parts.iter().collect();
                    Tensor::cat(&refs, 3)?
                };
                let y = lin.forward(&xin.reshape(vec![n * h * w, xin.dims()[3]])?)?;
                y.reshape(vec![n, h, w, y.dims()[1]])
            }
        }
    }
}

/// Причинная свёртка по времени в `[T, H, W, C]`.
struct CausalConv {
    conv: Conv,
    tail: RefCell<Option<Tensor>>,
}

impl CausalConv {
    fn load(g: &Get<'_>, name: &str, st: usize) -> Result<Self> {
        let w = g(&format!("{name}.conv.weight"))?;
        let (kh, kw) = (w.dims()[3], w.dims()[4]);
        Ok(Self { conv: Conv::load(g, &format!("{name}.conv"), st, (1, 1), (kh / 2, kw / 2))?, tail: RefCell::new(None) })
    }

    fn reset(&self) {
        *self.tail.borrow_mut() = None;
    }

    fn first(&self) -> bool {
        self.tail.borrow().is_none()
    }

    fn fwd(&self, x: &Tensor) -> Result<Tensor> {
        let kt = self.conv.kt();
        let st = self.conv.st;
        let prev = self.tail.borrow_mut().take();
        let full = match prev {
            Some(p) if p.dims()[0] > 0 => cat0(&[&p, x])?,
            Some(_) => x.clone(),
            None if kt > 1 => {
                let f0 = x.narrow(0, 0, 1)?.contiguous()?;
                let reps: Vec<&Tensor> = std::iter::repeat_n(&f0, kt - 1).chain(std::iter::once(x)).collect();
                cat0(&reps)?
            }
            None => x.clone(),
        };
        let len = full.dims()[0];
        let nwin = if len >= kt { (len - kt) / st + 1 } else { 0 };
        let used = nwin * st;
        *self.tail.borrow_mut() = Some(full.narrow(0, used, len - used)?.contiguous()?);
        if nwin == 0 {
            return Err(SynaptixError::Other("k-vae: сегмент короче ядра свёртки".into()));
        }
        self.conv.fwd(&full.narrow(0, 0, (nwin - 1) * st + kt)?.contiguous()?)
    }
}

struct ChanRms {
    gamma: Tensor,
    scale: f32,
}

impl ChanRms {
    fn load(g: &Get<'_>, name: &str) -> Result<Self> {
        let gamma = g(&format!("{name}.gamma"))?;
        let c = gamma.dims()[0];
        Ok(Self { gamma: gamma.reshape(vec![c])?, scale: (c as f32).sqrt() })
    }

    fn silu(&self, x: &Tensor, yb: Option<(&Tensor, &Tensor)>, tmap: Option<&Tensor>) -> Result<Tensor> {
        x.chan_rms_mod_cl(&self.gamma, self.scale, yb, tmap, true)
    }
}

/// Пространственная норма: `y/b = conv_y/conv_b(zq)` на латенте, растяжение —
/// индексами внутри ядра.
struct SpatialNorm {
    norm: ChanRms,
    conv_y: Conv,
    conv_b: Conv,
}

impl SpatialNorm {
    fn load(g: &Get<'_>, name: &str) -> Result<Self> {
        Ok(Self {
            norm: ChanRms::load(g, &format!("{name}.norm_layer"))?,
            conv_y: Conv::load(g, &format!("{name}.conv_y"), 1, (1, 1), (0, 0))?,
            conv_b: Conv::load(g, &format!("{name}.conv_b"), 1, (1, 1), (0, 0))?,
        })
    }

    fn silu(&self, x: &Tensor, zq: &Tensor, first: bool) -> Result<Tensor> {
        let tm = crate::vae::time_map(zq.dims()[0], x.dims()[0], first);
        let tmap = Tensor::from_vec(tm.clone(), vec![tm.len()], x.device())?;
        let (y, b) = (self.conv_y.fwd(zq)?, self.conv_b.fwd(zq)?);
        self.norm.silu(x, Some((&y, &b)), Some(&tmap))
    }
}

enum Norm {
    Plain(ChanRms),
    Spatial(SpatialNorm),
}

impl Norm {
    fn silu(&self, x: &Tensor, zq: Option<&Tensor>, first: bool) -> Result<Tensor> {
        match (self, zq) {
            (Norm::Plain(n), _) => n.silu(x, None, None),
            (Norm::Spatial(n), Some(z)) => n.silu(x, z, first),
            (Norm::Spatial(_), None) => Err(SynaptixError::Other("k-vae: пространственной норме нужен латент".into())),
        }
    }
}

struct Resnet {
    norm1: Norm,
    conv1: CausalConv,
    norm2: Norm,
    conv2: CausalConv,
    shortcut: Option<Conv>,
}

impl Resnet {
    fn load(g: &Get<'_>, names: &[String], name: &str, spatial: bool) -> Result<Self> {
        let norm = |n: &str| -> Result<Norm> {
            let p = format!("{name}.{n}");
            Ok(if spatial { Norm::Spatial(SpatialNorm::load(g, &p)?) } else { Norm::Plain(ChanRms::load(g, &p)?) })
        };
        let sc = format!("{name}.nin_shortcut");
        Ok(Self {
            norm1: norm("norm1")?,
            conv1: CausalConv::load(g, &format!("{name}.conv1"), 1)?,
            norm2: norm("norm2")?,
            conv2: CausalConv::load(g, &format!("{name}.conv2"), 1)?,
            shortcut: if names.iter().any(|n| n.starts_with(&format!("{sc}."))) { Some(Conv::load(g, &sc, 1, (1, 1), (0, 0))?) } else { None },
        })
    }

    fn reset(&self) {
        self.conv1.reset();
        self.conv2.reset();
    }

    fn fwd(&self, x: &Tensor, zq: Option<&Tensor>, first: bool) -> Result<Tensor> {
        let h = self.conv1.fwd(&self.norm1.silu(x, zq, first)?)?;
        let h = self.conv2.fwd(&self.norm2.silu(&h, zq, first)?)?;
        let r = match &self.shortcut {
            Some(s) => s.fwd(x)?,
            None => x.clone(),
        };
        r.add(&h)
    }
}

/// Среднее пар соседних кадров (`avg_pool1d(2, 2)`, нечётный остаток отбрасывается).
fn time_pairs(z: &Tensor) -> Result<Tensor> {
    let d = z.dims().to_vec();
    let n = d[0] / 2;
    z.narrow(0, 0, 2 * n)?
        .contiguous()?
        .reshape(vec![n, 2, d[1], d[2], d[3]])?
        .to_dtype(synaptix_core::dtype::DType::F32)?
        .sum_keepdim(1)?
        .affine(0.5, 0.0)?
        .to_dtype(z.dtype())?
        .reshape(vec![n, d[1], d[2], d[3]])
}

struct Downsample {
    spatial: Conv,
    temporal: Option<(CausalConv, CausalConv)>,
    linear: Conv,
}

impl Downsample {
    fn load(g: &Get<'_>, name: &str, compress_time: bool) -> Result<Self> {
        Ok(Self {
            spatial: Conv::load(g, &format!("{name}.spatial_conv"), 1, (2, 2), (1, 1))?,
            temporal: if compress_time {
                Some((CausalConv::load(g, &format!("{name}.temporal_conv.0"), 1)?, CausalConv::load(g, &format!("{name}.temporal_conv.1"), 2)?))
            } else {
                None
            },
            linear: Conv::load(g, &format!("{name}.linear"), 1, (1, 1), (0, 0))?,
        })
    }

    fn reset(&self) {
        if let Some((a, b)) = &self.temporal {
            a.reset();
            b.reset();
        }
    }

    fn fwd(&self, x: &Tensor) -> Result<Tensor> {
        let d = x.dims().to_vec();
        let (t, h, w, c) = (d[0], d[1], d[2], d[3]);
        // PixelUnshuffle(2) + среднее по ширине: канал c·2 + i.
        let frames = x
            .reshape(vec![t, h / 2, 2, w / 2, 2, c])?
            .to_dtype(synaptix_core::dtype::DType::F32)?
            .sum_keepdim(4)?
            .affine(0.5, 0.0)?
            .to_dtype(x.dtype())?
            .reshape(vec![t, h / 2, 2, w / 2, c])?
            .permute(vec![0, 1, 3, 4, 2])?
            .contiguous()?
            .reshape(vec![t, h / 2, w / 2, 2 * c])?;
        let hs = self.spatial.fwd(x)?.add(&frames)?;
        let Some((tc0, tc1)) = &self.temporal else {
            return self.linear.fwd(&hs);
        };
        let first = tc0.first();
        let tt = hs.dims()[0];
        let pooled = if first {
            let f0 = hs.narrow(0, 0, 1)?.contiguous()?;
            if tt > 1 {
                let rest = time_pairs(&hs.narrow(0, 1, tt - 1)?.contiguous()?)?;
                if rest.dims()[0] > 0 { cat0(&[&f0, &rest])? } else { f0 }
            } else {
                f0
            }
        } else {
            time_pairs(&hs)?
        };
        let co = tc1.fwd(&tc0.fwd(&hs)?)?;
        self.linear.fwd(&co.add(&pooled)?)
    }
}

struct Upsample {
    spatial: Conv,
    temporal: Option<CausalConv>,
    linear: Conv,
}

impl Upsample {
    fn load(g: &Get<'_>, name: &str, compress_time: bool) -> Result<Self> {
        Ok(Self {
            spatial: Conv::load(g, &format!("{name}.spatial_conv"), 1, (1, 1), (1, 1))?,
            temporal: if compress_time { Some(CausalConv::load(g, &format!("{name}.temporal_conv"), 1)?) } else { None },
            linear: Conv::load(g, &format!("{name}.linear"), 1, (1, 1), (0, 0))?,
        })
    }

    fn reset(&self) {
        if let Some(t) = &self.temporal {
            t.reset();
        }
    }

    fn fwd(&self, x: &Tensor) -> Result<Tensor> {
        let mut h = x.clone();
        if let Some(tc) = &self.temporal {
            let mut rep = x.repeat_interleave(0, 2)?;
            if tc.first() {
                let n = rep.dims()[0];
                rep = rep.narrow(0, 1, n - 1)?.contiguous()?;
            }
            h = tc.fwd(&rep)?.add(&rep)?;
        }
        let h = h.repeat_interleave(1, 2)?.repeat_interleave(2, 2)?;
        let h = h.add(&self.spatial.fwd(&h)?)?;
        self.linear.fwd(&h)
    }
}

struct Level {
    blocks: Vec<Resnet>,
    down: Option<Downsample>,
    up: Option<Upsample>,
}

fn count(names: &[String], prefix: &str) -> usize {
    (0..).take_while(|i| names.iter().any(|n| n.starts_with(&format!("{prefix}.{i}.")))).count()
}

fn has(names: &[String], prefix: &str) -> bool {
    names.iter().any(|n| n.starts_with(&format!("{prefix}.")))
}

/// Свёртка 3 канала ↔ C (вход энкодера, выход декодера) в NCDHW с причинным хвостом.
struct EdgeConv {
    w: Tensor,
    b: Tensor,
    tail: RefCell<Option<Tensor>>,
}

impl EdgeConv {
    fn load(g: &Get<'_>, name: &str) -> Result<Self> {
        Ok(Self { w: g(&format!("{name}.conv.weight"))?, b: g(&format!("{name}.conv.bias"))?, tail: RefCell::new(None) })
    }

    /// `x [1, C, T, H, W]` → `[1, Cout, T, H, W]` (ядро 3, шаг 1).
    fn fwd(&self, x: &Tensor) -> Result<Tensor> {
        let kt = self.w.dims()[2];
        let prev = self.tail.borrow_mut().take();
        let full = match prev {
            Some(p) => Tensor::cat(&[&p, x], 2)?,
            None => {
                let f0 = x.narrow(2, 0, 1)?.contiguous()?;
                let reps: Vec<&Tensor> = std::iter::repeat_n(&f0, kt - 1).chain(std::iter::once(x)).collect();
                Tensor::cat(&reps, 2)?
            }
        };
        let len = full.dims()[2];
        *self.tail.borrow_mut() = Some(full.narrow(2, len - (kt - 1), kt - 1)?.contiguous()?);
        let kh = self.w.dims()[3];
        conv3d(&full, &self.w, Some(&self.b), (1, 1, 1), (0, kh / 2, kh / 2), (1, 1, 1))
    }
}

pub struct EncoderCl {
    conv_in: EdgeConv,
    levels: Vec<Level>,
    mid: [Resnet; 2],
    norm_out: ChanRms,
    conv_out: CausalConv,
}

impl EncoderCl {
    pub fn load(g: &Get<'_>, names: &[String]) -> Result<Self> {
        let nl = count(names, "encoder.down");
        let mut levels = Vec::with_capacity(nl);
        for l in 0..nl {
            let p = format!("encoder.down.{l}");
            let nb = count(names, &format!("{p}.block"));
            let blocks = (0..nb).map(|i| Resnet::load(g, names, &format!("{p}.block.{i}"), false)).collect::<Result<Vec<_>>>()?;
            let ds = format!("{p}.downsample");
            let down = if has(names, &ds) { Some(Downsample::load(g, &ds, has(names, &format!("{ds}.temporal_conv")))?) } else { None };
            levels.push(Level { blocks, down, up: None });
        }
        Ok(Self {
            conv_in: EdgeConv::load(g, "encoder.conv_in")?,
            levels,
            mid: [Resnet::load(g, names, "encoder.mid.block_1", false)?, Resnet::load(g, names, "encoder.mid.block_2", false)?],
            norm_out: ChanRms::load(g, "encoder.norm_out")?,
            conv_out: CausalConv::load(g, "encoder.conv_out", 1)?,
        })
    }

    fn reset(&self) {
        *self.conv_in.tail.borrow_mut() = None;
        self.conv_out.reset();
        for m in &self.mid {
            m.reset();
        }
        for l in &self.levels {
            l.blocks.iter().for_each(Resnet::reset);
            if let Some(d) = &l.down {
                d.reset();
            }
        }
    }

    fn segment(&self, x: &Tensor) -> Result<Tensor> {
        let mut h = to_cl(&self.conv_in.fwd(x)?)?;
        for l in &self.levels {
            for b in &l.blocks {
                h = b.fwd(&h, None, false)?;
            }
            if let Some(d) = &l.down {
                h = d.fwd(&h)?;
            }
        }
        for m in &self.mid {
            h = m.fwd(&h, None, false)?;
        }
        self.conv_out.fwd(&self.norm_out.silu(&h, None, None)?)
    }

    /// Видео `[1, 3, N, H, W]` → моменты `[1, 128, T, H/16, W/16]`.
    pub fn encode(&self, x: &Tensor) -> Result<Tensor> {
        self.reset();
        let n = x.dims()[2];
        let mut parts = Vec::new();
        let mut start = 0;
        let mut len = (SEGMENT_FRAMES + 1).min(n);
        while start < n {
            parts.push(self.segment(&x.narrow(2, start, len)?.contiguous()?)?);
            start += len;
            len = SEGMENT_FRAMES.min(n - start);
        }
        self.reset();
        let refs: Vec<&Tensor> = parts.iter().collect();
        from_cl(&cat0(&refs)?)
    }
}

pub struct DecoderCl {
    conv_in: CausalConv,
    mid: [Resnet; 2],
    levels: Vec<Level>,
    norm_out: SpatialNorm,
    conv_out: EdgeConv,
}

impl DecoderCl {
    pub fn load(g: &Get<'_>, names: &[String]) -> Result<Self> {
        let nl = count(names, "decoder.up");
        let mut levels = Vec::with_capacity(nl);
        for l in 0..nl {
            let p = format!("decoder.up.{l}");
            let nb = count(names, &format!("{p}.block"));
            let blocks = (0..nb).map(|i| Resnet::load(g, names, &format!("{p}.block.{i}"), true)).collect::<Result<Vec<_>>>()?;
            let us = format!("{p}.upsample");
            let up = if has(names, &us) { Some(Upsample::load(g, &us, has(names, &format!("{us}.temporal_conv")))?) } else { None };
            levels.push(Level { blocks, down: None, up });
        }
        Ok(Self {
            conv_in: CausalConv::load(g, "decoder.conv_in", 1)?,
            mid: [Resnet::load(g, names, "decoder.mid.block_1", true)?, Resnet::load(g, names, "decoder.mid.block_2", true)?],
            levels,
            norm_out: SpatialNorm::load(g, "decoder.norm_out")?,
            conv_out: EdgeConv::load(g, "decoder.conv_out")?,
        })
    }

    fn reset(&self) {
        self.conv_in.reset();
        *self.conv_out.tail.borrow_mut() = None;
        for m in &self.mid {
            m.reset();
        }
        for l in &self.levels {
            l.blocks.iter().for_each(Resnet::reset);
            if let Some(u) = &l.up {
                u.reset();
            }
        }
    }

    fn segment(&self, z: &Tensor, first: bool) -> Result<Tensor> {
        let mut h = self.conv_in.fwd(z)?;
        for m in &self.mid {
            h = m.fwd(&h, Some(z), first)?;
        }
        for l in self.levels.iter().rev() {
            for b in &l.blocks {
                h = b.fwd(&h, Some(z), first)?;
            }
            if let Some(u) = &l.up {
                h = u.fwd(&h)?;
            }
        }
        let h = self.norm_out.silu(&h, z, first)?;
        self.conv_out.fwd(&from_cl(&h)?)
    }

    /// Латент `[1, 64, T, h, w]` → видео сегментами `[1, 3, n, 16h, 16w]`.
    pub fn decode_with(&self, z: &Tensor, on_segment: &mut dyn FnMut(Tensor) -> Result<()>) -> Result<()> {
        self.reset();
        let zc = to_cl(z)?;
        let n = zc.dims()[0];
        let seg = std::env::var("VSR_DEC_SEG").ok().and_then(|s| s.parse().ok()).unwrap_or(1usize).max(1);
        let _ = TEMPORAL;
        let mut lens: Vec<usize> = if n == 1 { vec![1] } else { vec![seg; (n - 1) / seg] };
        if n > 1 {
            if (n - 1) % seg != 0 {
                lens.push((n - 1) % seg);
            }
            lens[0] += 1;
        }
        let mut start = 0;
        for (i, len) in lens.into_iter().enumerate() {
            let part = self.segment(&zc.narrow(0, start, len)?.contiguous()?, i == 0)?;
            on_segment(part)?;
            start += len;
        }
        self.reset();
        Ok(())
    }
}
