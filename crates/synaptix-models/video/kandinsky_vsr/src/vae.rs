//! K-VAE Kandinsky 6 SR (`Kandinsky6SRVAE`): причинный 3D-VAE, сжатие 16× по
//! стороне и 4× по времени, латент 64 канала. Видео идёт сегментами (энкодер —
//! 17, затем по 16 кадров; декодер — 5, затем по 4 латентных кадра), между
//! сегментами каждая причинная свёртка переносит хвост кадров, ещё не начавших
//! окно ядра. Тот же перенос в первом сегменте даёт повтор первого кадра.
//!
//! Нормы — по каналам (`F.normalize(x, dim=1)·√C·γ`), у декодера —
//! пространственные: `norm(x)·conv_y(zq) + conv_b(zq)`, `zq` — латент, растянутый
//! «ближайшим» до размера слоя (первый кадр первого сегмента — отдельно).

use std::cell::RefCell;

use synaptix_core::{
    dtype::DType,
    error::{Result, SynaptixError},
    tensor::Tensor,
};
use synaptix_ops::conv::conv3d::conv3d;

pub const SEGMENT_FRAMES: usize = 16;
pub const TEMPORAL: usize = 4;

type Get<'a> = dyn Fn(&str) -> Result<Tensor> + 'a;

/// Свёртка 3D с bias.
struct Conv {
    w: Tensor,
    b: Tensor,
    stride: (usize, usize, usize),
    pad: (usize, usize, usize),
}

impl Conv {
    fn load(g: &Get<'_>, name: &str, stride: (usize, usize, usize), pad: (usize, usize, usize)) -> Result<Self> {
        Ok(Self { w: g(&format!("{name}.weight"))?, b: g(&format!("{name}.bias"))?, stride, pad })
    }

    fn fwd(&self, x: &Tensor) -> Result<Tensor> {
        conv3d(x, &self.w, Some(&self.b), self.stride, self.pad, (1, 1, 1))
    }
}

/// Причинная свёртка: пространство — нули, время — хвост прошлого сегмента
/// (в первом — повтор первого кадра `kt − 1` раз).
struct CausalConv {
    conv: Conv,
    kt: usize,
    st: usize,
    tail: RefCell<Option<Tensor>>,
}

impl CausalConv {
    fn load(g: &Get<'_>, name: &str, k: (usize, usize, usize), st: usize) -> Result<Self> {
        Ok(Self {
            conv: Conv::load(g, &format!("{name}.conv"), (st, 1, 1), (0, k.1 / 2, k.2 / 2))?,
            kt: k.0,
            st,
            tail: RefCell::new(None),
        })
    }

    fn reset(&self) {
        *self.tail.borrow_mut() = None;
    }

    /// Первый ли сегмент (хвоста ещё нет).
    fn first(&self) -> bool {
        self.tail.borrow().is_none()
    }

    fn fwd(&self, x: &Tensor) -> Result<Tensor> {
        let prev = self.tail.borrow_mut().take();
        let full = match prev {
            Some(p) if p.dims()[2] > 0 => Tensor::cat(&[&p, x], 2)?,
            Some(_) => x.clone(),
            None if self.kt > 1 => {
                let f0 = x.narrow(2, 0, 1)?.contiguous()?;
                let reps: Vec<&Tensor> = std::iter::repeat_n(&f0, self.kt - 1).chain(std::iter::once(x)).collect();
                Tensor::cat(&reps, 2)?
            }
            None => x.clone(),
        };
        let len = full.dims()[2];
        let nwin = if len >= self.kt { (len - self.kt) / self.st + 1 } else { 0 };
        let used = nwin * self.st;
        *self.tail.borrow_mut() = Some(full.narrow(2, used, len - used)?.contiguous()?);
        if nwin == 0 {
            return Err(SynaptixError::Other("k-vae: сегмент короче ядра свёртки".into()));
        }
        self.conv.fwd(&full.narrow(2, 0, (nwin - 1) * self.st + self.kt)?.contiguous()?)
    }
}

/// `F.normalize(x, dim=1)·√C·γ`: норма в F32, затем округление к типу входа.
struct ChanRms {
    gamma: Tensor,
    scale: f32,
}

impl ChanRms {
    fn load(g: &Get<'_>, name: &str) -> Result<Self> {
        let gamma = g(&format!("{name}.gamma"))?;
        let c = gamma.dims()[0];
        Ok(Self { gamma: gamma.reshape(vec![1, c, 1, 1, 1])?, scale: (c as f32).sqrt() })
    }

    fn fwd(&self, x: &Tensor) -> Result<Tensor> {
        let xf = x.to_dtype(DType::F32)?;
        let n = xf.sqr()?.sum_keepdim(1)?.sqrt()?.clamp(1e-12, f32::MAX)?;
        let y = xf.broadcast_div(&n)?.to_dtype(x.dtype())?;
        y.affine(self.scale, 0.0)?.broadcast_mul(&self.gamma)
    }

    /// `silu(norm(x))` (или модуляция `·y + b` малым латентом) — слитым ядром
    /// `chan_rms_mod` на карте; иначе — по шагам.
    fn fwd_fused(&self, x: &Tensor, yb: Option<(&Tensor, &Tensor)>, tmap: Option<&Tensor>, silu: bool) -> Result<Option<Tensor>> {
        if !fused_on(x) {
            return Ok(None);
        }
        match x.chan_rms_mod(&self.gamma, self.scale, yb, tmap, silu) {
            Ok(t) => Ok(Some(t)),
            Err(SynaptixError::Unsupported(_)) => Ok(None),
            Err(e) => Err(e),
        }
    }
}

/// Слитые нормы K-VAE (BF16/F16 на карте); `SYN_VSR_FUSED=0` — по шагам.
fn fused_on(x: &Tensor) -> bool {
    x.device().is_cuda() && matches!(x.dtype(), DType::BF16 | DType::F16) && std::env::var("SYN_VSR_FUSED").as_deref() != Ok("0")
}

/// Таблица кадров латента для `t` кадров слоя: «ближайший» по времени, в первом
/// сегменте первый кадр — отдельно.
pub(crate) fn time_map(tz: usize, t: usize, first: bool) -> Vec<i32> {
    let near = |tin: usize, tout: usize, off: usize| -> Vec<i32> {
        let s = tin as f32 / tout as f32;
        (0..tout).map(|i| (((i as f32 * s).floor() as usize).min(tin - 1) + off) as i32).collect()
    };
    if first && t > 0 {
        if tz > 1 && t > 1 {
            let mut v = vec![0];
            v.extend(near(tz - 1, t - 1, 1));
            v
        } else {
            vec![0; t]
        }
    } else {
        near(tz, t, 0)
    }
}

/// «Ближайший» по времени к `t_out` кадрам: индекс `⌊i·t_in/t_out⌋` (как torch).
fn nearest_time(x: &Tensor, t_out: usize) -> Result<Tensor> {
    let t_in = x.dims()[2];
    if t_in == t_out {
        return Ok(x.clone());
    }
    let scale = t_in as f32 / t_out as f32;
    let idx: Vec<u32> = (0..t_out).map(|i| ((i as f32 * scale).floor() as usize).min(t_in - 1) as u32).collect();
    let it = Tensor::from_vec(idx, vec![t_out], x.device())?;
    x.index_select(2, &it)
}

/// Повтор по H и W в `f` раз (целый «ближайший»).
fn repeat_hw(x: &Tensor, f: usize) -> Result<Tensor> {
    if f == 1 {
        return Ok(x.clone());
    }
    x.repeat_interleave(3, f)?.repeat_interleave(4, f)
}

/// Пространственная норма декодера.
struct SpatialNorm {
    norm: ChanRms,
    conv_y: Conv,
    conv_b: Conv,
}

impl SpatialNorm {
    fn load(g: &Get<'_>, name: &str) -> Result<Self> {
        Ok(Self {
            norm: ChanRms::load(g, &format!("{name}.norm_layer"))?,
            conv_y: Conv::load(g, &format!("{name}.conv_y"), (1, 1, 1), (0, 0, 0))?,
            conv_b: Conv::load(g, &format!("{name}.conv_b"), (1, 1, 1), (0, 0, 0))?,
        })
    }

    /// `zq` растягивается до `x` (1×1-свёртки считаются до растяжения: «ближайший»
    /// повтор с ними перестановочен).
    fn fwd_silu(&self, x: &Tensor, zq: &Tensor, first: bool) -> Result<Tensor> {
        if fused_on(x) {
            let tm = time_map(zq.dims()[2], x.dims()[2], first);
            let tmap = Tensor::from_vec(tm.clone(), vec![tm.len()], x.device())?;
            let (y, b) = (self.conv_y.fwd(zq)?, self.conv_b.fwd(zq)?);
            if let Some(t) = self.norm.fwd_fused(x, Some((&y, &b)), Some(&tmap), true)? {
                return Ok(t);
            }
        }
        self.fwd(x, zq, first)?.silu()
    }

    fn fwd(&self, x: &Tensor, zq: &Tensor, first: bool) -> Result<Tensor> {
        let (t, h) = (x.dims()[2], x.dims()[3]);
        let f = h / zq.dims()[3];
        let fit = |z: &Tensor| -> Result<Tensor> {
            let z = if first && t > 0 {
                let z0 = z.narrow(2, 0, 1)?.contiguous()?;
                if z.dims()[2] > 1 && t > 1 {
                    let rest = nearest_time(&z.narrow(2, 1, z.dims()[2] - 1)?.contiguous()?, t - 1)?;
                    Tensor::cat(&[&z0, &rest], 2)?
                } else {
                    nearest_time(&z0, t)?
                }
            } else {
                nearest_time(z, t)?
            };
            repeat_hw(&z, f)
        };
        let y = fit(&self.conv_y.fwd(zq)?)?;
        let b = fit(&self.conv_b.fwd(zq)?)?;
        self.norm.fwd(x)?.mul(&y)?.add(&b)
    }
}

enum Norm {
    Plain(ChanRms),
    Spatial(SpatialNorm),
}

impl Norm {
    /// `silu(norm(x))`.
    fn fwd_silu(&self, x: &Tensor, zq: Option<&Tensor>, first: bool) -> Result<Tensor> {
        match (self, zq) {
            (Norm::Plain(n), _) => match n.fwd_fused(x, None, None, true)? {
                Some(t) => Ok(t),
                None => n.fwd(x)?.silu(),
            },
            (Norm::Spatial(n), Some(z)) => n.fwd_silu(x, z, first),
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
    fn load(g: &Get<'_>, name: &str, spatial: bool, has_shortcut: bool) -> Result<Self> {
        let norm = |n: &str| -> Result<Norm> {
            let p = format!("{name}.{n}");
            Ok(if spatial { Norm::Spatial(SpatialNorm::load(g, &p)?) } else { Norm::Plain(ChanRms::load(g, &p)?) })
        };
        Ok(Self {
            norm1: norm("norm1")?,
            conv1: CausalConv::load(g, &format!("{name}.conv1"), (3, 3, 3), 1)?,
            norm2: norm("norm2")?,
            conv2: CausalConv::load(g, &format!("{name}.conv2"), (3, 3, 3), 1)?,
            shortcut: if has_shortcut { Some(Conv::load(g, &format!("{name}.nin_shortcut"), (1, 1, 1), (0, 0, 0))?) } else { None },
        })
    }

    fn reset(&self) {
        self.conv1.reset();
        self.conv2.reset();
    }

    fn fwd(&self, x: &Tensor, zq: Option<&Tensor>, first: bool) -> Result<Tensor> {
        let h = self.conv1.fwd(&self.norm1.fwd_silu(x, zq, first)?)?;
        let h = self.conv2.fwd(&self.norm2.fwd_silu(&h, zq, first)?)?;
        let r = match &self.shortcut {
            Some(s) => s.fwd(x)?,
            None => x.clone(),
        };
        r.add(&h)
    }
}

struct Downsample {
    spatial: Conv,
    temporal: Option<(CausalConv, CausalConv)>,
    linear: Conv,
}

impl Downsample {
    fn load(g: &Get<'_>, name: &str, compress_time: bool) -> Result<Self> {
        Ok(Self {
            spatial: Conv::load(g, &format!("{name}.spatial_conv"), (1, 2, 2), (0, 1, 1))?,
            temporal: if compress_time {
                Some((
                    CausalConv::load(g, &format!("{name}.temporal_conv.0"), (2, 1, 1), 1)?,
                    CausalConv::load(g, &format!("{name}.temporal_conv.1"), (2, 1, 1), 2)?,
                ))
            } else {
                None
            },
            linear: Conv::load(g, &format!("{name}.linear"), (1, 1, 1), (0, 0, 0))?,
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
        let (b, c, t, h, w) = (d[0], d[1], d[2], d[3], d[4]);
        // PixelUnshuffle(2) + среднее соседних по ширине: канал c·2 + i = mean_j x[c, 2y+i, 2x+j].
        let frames = x
            .reshape(vec![b, c, t, h / 2, 2, w / 2, 2])?
            .to_dtype(DType::F32)?
            .sum_keepdim(6)?
            .affine(0.5, 0.0)?
            .to_dtype(x.dtype())?
            .reshape(vec![b, c, t, h / 2, 2, w / 2])?
            .permute(vec![0, 1, 4, 2, 3, 5])?
            .contiguous()?
            .reshape(vec![b, 2 * c, t, h / 2, w / 2])?;
        let hs = self.spatial.fwd(x)?.add(&frames)?;
        let Some((tc0, tc1)) = &self.temporal else {
            return self.linear.fwd(&hs);
        };
        let first = tc0.first();
        let tt = hs.dims()[2];
        // Среднее пар по времени (в первом сегменте первый кадр — отдельно).
        let pairs = |z: &Tensor| -> Result<Tensor> {
            let n = z.dims()[2] / 2;
            let zd = z.dims().to_vec();
            z.narrow(2, 0, 2 * n)?
                .contiguous()?
                .reshape(vec![zd[0], zd[1], n, 2, zd[3], zd[4]])?
                .to_dtype(DType::F32)?
                .sum_keepdim(3)?
                .affine(0.5, 0.0)?
                .to_dtype(z.dtype())?
                .reshape(vec![zd[0], zd[1], n, zd[3], zd[4]])
        };
        let pooled = if first {
            let f0 = hs.narrow(2, 0, 1)?.contiguous()?;
            if tt > 1 {
                let rest = pairs(&hs.narrow(2, 1, tt - 1)?.contiguous()?)?;
                if rest.dims()[2] > 0 { Tensor::cat(&[&f0, &rest], 2)? } else { f0 }
            } else {
                f0
            }
        } else {
            pairs(&hs)?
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
            spatial: Conv::load(g, &format!("{name}.spatial_conv"), (1, 1, 1), (0, 1, 1))?,
            temporal: if compress_time { Some(CausalConv::load(g, &format!("{name}.temporal_conv"), (3, 1, 1), 1)?) } else { None },
            linear: Conv::load(g, &format!("{name}.linear"), (1, 1, 1), (0, 0, 0))?,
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
            let mut rep = x.repeat_interleave(2, 2)?;
            if tc.first() {
                let n = rep.dims()[2];
                rep = rep.narrow(2, 1, n - 1)?.contiguous()?;
            }
            h = tc.fwd(&rep)?.add(&rep)?;
        }
        let h = repeat_hw(&h, 2)?;
        let h = h.add(&self.spatial.fwd(&h)?)?;
        self.linear.fwd(&h)
    }
}

struct Level {
    blocks: Vec<Resnet>,
    down: Option<Downsample>,
    up: Option<Upsample>,
}

/// Число блоков `prefix.N.` в весах.
fn count(names: &[String], prefix: &str) -> usize {
    (0..).take_while(|i| names.iter().any(|n| n.starts_with(&format!("{prefix}.{i}.")))).count()
}

pub struct Encoder {
    conv_in: CausalConv,
    levels: Vec<Level>,
    mid: [Resnet; 2],
    norm_out: ChanRms,
    conv_out: CausalConv,
}

pub struct Decoder {
    conv_in: CausalConv,
    mid: [Resnet; 2],
    /// Уровни 0..L (как `decoder.up.i`), обход — с конца.
    levels: Vec<Level>,
    norm_out: SpatialNorm,
    conv_out: CausalConv,
}

impl Encoder {
    pub fn load(g: &Get<'_>, names: &[String]) -> Result<Self> {
        let nl = count(names, "encoder.down");
        let mut levels = Vec::with_capacity(nl);
        for l in 0..nl {
            let p = format!("encoder.down.{l}");
            let nb = count(names, &format!("{p}.block"));
            let blocks = (0..nb)
                .map(|i| {
                    let bp = format!("{p}.block.{i}");
                    Resnet::load(g, &bp, false, names.iter().any(|n| n.starts_with(&format!("{bp}.nin_shortcut."))))
                })
                .collect::<Result<Vec<_>>>()?;
            let ds = format!("{p}.downsample");
            let down = if names.iter().any(|n| n.starts_with(&format!("{ds}."))) {
                let compress = names.iter().any(|n| n.starts_with(&format!("{ds}.temporal_conv.")));
                Some(Downsample::load(g, &ds, compress)?)
            } else {
                None
            };
            levels.push(Level { blocks, down, up: None });
        }
        Ok(Self {
            conv_in: CausalConv::load(g, "encoder.conv_in", (3, 3, 3), 1)?,
            levels,
            mid: [Resnet::load(g, "encoder.mid.block_1", false, false)?, Resnet::load(g, "encoder.mid.block_2", false, false)?],
            norm_out: ChanRms::load(g, "encoder.norm_out")?,
            conv_out: CausalConv::load(g, "encoder.conv_out", (3, 3, 3), 1)?,
        })
    }

    fn reset(&self) {
        self.conv_in.reset();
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
        let mut h = self.conv_in.fwd(x)?;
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
        let n = match self.norm_out.fwd_fused(&h, None, None, true)? {
            Some(t) => t,
            None => self.norm_out.fwd(&h)?.silu()?,
        };
        self.conv_out.fwd(&n)
    }

    /// Видео `[1, 3, 1 + 4k, H, W]` в [-1, 1] → моменты `[1, 128, 1 + k, H/16, W/16]`.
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
        Tensor::cat(&refs, 2)
    }
}

impl Decoder {
    pub fn load(g: &Get<'_>, names: &[String]) -> Result<Self> {
        let nl = count(names, "decoder.up");
        let mut levels = Vec::with_capacity(nl);
        for l in 0..nl {
            let p = format!("decoder.up.{l}");
            let nb = count(names, &format!("{p}.block"));
            let blocks = (0..nb)
                .map(|i| {
                    let bp = format!("{p}.block.{i}");
                    Resnet::load(g, &bp, true, names.iter().any(|n| n.starts_with(&format!("{bp}.nin_shortcut."))))
                })
                .collect::<Result<Vec<_>>>()?;
            let us = format!("{p}.upsample");
            let up = if names.iter().any(|n| n.starts_with(&format!("{us}."))) {
                let compress = names.iter().any(|n| n.starts_with(&format!("{us}.temporal_conv.")));
                Some(Upsample::load(g, &us, compress)?)
            } else {
                None
            };
            levels.push(Level { blocks, down: None, up });
        }
        Ok(Self {
            conv_in: CausalConv::load(g, "decoder.conv_in", (3, 3, 3), 1)?,
            mid: [Resnet::load(g, "decoder.mid.block_1", true, false)?, Resnet::load(g, "decoder.mid.block_2", true, false)?],
            levels,
            norm_out: SpatialNorm::load(g, "decoder.norm_out")?,
            conv_out: CausalConv::load(g, "decoder.conv_out", (3, 3, 3), 1)?,
        })
    }

    fn reset(&self) {
        self.conv_in.reset();
        self.conv_out.reset();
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
        let h = self.norm_out.fwd_silu(&h, z, first)?;
        self.conv_out.fwd(&h)
    }

    /// Латент `[1, 64, 1 + k, h, w]` → видео `[1, 3, 1 + 4k, 16h, 16w]`.
    /// `on_segment(кадры)` получает каждый декодированный кусок по порядку.
    pub fn decode_with(&self, z: &Tensor, on_segment: &mut dyn FnMut(Tensor) -> Result<()>) -> Result<()> {
        self.reset();
        let n = z.dims()[2];
        // Сегмент оригинала — 4 латентных кадра (16 кадров видео). Декодер
        // причинный и переносит хвосты, «ближайший» по времени даёт те же
        // индексы, поэтому меньший сегмент — тот же результат при вчетверо
        // меньших активациях (256 каналов в полном разрешении: 3,4 ГБ на тензор
        // при 17 кадрах 512×768). `VSR_DEC_SEG` — латентных кадров в сегменте.
        let seg = std::env::var("VSR_DEC_SEG").ok().and_then(|s| s.parse().ok()).unwrap_or(1usize).max(1);
        let mut lens: Vec<usize> = if n == 1 { vec![1] } else { vec![seg; (n - 1) / seg] };
        if n > 1 {
            if (n - 1) % seg != 0 {
                lens.push((n - 1) % seg);
            }
            lens[0] += 1;
        }
        let mut start = 0;
        for (i, len) in lens.into_iter().enumerate() {
            let part = self.segment(&z.narrow(2, start, len)?.contiguous()?, i == 0)?;
            on_segment(part)?;
            start += len;
        }
        self.reset();
        Ok(())
    }

    pub fn decode(&self, z: &Tensor) -> Result<Tensor> {
        let mut parts = Vec::new();
        self.decode_with(z, &mut |p| {
            parts.push(p);
            Ok(())
        })?;
        let refs: Vec<&Tensor> = parts.iter().collect();
        Tensor::cat(&refs, 2)
    }
}
