//! TAE-bi — лёгкий автокодировщик в пространстве латентов FC-VAE, потоком.
//! Раскладка «каналы последними», время — в измерении батча: `[T, H, W, C]`.
//!
//! Блоки памяти видят прошлый кадр своего слоя, а в последней ступени — и следующий;
//! состояние каждого — хвост входа ([`Mem`]), поэтому поток совпадает с прогоном
//! целиком. Декодер получает и исходный кадр: на входе каждой ступени к признакам
//! приклеиваются пиксели LR, свёрнутые в каналы.

use synaptix_core::{device::Device, dtype::DType, error::Result, tensor::Tensor};

type Get<'a> = dyn Fn(&str, DType) -> Result<Tensor> + 'a;

/// Сколько значений входа блок памяти считает за раз.
const SLICE: usize = 32 << 20;

/// Свёртка движка требует числа входных каналов, кратного 16.
const CIN: usize = 16;

struct Conv {
    w: Tensor,
    b: Option<Tensor>,
    stride: usize,
}

impl Conv {
    fn load(g: &Get<'_>, name: &str, dt: DType, bias: bool, stride: usize) -> Result<Self> {
        let w = g(&format!("{name}.weight"), dt)?;
        let (mut d, c) = (w.dims().to_vec(), w.dims()[1].next_multiple_of(CIN));
        d[1] = c - d[1];
        let w = if d[1] > 0 { Tensor::cat(&[&w, &Tensor::zeros(d, dt, w.device())?], 1)?.contiguous()? } else { w };
        Ok(Self { w, b: if bias { Some(g(&format!("{name}.bias"), dt)?) } else { None }, stride })
    }

    fn run(&self, x: &Tensor, residual: Option<&Tensor>) -> Result<Tensor> {
        self.run_cat(&[x], residual)
    }

    /// Свёртка по склейке каналов `parts`, недостающие до ширины ядра — нули.
    fn run_cat(&self, parts: &[&Tensor], residual: Option<&Tensor>) -> Result<Tensor> {
        let mut zd = parts[0].dims().to_vec();
        zd[3] = self.w.dims()[1] - parts.iter().map(|p| p.dims()[3]).sum::<usize>();
        let zero = if zd[3] > 0 { Some(Tensor::zeros(zd, parts[0].dtype(), parts[0].device())?) } else { None };
        let all: Vec<&Tensor> = parts.iter().copied().chain(&zero).collect();
        let x = if all.len() == 1 { all[0].clone() } else { Tensor::cat(&all, 3)? };
        let k = self.w.dims()[2];
        let (d, s, p) = (x.dims(), self.stride, k / 2);
        let (oh, ow) = ((d[1] + 2 * p - k) / s + 1, (d[2] + 2 * p - k) / s + 1);
        x.conv2d_nhwc_io(&self.w, self.b.as_ref(), residual, None, (s, s), (p, p), oh, ow)
    }
}

/// Свёртка 1×1 — матрица по каналам.
struct Point {
    w: Tensor,
    b: Option<Tensor>,
}

impl Point {
    fn load(g: &Get<'_>, name: &str, dt: DType, bias: bool) -> Result<Self> {
        let w = g(&format!("{name}.weight"), dt)?;
        let (o, i) = (w.dims()[0], w.dims()[1]);
        Ok(Self { w: w.reshape(vec![o, i])?.contiguous()?, b: if bias { Some(g(&format!("{name}.bias"), dt)?) } else { None } })
    }

    fn run(&self, x: &Tensor, residual: Option<&Tensor>) -> Result<Tensor> {
        let mut d = x.dims().to_vec();
        let c = d[3];
        let n = x.numel() / c;
        let out = self.w.dims()[0];
        let r = match residual {
            Some(r) => Some(r.contiguous()?.reshape(vec![n, out])?),
            None => None,
        };
        let y = x.contiguous()?.reshape(vec![n, c])?.linear_bias_residual(&self.w, self.b.as_ref(), r.as_ref())?;
        d[3] = out;
        y.reshape(d)
    }
}

enum Body {
    /// `relu(conv(relu(conv(relu(conv([x, прошлый, следующий]))))) + x)`.
    Small([Conv; 3]),
    /// `1×1(relu(1×1(поканальная 7×7([x, прошлый, следующий])))) + x`.
    Super(Tensor, Point, Point),
}

struct Block {
    body: Body,
    future: bool,
}

impl Block {
    fn small(g: &Get<'_>, i: usize, dt: DType, future: bool) -> Result<Self> {
        let c = |j: usize| Conv::load(g, &format!("{i}.conv.{j}"), dt, true, 1);
        Ok(Self { body: Body::Small([c(0)?, c(2)?, c(4)?]), future })
    }

    fn sup(g: &Get<'_>, i: usize, dt: DType, future: bool) -> Result<Self> {
        let dw = g(&format!("{i}.conv.0.weight"), dt)?;
        Ok(Self { body: Body::Super(dw, Point::load(g, &format!("{i}.conv.1"), dt, true)?, Point::load(g, &format!("{i}.conv.3"), dt, false)?), future })
    }

    fn apply(&self, x: &Tensor, past: &Tensor, next: Option<&Tensor>) -> Result<Tensor> {
        let inp = match next {
            Some(n) => Tensor::cat(&[x, past, n], 3)?,
            None => Tensor::cat(&[x, past], 3)?,
        };
        let x = x.contiguous()?;
        match &self.body {
            Body::Small([a, b, c]) => {
                let h = a.run(&inp, None)?.relu()?;
                drop(inp);
                c.run(&b.run(&h, None)?.relu()?, Some(&x))?.relu()
            }
            Body::Super(dw, a, b) => {
                let h = inp.dwconv2d_nhwc(dw)?;
                drop(inp);
                let h = a.run(&h, None)?.relu()?;
                b.run(&h, Some(&x))
            }
        }
    }

    /// Шаг потока: `x` — новые кадры слоя (может не быть), `last` — конец потока.
    fn step(&self, tail: &mut Mem, x: Option<Tensor>, last: bool) -> Result<Option<Tensor>> {
        let like = match (&x, &tail.0) {
            (Some(x), _) => x,
            (None, Some(t)) if self.future && last => t,
            _ => return Ok(None),
        };
        let mut zd = like.dims().to_vec();
        zd[0] = 1;
        let zero = Tensor::zeros(zd, like.dtype(), like.device())?;
        let mut parts: Vec<&Tensor> = vec![tail.0.as_ref().unwrap_or(&zero)];
        parts.extend(x.as_ref());
        if self.future && last {
            parts.push(&zero);
        }
        let seq = Tensor::cat(&parts, 0)?;
        let keep = 1 + self.future as usize;
        let len = seq.dims()[0];
        let n = len - keep;
        tail.0 = Some(seq.narrow(0, len - keep, keep)?.contiguous()?);
        if n == 0 {
            return Ok(None);
        }
        // Внутри блок расширяет каналы вчетверо — большие кадры по одному.
        let step = (SLICE / (seq.numel() / len)).clamp(1, n);
        let out = (0..n)
            .step_by(step)
            .map(|i| {
                let k = step.min(n - i);
                let next = if self.future { Some(seq.narrow(0, i + 2, k)?) } else { None };
                self.apply(&seq.narrow(0, i + 1, k)?, &seq.narrow(0, i, k)?, next.as_ref())
            })
            .collect::<Result<Vec<_>>>()?;
        cat0(&out).map(Some)
    }
}

/// Хвост входа блока памяти: последний кадр, для блоков с «будущим» — два последних.
#[derive(Default, Clone)]
struct Mem(Option<Tensor>);

fn cat0(v: &[Tensor]) -> Result<Tensor> {
    if v.len() == 1 {
        return Ok(v[0].clone());
    }
    Tensor::cat(&v.iter().collect::<Vec<_>>(), 0)
}

/// Кадры парами в каналы: `[2n, H, W, C] → [n, H, W, 2C]`.
fn pairs(x: &Tensor) -> Result<Tensor> {
    let v = (0..x.dims()[0] / 2).map(|i| Tensor::cat(&[&x.narrow(0, 2 * i, 1)?, &x.narrow(0, 2 * i + 1, 1)?], 3)).collect::<Result<Vec<_>>>()?;
    cat0(&v)
}

pub struct Encoder {
    first: Conv,
    /// Склейка пары кадров первой ступени — сумма двух матриц, по одной на кадр.
    pool0: [Point; 2],
    pool: [Point; 2],
    down: [Conv; 3],
    blocks: Vec<Block>,
    last: Conv,
    mean: Tensor,
    std: Tensor,
    dtype: DType,
}

#[derive(Clone)]
pub struct EncoderState(Vec<Mem>);

impl Encoder {
    pub fn load(g: &Get<'_>, dt: DType) -> Result<Self> {
        let mut blocks = Vec::new();
        for (s, base) in [4usize, 9, 14].into_iter().enumerate() {
            for j in 0..3 {
                blocks.push(Block::small(g, base + j, dt, s == 2)?);
            }
        }
        let pool = |i: usize| Point::load(g, &format!("{i}.conv"), dt, false);
        let p0 = pool(2)?.w;
        let c = p0.dims()[1] / 2;
        let half = |i: usize| Ok::<_, synaptix_core::error::SynaptixError>(Point { w: p0.narrow(1, i * c, c)?.contiguous()?, b: None });
        let down = |i: usize| Conv::load(g, &i.to_string(), dt, false, 2);
        Ok(Self {
            first: Conv::load(g, "0", dt, true, 1)?,
            pool0: [half(0)?, half(1)?],
            pool: [pool(7)?, pool(12)?],
            down: [down(3)?, down(8)?, down(13)?],
            blocks,
            last: Conv::load(g, "17", dt, true, 1)?,
            mean: g("latent_mean", DType::F32)?.reshape(vec![1, 1, 1, 16])?,
            std: g("latent_std", DType::F32)?.reshape(vec![1, 1, 1, 16])?,
            dtype: dt,
        })
    }

    pub fn state(&self) -> EncoderState {
        EncoderState(vec![Mem::default(); 9])
    }

    fn mem(&self, st: &mut EncoderState, stage: usize, mut x: Option<Tensor>, last: bool) -> Result<Option<Tensor>> {
        for i in stage * 3..stage * 3 + 3 {
            x = self.blocks[i].step(&mut st.0[i], x, last)?;
        }
        Ok(x)
    }

    /// Группа из 4 кадров `[4, H, W, 3]` в [0, 1] (первая — кадр 0 четырежды) →
    /// готовые латенты `[n, H/8, W/8, 16]` F32; `None` на входе — конец потока.
    pub fn step(&self, st: &mut EncoderState, frames: Option<&Tensor>, last: bool) -> Result<Option<Tensor>> {
        let x = match frames {
            Some(f) => {
                // Полный размер — самый тяжёлый по памяти слой: по одному кадру.
                let mut v = Vec::new();
                for i in 0..f.dims()[0] / 2 {
                    let one = |k: usize| self.first.run(&f.narrow(0, 2 * i + k, 1)?.contiguous()?.to_dtype(self.dtype)?, None)?.relu();
                    let h = self.pool0[0].run(&one(0)?, None)?;
                    let h = self.pool0[1].run(&one(1)?, Some(&h))?;
                    v.push(self.down[0].run(&h, None)?);
                }
                Some(cat0(&v)?)
            }
            None => None,
        };
        let x = self.mem(st, 0, x, last)?;
        let x = x.map(|x| self.down[1].run(&self.pool[0].run(&pairs(&x)?, None)?, None)).transpose()?;
        let x = self.mem(st, 1, x, last)?;
        let x = x.map(|x| self.down[2].run(&self.pool[1].run(&x, None)?, None)).transpose()?;
        let Some(x) = self.mem(st, 2, x, last)? else { return Ok(None) };
        let z = self.last.run(&x, None)?.to_dtype(DType::F32)?;
        z.broadcast_mul(&self.std)?.broadcast_add(&self.mean).map(Some)
    }
}

/// Кадры в каналы: `[M·ft, H, W, 3] → [M, H/fs, W/fs, 3·ft·fs²]`, порядок (ft, fh, fw, c).
fn fold(x: &Tensor, ft: usize, fs: usize) -> Result<Tensor> {
    let d = x.dims();
    let (m, h, w) = (d[0] / ft, d[1] / fs, d[2] / fs);
    x.reshape(vec![m * ft, h, fs, w, fs * 3])?
        .permute(vec![0, 1, 3, 2, 4])?
        .contiguous()?
        .reshape(vec![m, ft, h * w, fs * fs * 3])?
        .permute(vec![0, 2, 1, 3])?
        .contiguous()?
        .reshape(vec![m, h, w, ft * fs * fs * 3])
}

/// Pixel shuffle ×2 с порядком каналов (i, j, c): `[T, H, W, 4C] → [T, 2H, 2W, C]`.
fn shuffle2(x: &Tensor) -> Result<Tensor> {
    let d = x.dims();
    let (t, h, w, c) = (d[0], d[1], d[2], d[3] / 4);
    x.reshape(vec![t * h, w, 2, 2 * c])?.permute(vec![0, 2, 1, 3])?.contiguous()?.reshape(vec![t, 2 * h, 2 * w, c])
}

/// Каналы в кадры: `[T, H, W, 2C] → [2T, H, W, C]`.
fn unpair(x: &Tensor) -> Result<Tensor> {
    let d = x.dims();
    let (t, h, w, c) = (d[0], d[1], d[2], d[3] / 2);
    x.reshape(vec![t, h * w, 2, c])?.permute(vec![0, 2, 1, 3])?.contiguous()?.reshape(vec![2 * t, h, w, c])
}

pub struct Decoder {
    entry: Point,
    blocks: Vec<Block>,
    up: [Conv; 3],
    grow: [Point; 3],
    last: Conv,
    mean: Tensor,
    inv_std: Tensor,
    dtype: DType,
}

#[derive(Clone)]
pub struct DecoderState {
    mem: Vec<Mem>,
    /// Сколько шагов уже прошла каждая группа вставок LR: латенты и полукадры.
    latents: usize,
    halves: usize,
}

/// Кадры LR (растянутые до размера выхода) `start..start+n` в [0, 1], `[n, H, W, 3]`.
/// Номера — с тремя повторами кадра 0 в начале.
pub type Lr<'a> = dyn FnMut(usize, usize) -> Result<Tensor> + 'a;

/// Лишние кадры в начале выхода декодера.
pub const TRIM: usize = 3;

impl Decoder {
    pub fn load(g: &Get<'_>, dt: DType, _dev: Device) -> Result<Self> {
        let mut blocks = Vec::new();
        for (s, base) in [1usize, 8, 15].into_iter().enumerate() {
            for j in 0..3 {
                blocks.push(Block::sup(g, base + j, dt, s == 2)?);
            }
        }
        let up = |i: usize| Conv::load(g, &i.to_string(), dt, true, 1);
        let grow = |i: usize| Point::load(g, &format!("{i}.conv"), dt, false);
        Ok(Self {
            entry: Point::load(g, "0", dt, false)?,
            blocks,
            up: [up(4)?, up(11)?, up(18)?],
            grow: [grow(7)?, grow(14)?, grow(21)?],
            last: up(22)?,
            mean: g("latent_mean", DType::F32)?.reshape(vec![1, 1, 1, 16])?,
            inv_std: g("latent_std", DType::F32)?.recip()?.reshape(vec![1, 1, 1, 16])?,
            dtype: dt,
        })
    }

    pub fn state(&self) -> DecoderState {
        DecoderState { mem: vec![Mem::default(); 9], latents: 0, halves: 0 }
    }

    fn mem(&self, st: &mut DecoderState, stage: usize, mut x: Option<Tensor>, last: bool) -> Result<Option<Tensor>> {
        for i in stage * 3..stage * 3 + 3 {
            x = self.blocks[i].step(&mut st.mem[i], x, last)?;
        }
        Ok(x)
    }

    fn up(&self, i: usize, x: &Tensor, lr: &Tensor) -> Result<Tensor> {
        let h = self.up[i].run_cat(&[x, lr], None)?.relu()?;
        self.grow[i].run(&shuffle2(&h)?, None)
    }

    /// Латенты `[n, h, w, 16]` (сырые, F32) → готовые кадры `[2, H, W, 3]` в [0, 1]
    /// без обрезки, по два, через `emit` (первые [`TRIM`] кадров потока — лишние).
    pub fn step(&self, st: &mut DecoderState, z: Option<&Tensor>, last: bool, lr: &mut Lr<'_>, emit: &mut dyn FnMut(Tensor) -> Result<()>) -> Result<()> {
        let x = match z {
            Some(z) => {
                let n = z.dims()[0];
                let q = lr(4 * st.latents, 4 * n)?.to_dtype(self.dtype)?;
                st.latents += n;
                let (f8, f4) = (fold(&q, 4, 8)?, fold(&q, 4, 4)?);
                let x = z.broadcast_sub(&self.mean)?.broadcast_mul(&self.inv_std)?.to_dtype(self.dtype)?;
                let x = self.entry.run(&Tensor::cat(&[&x, &f8], 3)?, None)?;
                let x = self.mem(st, 0, Some(x), last)?;
                let x = x.map(|x| self.up(0, &x, &f8)).transpose()?;
                let x = self.mem(st, 1, x, last)?;
                x.map(|x| unpair(&self.up(1, &x, &f4)?)).transpose()?
            }
            None => None,
        };
        let Some(x) = self.mem(st, 2, x, last)? else { return Ok(()) };
        for i in 0..x.dims()[0] {
            let q = lr(2 * st.halves, 2)?.to_dtype(self.dtype)?;
            st.halves += 1;
            let y = unpair(&self.up(2, &x.narrow(0, i, 1)?, &fold(&q, 2, 2)?)?)?;
            let y = self.last.run_cat(&[&y, &q], None)?;
            emit(y.narrow(3, 0, 3)?.contiguous()?)?;
        }
        Ok(())
    }
}
