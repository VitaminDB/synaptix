//! Поток VOVR: кадр → растянуть до размера выхода → энкодер (группы по 4 кадра) →
//! DiT плитками, куски по 2 латента → сведение плиток в латенте → декодер кадра целиком.

use std::collections::{BTreeMap, VecDeque};
use std::path::Path;
use std::time::Instant;

use rayon::prelude::*;
use synaptix_core::{device::Device, dtype::DType, grad::no_grad, tensor::Tensor};
use synaptix_image_qwen::memory;
use synaptix_image_qwen::source::QwenImageSource;

use crate::dino::Dino;
use crate::resize::{Filter, Resize};
use crate::tae::{Decoder, DecoderState, Encoder, EncoderState, TRIM};
use crate::transformer::{Dit, DitConfig, KvCache, CHUNK};
use crate::{Result, VovrError};

/// Стороны холста кратны 16: 8× кодер и патч 2×2.
const ALIGN: usize = 16;
/// Плиток DINOv2 в одном прогоне.
const DINO_BATCH: usize = 8;
/// Кусков за раз на плитку, когда кэш внимания живёт в памяти хоста.
const HOST_CHUNKS: usize = 4;
/// Рабочая память декодера и прочих стадий: байт на пиксель холста (замер: 3,4–4,6 КБ).
const WORK_PER_PIXEL: usize = 4600;
/// Паузы (с) перед повтором шага, когда видеопамять занял кто-то другой.
const OOM_WAITS: [u64; 5] = [2, 10, 30, 60, 120];

#[derive(Debug, Default, Clone)]
pub struct VovrStats {
    pub frames: usize,
    pub tiles: usize,
    pub encode_ms: f64,
    pub dino_ms: f64,
    pub dit_ms: f64,
    pub decode_ms: f64,
    pub host_cache: bool,
}

/// Готовый кадр RGB8.
pub struct RgbFrame {
    pub w: usize,
    pub h: usize,
    pub rgb: Vec<u8>,
}

/// Подмена шума для сверки: номер латента → `h·w·16` значений.
pub type NoiseFn = Box<dyn Fn(usize) -> Vec<f32> + Send>;

pub struct Vovr {
    pub dit: Dit,
    pub dino: Dino,
    pub enc: Encoder,
    pub dec: Decoder,
    device: Device,
    /// Наименьшее перекрытие плиток DiT в пикселях (кратно 16).
    pub overlap: usize,
}

fn sync(dev: Device) {
    if let Device::Cuda(o) = dev {
        let _ = synaptix_core::device::cuda::synchronize_all(o);
    }
}

/// Начала плиток: равномерно, кратно 16, перекрытие не меньше `overlap`.
pub fn tile_starts(len: usize, tile: usize, overlap: usize) -> Vec<usize> {
    if len <= tile {
        return vec![0];
    }
    let n = (len - overlap).div_ceil(tile - overlap);
    (0..n).map(|i| (i * (len - tile)) as f64 / (n - 1) as f64 / ALIGN as f64).map(|x| x.round() as usize * ALIGN).collect()
}

/// Вес плитки `i` по оси: 1 внутри, косинусный спад на перекрытиях с соседями.
fn tile_weight(starts: &[usize], i: usize, size: usize) -> Vec<f32> {
    let mut w = vec![1f32; size];
    let ramp = |n: usize, k: usize| 0.5 - 0.5 * (std::f32::consts::PI * (k + 1) as f32 / (n + 1) as f32).cos();
    if i > 0 {
        let n = starts[i - 1] + size - starts[i];
        (0..n).for_each(|k| w[k] = w[k].min(ramp(n, k)));
    }
    if i + 1 < starts.len() {
        let n = starts[i] + size - starts[i + 1];
        (0..n).for_each(|k| w[size - 1 - k] = w[size - 1 - k].min(ramp(n, k)));
    }
    w
}

/// Нормальный шум латента: свой поток случайных чисел на каждую строку.
fn noise(seed: u64, latent: usize, h: usize, w: usize) -> Vec<f32> {
    let mut v = vec![0f32; h * w * 16];
    v.par_chunks_mut(w * 16).enumerate().for_each(|(y, row)| {
        let mut s = seed ^ (latent as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (y as u64 + 1).wrapping_mul(0xD1B5_4A32_D192_ED03);
        let mut next = || {
            s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = (s ^ (s >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            (((z ^ (z >> 31)) >> 11) as f64 + 0.5) / (1u64 << 53) as f64
        };
        for p in row.chunks_mut(2) {
            let (r, a) = ((-2.0 * next().ln()).sqrt(), std::f64::consts::TAU * next());
            p[0] = (r * a.cos()) as f32;
            if let Some(q) = p.get_mut(1) {
                *q = (r * a.sin()) as f32;
            }
        }
    });
    v
}

impl Vovr {
    pub fn load(path: impl AsRef<Path>, device: Device) -> Result<Self> {
        if !device.is_cuda() {
            return Err(VovrError::Config("нужна видеокарта с CUDA".into()));
        }
        let src = QwenImageSource::open(path)?;
        let cfg = DitConfig::from_json(&src.read("transformer/config.json")?)?;
        let dc: serde_json::Value = serde_json::from_slice(&src.read("dino/config.json")?).map_err(|e| VovrError::Config(e.to_string()))?;
        let _g = memory::weights_guard(device);
        let (tw, nw, ew, dw) = (src.weights("transformer")?, src.weights("dino")?, src.weights("encoder")?, src.weights("decoder")?);
        // Последние слои декодера в BF16 дали бы ступени яркости 1/256 — F16 точнее.
        let dt = DType::F16;
        Ok(Self {
            dit: Dit::load(&|n, t| tw.get(n, device, t), cfg, device, DType::BF16)?,
            dino: Dino::load(&|n, t| nw.get(n, device, t), dc["depth"].as_u64().unwrap_or(9) as usize, dc["grid"].as_u64().unwrap_or(32) as usize, DType::BF16, device)?,
            enc: Encoder::load(&|n, t| ew.get(n, device, t), dt)?,
            dec: Decoder::load(&|n, t| dw.get(n, device, t), dt, device)?,
            device,
            overlap: 128,
        })
    }

    pub fn device(&self) -> Device {
        self.device
    }

    /// Начать поток кадров `w×h` с увеличением `scale` (1 — восстановление без увеличения).
    pub fn stream(&self, w: usize, h: usize, scale: usize, seed: u64) -> Result<VovrStream> {
        VovrStream::new(self, w, h, scale, seed)
    }
}

struct Tile {
    y: usize,
    x: usize,
    weight: Vec<f32>,
    dino: Resize,
    cache: KvCache,
    /// Признаки DINOv2 латентов, ещё нужных кускам: `[1, 1024, 768]`.
    feats: VecDeque<Tensor>,
}

/// Состояние потока. Модель передаётся в каждый вызов — поток её не держит.
pub struct VovrStream {
    dims: (usize, usize),
    out: (usize, usize),
    pad: (usize, usize),
    seed: u64,
    resize: Resize,
    /// Исходные кадры, ещё нужные декодеру: номер → RGB8.
    src: BTreeMap<usize, Vec<u8>>,
    pushed: usize,
    group: Vec<usize>,
    enc: EncoderState,
    dec: DecoderState,
    tiles: Vec<Tile>,
    tile: (usize, usize),
    /// Нормированные латенты LR `[1, h, w, 16]`, ждущие DiT; `done` — сколько уже прошло.
    z: VecDeque<Tensor>,
    done: usize,
    emitted: usize,
    /// Кадры декодера с начала потока, включая лишние первые.
    decoded: usize,
    host_cache: bool,
    mean: Tensor,
    std: Tensor,
    pub noise: Option<NoiseFn>,
    /// Копия латента после сведения плиток (сверка).
    pub keep_latents: Option<Vec<Tensor>>,
    pub stats: VovrStats,
    /// Разделять стадии синхронизацией карты — точный замер по стадиям.
    pub profile: bool,
}

impl VovrStream {
    fn new(m: &Vovr, w: usize, h: usize, scale: usize, seed: u64) -> Result<Self> {
        if !(1..=4).contains(&scale) {
            return Err(VovrError::Config(format!("масштаб ×{scale}: от 1 до 4")));
        }
        let dev = m.device;
        let out = (h * scale, w * scale);
        let pad = (out.0.next_multiple_of(ALIGN), out.1.next_multiple_of(ALIGN));
        if pad.0 >= 2 * out.0 || pad.1 >= 2 * out.1 || w == 0 || h == 0 {
            return Err(VovrError::Config(format!("кадр {w}×{h} слишком мал")));
        }
        let t = m.dit.cfg.tile;
        let tile = (t.min(pad.0), t.min(pad.1));
        let (ys, xs) = (tile_starts(pad.0, tile.0, m.overlap), tile_starts(pad.1, tile.1, m.overlap));
        let lat = |v: &[usize]| v.iter().map(|x| x / 8).collect::<Vec<_>>();
        let (lys, lxs) = (lat(&ys), lat(&xs));
        let mut tiles = Vec::new();
        for (yi, &y) in ys.iter().enumerate() {
            let wy = tile_weight(&lys, yi, tile.0 / 8);
            for (xi, &x) in xs.iter().enumerate() {
                let wx = tile_weight(&lxs, xi, tile.1 / 8);
                tiles.push(Tile {
                    y,
                    x,
                    weight: wy.iter().flat_map(|a| wx.iter().map(move |b| a * b)).collect(),
                    dino: Resize::new(tile, (m.dino.side(), m.dino.side()), (m.dino.side(), m.dino.side()), Filter::Bicubic, dev)?,
                    cache: KvCache::default(),
                    feats: VecDeque::new(),
                });
            }
        }
        // Кэш внимания: ключи и значения 2 латентов по всем блокам, BF16.
        let c = &m.dit.cfg;
        let kv = tiles.len() * c.depth * 2 * CHUNK * (tile.0 / 16) * (tile.1 / 16) * c.dim * 2;
        let free = memory::free_vram(dev);
        // VOVR_HOST_CACHE: 1 — кэш всегда в ОЗУ, 0 — на карте, пока хватает.
        let host_cache = match std::env::var("VOVR_HOST_CACHE").as_deref() {
            Ok("0") => false,
            Ok(_) => true,
            Err(_) => kv + pad.0 * pad.1 * WORK_PER_PIXEL + (1 << 30) > free,
        };
        let v16 = |v: &[f32]| Tensor::from_vec(v.to_vec(), vec![1, 1, 1, 16], dev);
        Ok(Self {
            dims: (h, w),
            out,
            pad,
            seed,
            resize: Resize::new((h, w), out, pad, Filter::Bilinear, dev)?,
            src: BTreeMap::new(),
            pushed: 0,
            group: vec![0; TRIM],
            enc: m.enc.state(),
            dec: m.dec.state(),
            stats: VovrStats { tiles: tiles.len(), host_cache, ..Default::default() },
            tiles,
            tile,
            z: VecDeque::new(),
            done: 0,
            emitted: 0,
            decoded: 0,
            host_cache,
            mean: v16(&c.mean)?,
            std: v16(&c.std)?,
            noise: None,
            keep_latents: None,
            profile: false,
        })
    }

    /// Размер выхода (ширина, высота).
    pub fn output(&self) -> (usize, usize) {
        (self.out.1, self.out.0)
    }

    /// Следующий кадр RGB8; готовые — через `emit` по порядку.
    pub fn push(&mut self, m: &Vovr, rgb: &[u8], emit: &mut dyn FnMut(RgbFrame)) -> Result<()> {
        if rgb.len() != self.dims.0 * self.dims.1 * 3 {
            return Err(VovrError::Config(format!("кадр {} байт, нужно {}×{}×3", rgb.len(), self.dims.1, self.dims.0)));
        }
        self.src.insert(self.pushed, rgb.to_vec());
        self.group.push(self.pushed);
        self.pushed += 1;
        if self.group.len() == 4 {
            no_grad(|| self.advance(m, false, emit))?;
        }
        Ok(())
    }

    /// Конец потока: дополнить последним кадром и отдать остаток.
    pub fn finish(&mut self, m: &Vovr, emit: &mut dyn FnMut(RgbFrame)) -> Result<()> {
        if self.pushed == 0 || self.emitted >= self.pushed {
            return Ok(());
        }
        if !self.group.is_empty() {
            self.group.resize(4, self.pushed - 1);
        }
        no_grad(|| self.advance(m, true, emit))
    }

    fn canvas(&self, i: usize) -> Result<Tensor> {
        Ok(canvas(&self.src, &self.resize, self.dims, i, self.mean.device())?)
    }

    fn clock(&self, t: &mut Instant, dev: Device) -> f64 {
        if self.profile {
            sync(dev);
        }
        let ms = t.elapsed().as_secs_f64() * 1e3;
        *t = Instant::now();
        ms
    }

    /// Выполнить шаг; не хватило видеопамяти — увести кэш внимания в ОЗУ и
    /// повторить, дальше — ждать, пока память освободят другие программы.
    /// `f` при ошибке не должен оставлять состояние изменённым.
    fn retry<T>(&mut self, dev: Device, mut f: impl FnMut(&mut Self) -> Result<T>) -> Result<T> {
        let mut waits = OOM_WAITS.iter();
        loop {
            let e = match f(self) {
                Err(e) if e.is_oom() => e,
                r => return r,
            };
            if !self.host_cache {
                eprintln!("vovr: не хватает видеопамяти — кэш внимания уходит в ОЗУ");
                for t in &mut self.tiles {
                    t.cache = t.cache.to_device(Device::Cpu)?;
                }
                self.host_cache = true;
                self.stats.host_cache = true;
            } else {
                let Some(&s) = waits.next() else { return Err(e) };
                eprintln!("vovr: не хватает видеопамяти, повтор шага через {s} с");
                memory::release_pools(dev);
                std::thread::sleep(std::time::Duration::from_secs(s));
            }
            memory::release_pools(dev);
        }
    }

    fn advance(&mut self, m: &Vovr, last: bool, emit: &mut dyn FnMut(RgbFrame)) -> Result<()> {
        let dev = m.device;
        let mut t = Instant::now();
        let (ph, pw) = self.pad;
        // 1. Группа кадров → энкодер; первый кадр группы → признаки плиток.
        let frames = if self.group.len() == 4 {
            let g = std::mem::take(&mut self.group);
            Some(self.retry(dev, |s| {
                let mut v: Vec<Tensor> = Vec::new();
                for (k, &i) in g.iter().enumerate() {
                    v.push(if k > 0 && g[k - 1] == i { v[k - 1].clone() } else { s.canvas(i)?.reshape(vec![1, ph, pw, 3])? });
                }
                Ok(Tensor::cat(&v.iter().collect::<Vec<_>>(), 0)?.contiguous()?)
            })?)
        } else {
            None
        };
        if let Some(f) = &frames {
            let (th, tw) = self.tile;
            let feats = self.retry(dev, |s| {
                let first = f.narrow(0, 0, 1)?.contiguous()?.reshape(vec![ph, pw, 3])?;
                let n = m.dino.normalize(&first)?;
                let mut feats = Vec::with_capacity(s.tiles.len());
                for part in s.tiles.chunks(DINO_BATCH) {
                    let crops = part
                        .iter()
                        .map(|t| t.dino.apply(&n.narrow(0, t.y, th)?.narrow(1, t.x, tw)?.contiguous()?))
                        .collect::<synaptix_core::error::Result<Vec<_>>>()?;
                    let y = m.dino.forward(&crops)?;
                    for k in 0..part.len() {
                        feats.push(y.narrow(0, k, 1)?.contiguous()?);
                    }
                }
                Ok(feats)
            })?;
            for (t, y) in self.tiles.iter_mut().zip(feats) {
                t.feats.push_back(y);
            }
        }
        self.stats.dino_ms += self.clock(&mut t, dev);
        let z = self.retry(dev, |s| {
            let mut enc = s.enc.clone();
            let z = match m.enc.step(&mut enc, frames.as_ref(), last)? {
                Some(z) => Some(z.broadcast_sub(&s.mean)?.broadcast_mul(&s.std.recip()?)?),
                None => None,
            };
            s.enc = enc;
            Ok(z)
        })?;
        if let Some(z) = z {
            for i in 0..z.dims()[0] {
                self.z.push_back(z.narrow(0, i, 1)?.contiguous()?);
            }
        }
        drop(frames);
        self.stats.encode_ms += self.clock(&mut t, dev);
        // 2. Полные куски — в DiT; в конце — и неполный.
        loop {
            // Кэш мог уйти в ОЗУ по ходу дела — тогда и куски крупнее.
            let need = if self.host_cache { CHUNK * HOST_CHUNKS } else { CHUNK };
            if self.z.len() < need && !(last && !self.z.is_empty()) {
                break;
            }
            let n = need.min(self.z.len());
            let z = self.denoise(m, n)?;
            self.stats.dit_ms += self.clock(&mut t, dev);
            // По одному латенту: признаки декодера у полного кадра — сотни мегабайт на слой.
            for i in 0..n {
                self.decode(m, Some(&z.narrow(0, i, 1)?.contiguous()?), last && self.z.is_empty() && i + 1 == n, emit)?;
            }
            self.stats.decode_ms += self.clock(&mut t, dev);
        }
        Ok(())
    }

    /// `n` латентов из очереди (целые куски, кроме конца потока) → чистый латент
    /// `[n, h, w, 16]` в масштабе декодера.
    fn denoise(&mut self, m: &Vovr, n: usize) -> Result<Tensor> {
        let dev = m.device;
        let (lh, lw) = (self.pad.0 / 8, self.pad.1 / 8);
        let (th, tw) = (self.tile.0 / 8, self.tile.1 / 8);
        let zs: Vec<Tensor> = self.z.drain(..n).collect();
        let z = Tensor::cat(&zs.iter().collect::<Vec<_>>(), 0)?.contiguous()?;
        drop(zs);
        let first = self.done;
        self.done += n;
        let mut nv = Vec::with_capacity(n * lh * lw * 16);
        for i in first..first + n {
            nv.extend(match &self.noise {
                Some(f) => f(i),
                None => noise(self.seed, i, lh, lw),
            });
        }
        let eps = Tensor::from_vec(nv, vec![n, lh, lw, 16], dev)?;
        let mut outs = Vec::with_capacity(self.tiles.len());
        for ti in 0..self.tiles.len() {
            let (ys, cache, used) = self.retry(dev, |st| {
                let t = &st.tiles[ti];
                let crop = |x: &Tensor| -> Result<Tensor> { Ok(x.narrow(1, t.y / 8, th)?.narrow(2, t.x / 8, tw)?.contiguous()?) };
                let (zt, et) = (crop(&z)?, crop(&eps)?);
                let inp = Tensor::cat(&[&zt, &et], 3)?.contiguous()?;
                let mut cache = if st.host_cache { t.cache.to_device(dev)? } else { t.cache.clone() };
                let (mut ys, mut used) = (Vec::new(), 0);
                for s in (0..n).step_by(CHUNK) {
                    let k = CHUNK.min(n - s);
                    // Содержание куска — среднее признаков его латентов и видимых прошлых.
                    let hist = CHUNK.min(first + s);
                    let f: Vec<Tensor> = t.feats.iter().skip(used).take(hist + k).map(|x| x.to_dtype(DType::F32)).collect::<synaptix_core::error::Result<_>>()?;
                    let mut ctx = f[0].clone();
                    for x in &f[1..] {
                        ctx = ctx.add(x)?;
                    }
                    let ctx = ctx.mul_scalar(1.0 / f.len() as f32)?;
                    let v = m.dit.forward(&inp.narrow(0, s, k)?.contiguous()?, &ctx, &mut cache)?;
                    ys.push(et.narrow(0, s, k)?.contiguous()?.sub(&v.mul_scalar(m.dit.cfg.gan_t)?)?);
                    // Следующему куску нужны только признаки этого.
                    used += hist;
                }
                Ok((ys, if st.host_cache { cache.to_device(Device::Cpu)? } else { cache }, used))
            })?;
            outs.extend(ys);
            let t = &mut self.tiles[ti];
            t.cache = cache;
            t.feats.drain(..used);
        }
        // Сведение плиток на хосте: латент мал, выгрузка одна на все плитки.
        let flat = Tensor::cat(&outs.iter().collect::<Vec<_>>(), 0)?.to_device(Device::Cpu)?.flatten_all()?.to_vec1::<f32>()?;
        drop(outs);
        let size = n * th * tw * 16;
        let mut acc = vec![0f32; n * lh * lw * 16];
        let mut wsum = vec![0f32; lh * lw];
        for (t, v) in self.tiles.iter().zip(flat.chunks_exact(size)) {
            let (y0, x0) = (t.y / 8, t.x / 8);
            for y in 0..th {
                for x in 0..tw {
                    let w = t.weight[y * tw + x];
                    let at = (y0 + y) * lw + x0 + x;
                    wsum[at] += w;
                    for f in 0..n {
                        let (d, s) = ((f * lh * lw + at) * 16, ((f * th + y) * tw + x) * 16);
                        for c in 0..16 {
                            acc[d + c] += v[s + c] * w;
                        }
                    }
                }
            }
        }
        acc.par_chunks_mut(16).enumerate().for_each(|(i, p)| p.iter_mut().for_each(|v| *v /= wsum[i % (lh * lw)]));
        let z = Tensor::from_vec(acc, vec![n, lh, lw, 16], dev)?.broadcast_mul(&self.std)?.broadcast_add(&self.mean)?;
        if let Some(k) = &mut self.keep_latents {
            k.push(z.clone());
        }
        Ok(z)
    }

    fn decode(&mut self, m: &Vovr, z: Option<&Tensor>, last: bool, emit: &mut dyn FnMut(RgbFrame)) -> Result<()> {
        // Кадры отдаются после удачного шага: повтор не должен их удвоить.
        self.retry(m.device, |s| s.decode_step(m, z, last))?.into_iter().for_each(emit);
        Ok(())
    }

    fn decode_step(&mut self, m: &Vovr, z: Option<&Tensor>, last: bool) -> Result<Vec<RgbFrame>> {
        let mut ready = Vec::new();
        let mut dec = self.dec.clone();
        let (ph, pw) = self.pad;
        let (oh, ow) = self.out;
        let dev = m.device;
        let (src, resize, dims, end) = (&self.src, &self.resize, self.dims, self.pushed - 1);
        // Кадры нужны трём ступеням декодера с разной задержкой: держать растянутыми
        // только до конца этого шага.
        let mut made: BTreeMap<usize, Tensor> = BTreeMap::new();
        let mut lr = |start: usize, n: usize| -> synaptix_core::error::Result<Tensor> {
            let mut v = Vec::with_capacity(n);
            for p in start..start + n {
                let i = p.saturating_sub(TRIM).min(end);
                if let std::collections::btree_map::Entry::Vacant(e) = made.entry(i) {
                    e.insert(canvas(src, resize, dims, i, dev)?.to_dtype(DType::F16)?.reshape(vec![1, ph, pw, 3])?);
                }
                v.push(made[&i].clone());
            }
            Tensor::cat(&v.iter().collect::<Vec<_>>(), 0)?.contiguous()
        };
        let mut seen = self.decoded;
        let mut emitted = self.emitted;
        let total = self.pushed;
        m.dec.step(&mut dec, z, last, &mut lr, &mut |y| {
            let v = y.narrow(1, 0, oh)?.narrow(2, 0, ow)?.contiguous()?.to_dtype(DType::F32)?.to_device(Device::Cpu)?.flatten_all()?.to_vec1::<f32>()?;
            for f in v.chunks_exact(oh * ow * 3) {
                seen += 1;
                if seen <= TRIM || emitted >= total {
                    continue;
                }
                let mut rgb = vec![0u8; f.len()];
                rgb.par_chunks_mut(1 << 16).zip(f.par_chunks(1 << 16)).for_each(|(d, s)| d.iter_mut().zip(s).for_each(|(d, s)| *d = (s.clamp(0.0, 1.0) * 255.0).round() as u8));
                emitted += 1;
                ready.push(RgbFrame { w: ow, h: oh, rgb });
            }
            Ok(())
        })?;
        self.dec = dec;
        self.emitted = emitted;
        self.decoded = seen;
        self.stats.frames = emitted;
        // Кадры, чей выход отдан, больше не нужны (последний — образец дополнения).
        let keep = self.emitted.min(end);
        self.src = self.src.split_off(&keep);
        Ok(ready)
    }
}

/// Кадр `i`, растянутый и дополненный до холста: `[H, W, 3]` F32 в [0, 1].
fn canvas(src: &BTreeMap<usize, Vec<u8>>, r: &Resize, (h, w): (usize, usize), i: usize, dev: Device) -> synaptix_core::error::Result<Tensor> {
    let b = src.get(&i).ok_or_else(|| synaptix_core::error::SynaptixError::Other(format!("кадр {i} уже отпущен")))?;
    let v: Vec<f32> = b.iter().map(|&x| x as f32 / 255.0).collect();
    r.apply(&Tensor::from_vec(v, vec![h, w, 3], dev)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiles_cover_and_overlap() {
        for (len, ov) in [(512, 128), (720, 128), (1088, 128), (1440, 128), (2160, 64), (3840, 128)] {
            let s = tile_starts(len, 512, ov);
            assert_eq!(s[0], 0);
            assert_eq!(s.last().unwrap() + 512, len.max(512));
            for p in s.windows(2) {
                assert!(p[0] + 512 >= p[1] + ov - ALIGN, "{len}: {s:?}");
                assert_eq!(p[1] % ALIGN, 0);
            }
        }
    }

    #[test]
    fn weights_blend_is_positive() {
        let s = [0usize, 40, 90];
        let mut sum = [0f32; 154];
        for i in 0..3 {
            for (k, w) in tile_weight(&s, i, 64).iter().enumerate() {
                sum[s[i] + k] += w;
            }
        }
        assert!(sum.iter().all(|&w| w > 0.2 && w < 1.6));
    }

    #[test]
    fn noise_is_normal_and_repeatable() {
        let a = noise(7, 3, 64, 64);
        assert_eq!(a, noise(7, 3, 64, 64));
        assert_ne!(a, noise(7, 4, 64, 64));
        let n = a.len() as f32;
        let mean = a.iter().sum::<f32>() / n;
        let var = a.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / n;
        assert!(mean.abs() < 0.02 && (var - 1.0).abs() < 0.03, "{mean} {var}");
    }
}
