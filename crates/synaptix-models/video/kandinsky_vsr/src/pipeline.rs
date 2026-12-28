//! Пайплайн Kandinsky 6 Video SR (как diffusers `Kandinsky6SRPipeline`):
//! видео → K-VAE → плитки латента → латентный увеличитель → шум σ = 0,7 → два
//! шага π-Flow DiT → декод плитки → сведение окнами Ханна.

use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use rayon::prelude::*;
use synaptix_core::{device::Device, dtype::DType, grad::no_grad, tensor::Tensor};
use synaptix_image_qwen::memory;
use synaptix_image_qwen::source::{QwenImageSource, Weights};

use crate::config::{vae_scaling, DitConfig};
use crate::scheduler::{schedule, PiflowConfig, PiflowStep};
use crate::transformer::VsrDit;
use crate::upscaler::LatentUpscaler;
use crate::vae::{Decoder, Encoder};
use crate::vae_cl::{DecoderCl, EncoderCl};

/// K-VAE: «каналы последними» на карте в BF16/F16, иначе NCDHW.
enum Vae {
    Cl(EncoderCl, DecoderCl),
    Ncdhw(Encoder, Decoder),
}

impl Vae {
    fn encode(&self, x: &Tensor) -> synaptix_core::error::Result<Tensor> {
        match self {
            Vae::Cl(e, _) => e.encode(x),
            Vae::Ncdhw(e, _) => e.encode(x),
        }
    }

    fn decode_with(&self, z: &Tensor, f: &mut dyn FnMut(Tensor) -> synaptix_core::error::Result<()>) -> synaptix_core::error::Result<()> {
        match self {
            Vae::Cl(_, d) => d.decode_with(z, f),
            Vae::Ncdhw(_, d) => d.decode_with(z, f),
        }
    }
}
use crate::{KandinskyVsrError, Result};

/// Кадры RGB8 подряд (`w·h·3` на кадр).
#[derive(Clone, Debug)]
pub struct VideoFrames {
    pub w: usize,
    pub h: usize,
    pub frames: Vec<Vec<u8>>,
}

#[derive(Debug, Default, Clone)]
pub struct VsrStats {
    pub tiles: usize,
    pub encode_ms: f64,
    pub upscale_ms: f64,
    pub dit_ms: f64,
    pub decode_ms: f64,
    pub total_ms: f64,
}

/// Подмена шума для сверки: `[T, h, w, 64]` на каждую плитку по порядку.
pub type NoiseFn<'a> = dyn FnMut(usize, &[usize]) -> Result<Tensor> + 'a;

pub struct KandinskyVsr {
    pub dit: VsrDit,
    vae: Vae,
    up_weights: Weights,
    up_names: Vec<String>,
    upscalers: Mutex<HashMap<usize, Arc<LatentUpscaler>>>,
    sched: PiflowConfig,
    scaling: f32,
    device: Device,
    dtype: DType,
    pub lq_noise_scale: f32,
    pub min_overlap: f32,
    /// Сводить плитки в латенте и декодировать кадр один раз (плитками декодера с
    /// малым перекрытием) вместо декодирования каждой плитки DiT целиком, как у
    /// оригинала: там одна точка кадра декодируется 1,7–2,3 раза. Раскладка плиток
    /// DiT при этом — с наименьшей суммарной площадью. См. [`Self::fast`].
    pub latent_merge: bool,
}

const SNAP: usize = 16;
const TEMPORAL: usize = 4;

fn trace(what: &str) {
    if std::env::var_os("VSR_TRACE").is_some() {
        eprintln!("[vsr] {what}");
    }
}

fn sync(dev: Device) {
    if let Device::Cuda(o) = dev {
        let _ = synaptix_core::device::cuda::synchronize_all(o);
    }
}

/// Начала плиток (`_tile_positions`): равномерно, кратно `snap`, перекрытие ≥ `min_overlap`.
pub fn tile_positions(length: usize, tile: usize, min_overlap: f32, snap: usize) -> Vec<usize> {
    if tile >= length {
        return vec![0];
    }
    let span = (length - tile) / snap;
    let max_stride = (((tile as f64) * (1.0 - min_overlap as f64) / snap as f64).floor() as usize).max(1);
    let count = span.div_ceil(max_stride) + 1;
    (0..count).map(|i| ((i * span) as f64 / (count - 1) as f64).round() as usize * snap).collect()
}

/// Сторона плитки декодера (в латенте) и перекрытие соседних. Декодер свёрточный,
/// без глобального внимания и норм по кадру — вдали от края плитки выход тот же.
/// Ступени — от быстрой к экономной: видеопамять делят и другие процессы, при
/// нехватке декодер переходит на следующую (см. [`KandinskyVsr::decode_merged`]).
const DEC_TILES: [(usize, usize); 4] = [(40, 36), (28, 36), (28, 28), (20, 20)];
const DEC_OVERLAP: usize = 6;

/// Плитки декодера по оси: (длина плитки, начала) — равные, не длиннее `max`.
fn dec_tiles(len: usize, max: usize) -> (usize, Vec<usize>) {
    if len <= max {
        return (len, vec![0]);
    }
    let n = (len - DEC_OVERLAP).div_ceil(max - DEC_OVERLAP);
    let tile = (len + (n - 1) * DEC_OVERLAP).div_ceil(n);
    (tile, (0..n).map(|i| i * (len - tile) / (n - 1)).collect())
}

/// Вес плитки декодера по оси в пикселях: 1 внутри, линейный спад на перекрытии у
/// внутренних краёв; крайние `SNAP` пикселей (дополнение свёрток) почти не весят.
fn dec_ramp(tile: usize, first: bool, last: bool) -> Vec<f32> {
    let n = tile * SNAP;
    let r = ((DEC_OVERLAP - 1) * SNAP) as f32;
    let side = |d: usize| ((d as f32 + 0.5 - SNAP as f32) / r).clamp(1e-3, 1.0);
    (0..n).map(|i| (if first { 1.0 } else { side(i) }).min(if last { 1.0 } else { side(n - 1 - i) })).collect()
}

/// Окно Ханна без нулей по краям: `hann(n + 2)[1..n+1]` (periodic, как torch).
fn hann(n: usize) -> Vec<f32> {
    let l = (n + 2) as f64;
    (1..=n).map(|i| (0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / l).cos()) as f32).collect()
}

impl KandinskyVsr {
    pub fn load(path: impl AsRef<Path>, device: Device, dtype: DType) -> Result<Self> {
        let src = QwenImageSource::open(path)?;
        let cfg = DitConfig::from_json(&src.read("transformer/config.json")?)?;
        let sched = src
            .read_opt("scheduler/scheduler_config.json")
            .and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok())
            .map(|v| PiflowConfig::from_json(&v))
            .unwrap_or_default();
        let scaling = vae_scaling(src.read_opt("vae/config.json").as_deref());
        let tw = src.weights("transformer")?;
        let vw = src.weights("vae")?;
        let up_weights = src.weights("latent_upscaler")?;
        let _g = memory::weights_guard(device);
        let ctx = |what: &'static str| move |e: KandinskyVsrError| KandinskyVsrError::Load(format!("{what}: {e}"));
        let dit = VsrDit::load(&|n, dt| tw.get(n, device, dt), &cfg, device, dtype).map_err(KandinskyVsrError::from).map_err(ctx("DiT"))?;
        let vnames = vw.names();
        let gv = |n: &str| vw.get(n, device, dtype);
        let cl = device.is_cuda() && matches!(dtype, DType::BF16 | DType::F16) && std::env::var("SYN_VSR_CL").as_deref() != Ok("0");
        let vae = if cl {
            Vae::Cl(
                EncoderCl::load(&gv, &vnames).map_err(KandinskyVsrError::from).map_err(ctx("VAE-энкодер"))?,
                DecoderCl::load(&gv, &vnames).map_err(KandinskyVsrError::from).map_err(ctx("VAE-декодер"))?,
            )
        } else {
            Vae::Ncdhw(
                Encoder::load(&gv, &vnames).map_err(KandinskyVsrError::from).map_err(ctx("VAE-энкодер"))?,
                Decoder::load(&gv, &vnames).map_err(KandinskyVsrError::from).map_err(ctx("VAE-декодер"))?,
            )
        };
        let up_names = up_weights.names();
        Ok(Self {
            dit,
            vae,
            up_weights,
            up_names,
            upscalers: Mutex::new(HashMap::new()),
            sched,
            scaling,
            device,
            dtype,
            lq_noise_scale: 0.7,
            min_overlap: 0.2,
            latent_merge: false,
        })
    }

    /// Быстрый режим: сведение в латенте, перекрытие плиток DiT от 10 %.
    /// Результат не побитно как у оригинала, работа — примерно вдвое меньше.
    pub fn fast(mut self) -> Self {
        self.latent_merge = true;
        self.min_overlap = 0.1;
        self
    }

    pub fn device(&self) -> Device {
        self.device
    }

    /// Увеличитель латента ×2 / ×4 (банк: `_models.0` — ×2, `_models.1` — ×4).
    fn upscaler(&self, scale: usize) -> Result<Arc<LatentUpscaler>> {
        if let Some(u) = self.upscalers.lock().unwrap().get(&scale) {
            return Ok(u.clone());
        }
        let index = match scale {
            2 => 0,
            4 => 1,
            _ => return Err(KandinskyVsrError::Config(format!("латентного увеличителя ×{scale} нет"))),
        };
        let _g = memory::weights_guard(self.device);
        let (dev, dt) = (self.device, self.dtype);
        let u = Arc::new(LatentUpscaler::load(&|n| self.up_weights.get(n, dev, dt), &self.up_names, index, scale)?);
        self.upscalers.lock().unwrap().insert(scale, u.clone());
        Ok(u)
    }

    /// Видео `[1, 3, N, H, W]` в [-1, 1] → латент `[1, 64, T, H/16, W/16]` (·scaling).
    pub fn encode_video(&self, video: &Tensor) -> Result<Tensor> {
        // (v + 1)·(127.5/128) − 1 — по шагу, с округлением к типу VAE, как у оригинала.
        let v = video.to_dtype(self.dtype)?.add_scalar(1.0)?.mul_scalar(127.5 / 128.0)?.add_scalar(-1.0)?;
        let m = self.vae.encode(&v)?;
        let c = m.dims()[1] / 2;
        Ok(m.narrow(1, 0, c)?.contiguous()?.mul_scalar(self.scaling)?)
    }

    /// Латент `[1, 64, T, h, w]` (·scaling) → видео `[1, 3, N, H, W]` в [-1, 1] (F32).
    pub fn decode_latents(&self, z: &Tensor) -> Result<Tensor> {
        let zd = z.to_dtype(self.dtype)?.mul_scalar(1.0 / self.scaling)?;
        let mut parts = Vec::new();
        self.vae.decode_with(&zd, &mut |seg| {
            parts.push(seg.to_dtype(DType::F32)?.add_scalar(1.0)?.mul_scalar(128.0 / 127.5)?.add_scalar(-1.0)?.clamp(-1.0, 1.0)?);
            Ok(())
        })?;
        let refs: Vec<&Tensor> = parts.iter().collect();
        Ok(Tensor::cat(&refs, 2)?)
    }

    /// Шаги π-Flow для плитки: латент `[T, h, w, 64]` (тип модели) → итог.
    pub fn denoise(&self, mut lat: Tensor, steps: &[PiflowStep]) -> Result<Tensor> {
        let c = lat.dims()[3];
        for st in steps {
            let mut zd = lat.dims().to_vec();
            let zeros = Tensor::zeros(zd.clone(), self.dtype, self.device)?;
            zd[3] = 1;
            let mask = Tensor::zeros(zd, self.dtype, self.device)?;
            let inp = Tensor::cat(&[&lat, &zeros, &mask], 3)?;
            drop((zeros, mask));
            let u = self.dit.forward(&inp, st.timestep)?;
            drop(inp);
            let x = lat.to_dtype(DType::F32)?;
            let mut acc = x.mul_scalar(st.a)?;
            for (g, &bg) in st.b.iter().enumerate() {
                if bg != 0.0 {
                    acc = acc.sub(&u.narrow(3, g * c, c)?.contiguous()?.mul_scalar(st.sigma * bg)?)?;
                }
            }
            lat = acc.to_dtype(self.dtype)?;
        }
        Ok(lat)
    }

    /// Увеличить клип: `scale` — 2, 2,25 или 4; `seed` — шум плиток.
    /// Кадров должно быть `1 + 4k`, стороны — кратны 16 (см. [`Self::upscale`]).
    pub fn upscale_clip(
        &self,
        video: &Tensor,
        scale: f32,
        seed: u64,
        noise: Option<&mut NoiseFn<'_>>,
        progress: &mut dyn FnMut(usize, usize),
    ) -> Result<(Tensor, VsrStats)> {
        no_grad(|| self.upscale_clip_inner(video, scale, seed, noise, progress))
    }

    fn upscale_clip_inner(
        &self,
        video: &Tensor,
        scale: f32,
        seed: u64,
        mut noise: Option<&mut NoiseFn<'_>>,
        progress: &mut dyn FnMut(usize, usize),
    ) -> Result<(Tensor, VsrStats)> {
        let t_all = Instant::now();
        let mut st = VsrStats::default();
        let ts = match scale {
            s if (s - 2.0).abs() < 1e-6 || (s - 2.25).abs() < 1e-6 => 2usize,
            s if (s - 4.0).abs() < 1e-6 => 4,
            s => return Err(KandinskyVsrError::Config(format!("масштаб {s}: 2, 2,25 или 4"))),
        };
        let d = video.dims().to_vec();
        let (n, h, w) = (d[2], d[3], d[4]);
        if (n - 1) % TEMPORAL != 0 {
            return Err(KandinskyVsrError::Config(format!("кадров {n}: нужно 1 + 4k")));
        }
        let work = |&(bh, bw): &(usize, usize)| {
            let (th, tw) = (bh / ts, bw / ts);
            tile_positions(h.max(th), th, self.min_overlap, SNAP).len() * tile_positions(w.max(tw), tw, self.min_overlap, SNAP).len() * bh * bw
        };
        let (bh, bw) = *self
            .dit
            .config()
            .tile_sizes
            .iter()
            .min_by(|a, b| {
                if self.latent_merge && work(a) != work(b) {
                    return work(a).cmp(&work(b));
                }
                let da = (a.1 as f64 / a.0 as f64 - w as f64 / h as f64).abs();
                let db = (b.1 as f64 / b.0 as f64 - w as f64 / h as f64).abs();
                da.partial_cmp(&db).unwrap()
            })
            .unwrap();
        let (th, tw) = (bh / ts, bw / ts);
        if h < th || w < tw {
            // Меньше плитки: дополнить повтором края (оригинал на таком падает),
            // увеличить и обрезать.
            let (ph, pw) = (h.max(th), w.max(tw));
            let rows: Vec<u32> = (0..ph).map(|y| y.min(h - 1) as u32).collect();
            let cols: Vec<u32> = (0..pw).map(|x| x.min(w - 1) as u32).collect();
            let padded = video
                .index_select(3, &Tensor::from_vec(rows, vec![ph], video.device())?)?
                .index_select(4, &Tensor::from_vec(cols, vec![pw], video.device())?)?
                .contiguous()?;
            let (out, st) = self.upscale_clip_inner(&padded, scale, seed, noise, progress)?;
            let out = out.narrow(3, 0, h * ts)?.narrow(4, 0, w * ts)?.contiguous()?;
            return Ok((out, st));
        }
        let tops = tile_positions(h, th, self.min_overlap, SNAP);
        let lefts = tile_positions(w, tw, self.min_overlap, SNAP);
        let grid: Vec<(usize, usize)> = tops.iter().flat_map(|&t| lefts.iter().map(move |&l| (t, l))).collect();
        st.tiles = grid.len();

        let t0 = Instant::now();
        trace("кодирование");
        let lat = self.encode_video(video)?;
        sync(self.device);
        memory::release_pools(self.device);
        st.encode_ms = t0.elapsed().as_secs_f64() * 1e3;

        let (oh, ow) = (h * ts, w * ts);
        let wy = hann(bh);
        let wx = hann(bw);
        let mut weight = vec![0f32; oh * ow];
        for &(top, left) in &grid {
            let (y0, x0) = (top * ts, left * ts);
            for y in 0..bh {
                for x in 0..bw {
                    weight[(y0 + y) * ow + x0 + x] += wy[y] * wx[x];
                }
            }
        }
        let mut acc = vec![0f32; 3 * n * oh * ow];
        // Сведение в латенте: сумма [T, OH/16, OW/16, C] с окном Ханна по плитке.
        let (lh, lw) = (oh / SNAP, ow / SNAP);
        let (lwy, lwx) = (hann(bh / SNAP), hann(bw / SNAP));
        let mut lacc: Vec<f32> = Vec::new();
        let mut lweight = vec![0f32; if self.latent_merge { lh * lw } else { 0 }];
        let steps = schedule(&self.sched, 2);
        let up = self.upscaler(ts)?;
        let c1 = (1.0 - self.lq_noise_scale * self.lq_noise_scale).sqrt();
        let mut rng_seed = seed;
        for (ti, &(top, left)) in grid.iter().enumerate() {
            let t1 = Instant::now();
            let crop = lat.narrow(3, top / SNAP, th / SNAP)?.narrow(4, left / SNAP, tw / SNAP)?.contiguous()?;
            trace("увеличитель");
            let lq = up.forward(&crop)?;
            drop(crop);
            let lq = lq.squeeze(0)?.permute(vec![1, 2, 3, 0])?.contiguous()?.to_dtype(self.dtype)?;
            sync(self.device);
            st.upscale_ms += t1.elapsed().as_secs_f64() * 1e3;
            let shape = lq.dims().to_vec();
            let z = match noise.as_mut() {
                Some(f) => f(ti, &shape)?.to_device(self.device)?.to_dtype(self.dtype)?,
                None => {
                    let z = Tensor::randn_seeded(shape.clone(), rng_seed, Device::Cpu)?.to_device(self.device)?.to_dtype(self.dtype)?;
                    rng_seed = rng_seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
                    z
                }
            };
            let lat0 = lq.mul_scalar(c1)?.add(&z.mul_scalar(self.lq_noise_scale)?)?;
            drop((lq, z));
            let t2 = Instant::now();
            trace("DiT");
            let fin = self.denoise(lat0, &steps)?;
            trace("декод");
            sync(self.device);
            st.dit_ms += t2.elapsed().as_secs_f64() * 1e3;
            if self.latent_merge {
                let d = fin.dims().to_vec();
                let (nt, th, tw, c) = (d[0], d[1], d[2], d[3]);
                let host = fin.to_dtype(DType::F32)?.to_device(Device::Cpu)?.flatten_all()?.to_vec1::<f32>()?;
                drop(fin);
                lacc.resize(nt * lh * lw * c, 0.0);
                let (y0, x0) = (top * ts / SNAP, left * ts / SNAP);
                for y in 0..th {
                    for x in 0..tw {
                        lweight[(y0 + y) * lw + x0 + x] += lwy[y] * lwx[x];
                    }
                }
                lacc.par_chunks_mut(lh * lw * c).enumerate().for_each(|(t, fr)| {
                    for y in 0..th {
                        for x in 0..tw {
                            let k = lwy[y] * lwx[x];
                            let src = &host[((t * th + y) * tw + x) * c..][..c];
                            for (o, v) in fr[((y0 + y) * lw + x0 + x) * c..][..c].iter_mut().zip(src) {
                                *o += v * k;
                            }
                        }
                    }
                });
                progress(ti + 1, grid.len());
                continue;
            }
            let t3 = Instant::now();
            let zdec = fin.permute(vec![3, 0, 1, 2])?.contiguous()?.unsqueeze(0)?.mul_scalar(1.0 / self.scaling)?;
            drop(fin);
            memory::release_pools(self.device);
            let (y0, x0) = (top * ts, left * ts);
            let mut f0 = 0usize;
            self.vae.decode_with(&zdec, &mut |seg| {
                let seg = seg.to_dtype(DType::F32)?.add_scalar(1.0)?.mul_scalar(128.0 / 127.5)?.add_scalar(-1.0)?.clamp(-1.0, 1.0)?;
                let sd = seg.dims().to_vec();
                let nf = sd[2];
                let host = seg.to_device(Device::Cpu)?.flatten_all()?.to_vec1::<f32>()?;
                blend(&mut acc, (n, oh, ow), &host, (nf, bh, bw), (f0, y0, x0), &wy, &wx);
                f0 += nf;
                Ok(())
            })?;
            st.decode_ms += t3.elapsed().as_secs_f64() * 1e3;
            memory::release_pools(self.device);
            progress(ti + 1, grid.len());
        }
        if self.latent_merge {
            let t3 = Instant::now();
            memory::release_pools(self.device);
            self.decode_merged(lacc, &lweight, (lh, lw), n, &mut acc, &mut weight)?;
            st.decode_ms += t3.elapsed().as_secs_f64() * 1e3;
            memory::release_pools(self.device);
        }
        acc.par_chunks_mut(oh * ow).for_each(|fr| {
            for (v, w) in fr.iter_mut().zip(&weight) {
                *v = (*v / w).clamp(-1.0, 1.0);
            }
        });
        let out = Tensor::from_vec(acc, vec![1, 3, n, oh, ow], Device::Cpu)?;
        st.total_ms = t_all.elapsed().as_secs_f64() * 1e3;
        Ok((out, st))
    }

    /// Декодировать сведённый латент (`lacc` — взвешенная сумма, `lweight` — веса)
    /// плитками декодера в `acc [3, n, OH, OW]`; `weight` — новые веса пикселей.
    /// Не хватило видеопамяти — заново плитками следующей ступени `DEC_TILES`.
    fn decode_merged(&self, mut lacc: Vec<f32>, lweight: &[f32], (lh, lw): (usize, usize), n: usize, acc: &mut [f32], weight: &mut [f32]) -> Result<()> {
        let nt = (n - 1) / TEMPORAL + 1;
        let c = lacc.len() / (nt * lh * lw);
        lacc.par_chunks_mut(lh * lw * c).for_each(|fr| {
            for (px, w) in fr.chunks_exact_mut(c).zip(lweight) {
                px.iter_mut().for_each(|v| *v /= w);
            }
        });
        let z = Tensor::from_vec(lacc, vec![nt, lh, lw, c], Device::Cpu)?.to_device(self.device)?.to_dtype(self.dtype)?;
        let first = std::env::var("VSR_DEC_STEP").ok().and_then(|s| s.parse::<usize>().ok()).unwrap_or(0).min(DEC_TILES.len() - 1);
        for (i, &tile) in DEC_TILES.iter().enumerate().skip(first) {
            match self.decode_tiles(&z, tile, n, acc, weight) {
                Err(e) if e.is_oom() && i + 1 < DEC_TILES.len() => {
                    trace(&format!("декодер: плитка {tile:?} не поместилась, меньше"));
                    memory::release_pools(self.device);
                }
                r => return r,
            }
        }
        unreachable!("последняя ступень возвращает результат")
    }

    /// Декодировать латент `z [T, lh, lw, C]` плитками не больше `max`; `acc` и
    /// `weight` считаются с нуля.
    fn decode_tiles(&self, z: &Tensor, max: (usize, usize), n: usize, acc: &mut [f32], weight: &mut [f32]) -> Result<()> {
        let (lh, lw) = (z.dims()[1], z.dims()[2]);
        let (oh, ow) = (lh * SNAP, lw * SNAP);
        let (th, ys) = dec_tiles(lh, max.0);
        let (tw, xs) = dec_tiles(lw, max.1);
        let (ph, pw) = (th * SNAP, tw * SNAP);
        acc.fill(0.0);
        weight.fill(0.0);
        for (yi, &ty) in ys.iter().enumerate() {
            for (xi, &tx) in xs.iter().enumerate() {
                let wy = dec_ramp(th, yi == 0, yi + 1 == ys.len());
                let wx = dec_ramp(tw, xi == 0, xi + 1 == xs.len());
                let (y0, x0) = (ty * SNAP, tx * SNAP);
                for y in 0..ph {
                    for x in 0..pw {
                        weight[(y0 + y) * ow + x0 + x] += wy[y] * wx[x];
                    }
                }
                let crop = z.narrow(1, ty, th)?.narrow(2, tx, tw)?.contiguous()?;
                let zdec = crop.permute(vec![3, 0, 1, 2])?.contiguous()?.unsqueeze(0)?.mul_scalar(1.0 / self.scaling)?;
                drop(crop);
                let mut f0 = 0usize;
                self.vae.decode_with(&zdec, &mut |seg| {
                    let seg = seg.to_dtype(DType::F32)?.add_scalar(1.0)?.mul_scalar(128.0 / 127.5)?.add_scalar(-1.0)?.clamp(-1.0, 1.0)?;
                    let nf = seg.dims()[2];
                    let host = seg.to_device(Device::Cpu)?.flatten_all()?.to_vec1::<f32>()?;
                    blend(acc, (n, oh, ow), &host, (nf, ph, pw), (f0, y0, x0), &wy, &wx);
                    f0 += nf;
                    Ok(())
                })?;
            }
        }
        Ok(())
    }

    /// Длинное видео — окнами по `window` кадров (`1 + 4k`, по умолчанию 121 —
    /// длина, на которой училась модель) с перекрытием `overlap` кадров; в
    /// перекрытии — линейный переход. `on_frames(готовые)` получает кадры по
    /// порядку, как только они больше не изменятся.
    #[allow(clippy::too_many_arguments)]
    pub fn upscale_long(
        &self,
        v: &VideoFrames,
        scale: f32,
        seed: u64,
        window: usize,
        overlap: usize,
        progress: &mut dyn FnMut(usize, usize),
        on_frames: &mut dyn FnMut(&[Vec<u8>], usize, usize) -> Result<()>,
    ) -> Result<VsrStats> {
        let n = v.frames.len();
        if n <= window {
            let (out, st) = self.upscale(v, scale, seed, progress)?;
            on_frames(&out.frames, out.w, out.h)?;
            return Ok(st);
        }
        let step = window - overlap;
        let starts: Vec<usize> = {
            let mut s = vec![0];
            while s.last().unwrap() + window < n {
                s.push((s.last().unwrap() + step).min(n.saturating_sub(window)));
            }
            s.dedup();
            s
        };
        let total = starts.len();
        let mut stats = VsrStats::default();
        // Хвост прошлого окна, ещё не отданный: (кадр начала, кадры).
        let mut pending: Option<(usize, Vec<Vec<u8>>)> = None;
        let (mut ow, mut oh) = (0, 0);
        for (ci, &s0) in starts.iter().enumerate() {
            let end = (s0 + window).min(n);
            let clip = VideoFrames { w: v.w, h: v.h, frames: v.frames[s0..end].to_vec() };
            let (out, st) = self.upscale(&clip, scale, seed.wrapping_add(ci as u64), &mut |_, _| {})?;
            progress(ci + 1, total);
            stats.tiles += st.tiles;
            stats.encode_ms += st.encode_ms;
            stats.upscale_ms += st.upscale_ms;
            stats.dit_ms += st.dit_ms;
            stats.decode_ms += st.decode_ms;
            stats.total_ms += st.total_ms;
            ow = out.w;
            oh = out.h;
            let mut frames = out.frames;
            if let Some((p0, prev)) = pending.take() {
                // prev покрывает [p0, p0 + prev.len()); пересечение с [s0, end).
                let ov = (p0 + prev.len()).saturating_sub(s0);
                let head = s0 - p0;
                on_frames(&prev[..head], ow, oh)?;
                for k in 0..ov {
                    let a = (k + 1) as f32 / (ov + 1) as f32;
                    let (pa, pb) = (&prev[head + k], &mut frames[k]);
                    for (x, y) in pa.iter().zip(pb.iter_mut()) {
                        *y = (*x as f32 * (1.0 - a) + *y as f32 * a).round() as u8;
                    }
                }
            }
            if ci + 1 == total {
                on_frames(&frames, ow, oh)?;
            } else {
                pending = Some((s0, frames));
            }
        }
        Ok(stats)
    }

    /// Кадры RGB8 → увеличенные кадры. Число кадров дополняется повтором
    /// последнего до `1 + 4k`, стороны обрезаются до кратных 16 (как
    /// `VideoProcessor` округляет вниз), при ×2,25 — билинейное ×1,125.
    pub fn upscale(&self, v: &VideoFrames, scale: f32, seed: u64, progress: &mut dyn FnMut(usize, usize)) -> Result<(VideoFrames, VsrStats)> {
        let n0 = v.frames.len();
        if n0 == 0 {
            return Err(KandinskyVsrError::Config("нет кадров".into()));
        }
        let n = n0 + (TEMPORAL - (n0 - 1) % TEMPORAL) % TEMPORAL;
        let pre = (scale - 2.25).abs() < 1e-6;
        // ×2 / ×4: стороны дополняются повтором края до кратных 16, выход
        // обрезается обратно (оригинал округляет вниз и теряет край кадра).
        // ×2,25 — как у оригинала: вниз до кратных 16, затем билинейно ×1,125.
        let (mut h, mut w) = if pre { (v.h / SNAP * SNAP, v.w / SNAP * SNAP) } else { (v.h.div_ceil(SNAP) * SNAP, v.w.div_ceil(SNAP) * SNAP) };
        let (th, tw) = if pre {
            (((h as f64 * 1.125 / SNAP as f64).round() as usize) * SNAP, ((w as f64 * 1.125 / SNAP as f64).round() as usize) * SNAP)
        } else {
            (h, w)
        };
        let mut data = vec![0f32; 3 * n * th * tw];
        data.par_chunks_mut(n * th * tw).enumerate().for_each(|(ch, plane)| {
            for f in 0..n {
                let src = &v.frames[f.min(n0 - 1)];
                for y in 0..th {
                    for x in 0..tw {
                        let val = if pre {
                            bilinear(src, v.w, ch, (y as f32 + 0.5) * h as f32 / th as f32 - 0.5, (x as f32 + 0.5) * w as f32 / tw as f32 - 0.5, w, h)
                        } else {
                            src[(y.min(v.h - 1) * v.w + x.min(v.w - 1)) * 3 + ch] as f32 / 255.0 * 2.0 - 1.0
                        };
                        plane[f * th * tw + y * tw + x] = val;
                    }
                }
            }
        });
        if pre {
            h = th;
            w = tw;
        }
        let video = Tensor::from_vec(data, vec![1, 3, n, h, w], self.device)?;
        let (out, st) = self.upscale_clip(&video, if pre { 2.0 } else { scale }, seed, None, progress)?;
        let d = out.dims().to_vec();
        let (fh, fw) = (d[3], d[4]);
        let k = fh / h;
        let (oh, ow) = if pre { (fh, fw) } else { (v.h * k, v.w * k) };
        let host = out.flatten_all()?.to_vec1::<f32>()?;
        let frames: Vec<Vec<u8>> = (0..n0)
            .into_par_iter()
            .map(|f| {
                let mut px = vec![0u8; oh * ow * 3];
                for i in 0..oh * ow {
                    let (y, x) = (i / ow, i % ow);
                    for ch in 0..3 {
                        let v = host[ch * n * fh * fw + f * fh * fw + y * fw + x];
                        px[i * 3 + ch] = ((v * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
                    }
                }
                px
            })
            .collect();
        Ok((VideoFrames { w: ow, h: oh, frames }, st))
    }
}

/// Прибавить плитку `host [3, nf, ph, pw]` с весами `wy·wx` в `acc [3, n, oh, ow]`.
fn blend(acc: &mut [f32], (n, oh, ow): (usize, usize, usize), host: &[f32], (nf, ph, pw): (usize, usize, usize), (f0, y0, x0): (usize, usize, usize), wy: &[f32], wx: &[f32]) {
    acc.par_chunks_mut(oh * ow).enumerate().for_each(|(i, fr)| {
        let (ch, f) = (i / n, i % n);
        if f < f0 || f >= f0 + nf {
            return;
        }
        let src = &host[(ch * nf + f - f0) * ph * pw..][..ph * pw];
        for y in 0..ph {
            let row = &mut fr[(y0 + y) * ow + x0..][..pw];
            for ((o, v), k) in row.iter_mut().zip(&src[y * pw..][..pw]).zip(wx) {
                *o += v * k * wy[y];
            }
        }
    });
}

/// Билинейная выборка канала из RGB8 (в [-1, 1]), координаты источника, края прижаты.
fn bilinear(src: &[u8], stride_w: usize, ch: usize, sy: f32, sx: f32, w: usize, h: usize) -> f32 {
    let sy = sy.max(0.0);
    let sx = sx.max(0.0);
    let y0 = (sy.floor() as usize).min(h - 1);
    let x0 = (sx.floor() as usize).min(w - 1);
    let (y1, x1) = ((y0 + 1).min(h - 1), (x0 + 1).min(w - 1));
    let (fy, fx) = (sy - y0 as f32, sx - x0 as f32);
    let p = |y: usize, x: usize| src[(y * stride_w + x) * 3 + ch] as f32 / 255.0 * 2.0 - 1.0;
    let top = p(y0, x0) * (1.0 - fx) + p(y0, x1) * fx;
    let bot = p(y1, x0) * (1.0 - fx) + p(y1, x1) * fx;
    top * (1.0 - fy) + bot * fy
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tile_positions_like_reference() {
        assert_eq!(tile_positions(256, 256, 0.2, 16), vec![0]);
        // span = (480 − 256)/16 = 14, max_stride = ⌊256·0,8/16⌋ = 12, count = 3.
        assert_eq!(tile_positions(480, 256, 0.2, 16), vec![0, 112, 224]);
    }

    #[test]
    fn dec_tiles_cover_and_overlap() {
        let sides = DEC_TILES.iter().flat_map(|&(a, b)| [a, b]);
        for (len, max) in sides.flat_map(|m| [16, 40, 41, 68, 90, 135, 240, 300].map(|l| (l, m))) {
            let (t, p) = dec_tiles(len, max);
            assert!(t <= max, "{len}: плитка {t}");
            assert_eq!((p[0], p[p.len() - 1] + t), (0, len));
            assert!(p.windows(2).all(|w| w[0] + t >= w[1] + DEC_OVERLAP), "{len}: {p:?} по {t}");
            // веса нигде не обнуляются
            let mut sum = vec![0f32; len * SNAP];
            for (i, &s) in p.iter().enumerate() {
                for (k, v) in dec_ramp(t, i == 0, i + 1 == p.len()).iter().enumerate() {
                    sum[s * SNAP + k] += v;
                }
            }
            assert!(sum.iter().all(|&v| v > 0.3), "{len}");
        }
    }
}
