//! Kandinsky 6 Video SR как [`Upscaler`]: диффузионная модель с K-VAE не
//! покадровая — кадры копятся окнами по `window` (121, длина обучения) с
//! перекрытием `overlap` кадров, перекрытие сводится линейным переходом.
//! Задержка — окно; конец потока — [`Upscaler::flush`]. Не для реального
//! времени: около секунды и больше на кадр.

use std::path::Path;

use synaptix_core::{device::Device, dtype::DType};
use synaptix_video_kandinsky_vsr::pipeline::VideoFrames;
use synaptix_video_kandinsky_vsr::KandinskyVsr;

use crate::{Error, Frame, Result, Upscaler};

pub const ARCH: &str = synaptix_video_kandinsky_vsr::ARCH;

pub struct Kandinsky {
    /// `Option` — чтобы в `Drop` сначала отпустить веса, затем вернуть пулы драйверу.
    m: Option<KandinskyVsr>,
    ordinal: usize,
    scale: u32,
    window: usize,
    overlap: usize,
    seed: u64,
    w: usize,
    h: usize,
    /// Входные кадры RGB текущего окна (в начале — хвост прошлого окна).
    buf: Vec<Vec<u8>>,
    /// Сколько кадров `buf` уже увеличены прошлым окном (их выход — в `pending`).
    covered: usize,
    /// Выход прошлого окна на перекрытии, ещё не отданный.
    pending: Vec<Vec<u8>>,
    out_w: u32,
    out_h: u32,
    rgba: Vec<u8>,
    name: String,
}

/// Паузы (с) перед повтором окна, которому не хватило видеопамяти.
const OOM_WAITS: [u64; 5] = [2, 10, 30, 60, 120];

/// Вернуть драйверу свободное во всех пулах устройства.
fn release(ordinal: usize) {
    let _ = synaptix_core::device::cuda::synchronize_all(ordinal);
    let _ = synaptix_core::memory::cuda_pool::hard_trim_all_pools_device(ordinal);
}

fn err(e: impl std::fmt::Display) -> Error {
    Error::Unsupported(format!("kandinsky-vsr: {e}"))
}

impl Kandinsky {
    pub fn open(path: &Path, ordinal: usize, scale: u32) -> Result<Self> {
        if !matches!(scale, 2 | 4) {
            return Err(Error::Unsupported(format!("kandinsky-vsr: масштаб ×{scale} (есть ×2 и ×4)")));
        }
        // без synaptix::init() у вызывающего (vexforge и др.): CPU-тензоры тоже
        synaptix_kernels_cpu::ensure_registered();
        synaptix_kernels_cuda::ensure_registered();
        let m = KandinskyVsr::load(path, Device::Cuda(ordinal), DType::BF16).map_err(err)?.fast();
        let window = std::env::var("VSR_WINDOW").ok().and_then(|s| s.parse().ok()).unwrap_or(121usize);
        Ok(Self {
            m: Some(m),
            ordinal,
            scale,
            window,
            overlap: 9,
            seed: 1137,
            w: 0,
            h: 0,
            buf: Vec::new(),
            covered: 0,
            pending: Vec::new(),
            out_w: 0,
            out_h: 0,
            rgba: Vec::new(),
            name: format!("Kandinsky 6 VSR ×{scale}"),
        })
    }

    fn emit_rgb(&mut self, rgb: &[u8], emit: &mut dyn FnMut(Frame)) {
        let n = (self.out_w * self.out_h) as usize;
        self.rgba.resize(n * 4, 255);
        for i in 0..n {
            self.rgba[i * 4..i * 4 + 3].copy_from_slice(&rgb[i * 3..i * 3 + 3]);
            self.rgba[i * 4 + 3] = 255;
        }
        emit(Frame { rgba: &self.rgba, width: self.out_w, height: self.out_h });
    }

    /// Увеличить `buf`; `last` — конец потока (хвост не придерживается).
    fn run(&mut self, last: bool, emit: &mut dyn FnMut(Frame)) -> Result<()> {
        if self.buf.is_empty() {
            return Ok(());
        }
        let clip = VideoFrames { w: self.w, h: self.h, frames: std::mem::take(&mut self.buf) };
        let m = self.m.as_ref().ok_or_else(|| err("модель закрыта"))?;
        let mut waits = OOM_WAITS.iter();
        let (out, _) = loop {
            match m.upscale(&clip, self.scale as f32, self.seed, &mut |_, _| {}) {
                // память занял другой процесс (служба моделей и т. п.): окно — это
                // минуты счёта, весь поток — часы, поэтому подождать и повторить
                Err(e) if e.is_oom() => match waits.next() {
                    Some(&s) => {
                        eprintln!("kandinsky-vsr: не хватает видеопамяти, повтор окна через {s} с ({e})");
                        release(self.ordinal);
                        std::thread::sleep(std::time::Duration::from_secs(s));
                    }
                    None => return Err(err(e)),
                },
                r => break r.map_err(err)?,
            }
        };
        self.seed = self.seed.wrapping_add(1);
        self.out_w = out.w as u32;
        self.out_h = out.h as u32;
        let mut frames = out.frames;
        // Перекрытие с прошлым окном: линейный переход.
        let ov = self.covered.min(frames.len()).min(self.pending.len());
        for k in 0..ov {
            let a = (k + 1) as f32 / (ov + 1) as f32;
            for (x, y) in self.pending[k].iter().zip(frames[k].iter_mut()) {
                *y = (*x as f32 * (1.0 - a) + *y as f32 * a).round() as u8;
            }
        }
        self.pending.clear();
        let keep = if last { 0 } else { self.overlap.min(frames.len().saturating_sub(1)) };
        let n = frames.len();
        for f in &frames[..n - keep] {
            let f = f.clone();
            self.emit_rgb(&f, emit);
        }
        if keep > 0 {
            self.pending = frames.split_off(n - keep);
            self.buf = clip.frames[clip.frames.len() - keep..].to_vec();
            self.covered = keep;
        } else {
            self.covered = 0;
        }
        Ok(())
    }
}

impl Upscaler for Kandinsky {
    fn name(&self) -> &str {
        &self.name
    }

    fn scale(&self) -> u32 {
        self.scale
    }

    fn latency(&self) -> usize {
        self.window
    }

    fn push(&mut self, rgba: &[u8], width: u32, height: u32, emit: &mut dyn FnMut(Frame)) -> Result<()> {
        let (w, h) = (width as usize, height as usize);
        if (self.w, self.h) != (w, h) && !self.buf.is_empty() {
            return Err(Error::Unsupported("kandinsky-vsr: размер кадра сменился посреди потока".into()));
        }
        self.w = w;
        self.h = h;
        let mut rgb = vec![0u8; w * h * 3];
        for i in 0..w * h {
            rgb[i * 3..i * 3 + 3].copy_from_slice(&rgba[i * 4..i * 4 + 3]);
        }
        self.buf.push(rgb);
        if self.buf.len() >= self.window {
            self.run(false, emit)?;
        }
        Ok(())
    }

    fn flush(&mut self, emit: &mut dyn FnMut(Frame)) -> Result<()> {
        if self.buf.len() > self.covered {
            self.run(true, emit)?;
        } else {
            // Новых кадров нет — отдать придержанный хвост как есть.
            for f in std::mem::take(&mut self.pending) {
                self.emit_rgb(&f, emit);
            }
            self.buf.clear();
            self.covered = 0;
        }
        Ok(())
    }

    fn reset(&mut self) {
        self.buf.clear();
        self.pending.clear();
        self.covered = 0;
    }
}

impl Drop for Kandinsky {
    /// Веса и активации — десятки гигабайт в пулах: без возврата драйверу
    /// процесс (служба, редактор) держал бы их до выхода.
    fn drop(&mut self) {
        drop(self.m.take());
        release(self.ordinal);
    }
}
