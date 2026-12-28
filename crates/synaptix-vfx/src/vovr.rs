//! VOVR как [`Upscaler`]: одношаговая диффузия, полностью потоковая. Кадры копятся
//! группами по 4, задержка — около 30 кадров; конец потока — [`Upscaler::flush`].

use std::path::Path;

use synaptix_core::device::Device;
use synaptix_video_vovr::pipeline::RgbFrame;
use synaptix_video_vovr::{Vovr as Model, VovrStream};

use crate::{Error, Frame, Result, Upscaler};

pub const ARCH: &str = synaptix_video_vovr::ARCH;

/// Запас энкодера вперёд (12) + кусок DiT (8) + запас декодера (6) + группа (4).
const LATENCY: usize = 30;
const SEED: u64 = 1137;

pub struct Vovr {
    /// `Option` — чтобы в `Drop` сначала отпустить веса, затем вернуть пулы драйверу.
    m: Option<Model>,
    ordinal: usize,
    scale: u32,
    stream: Option<((u32, u32), VovrStream)>,
    rgb: Vec<u8>,
    rgba: Vec<u8>,
    name: String,
}

fn release(ordinal: usize) {
    let _ = synaptix_core::device::cuda::synchronize_all(ordinal);
    let _ = synaptix_core::memory::cuda_pool::hard_trim_all_pools_device(ordinal);
}

fn err(e: impl std::fmt::Display) -> Error {
    Error::Unsupported(format!("vovr: {e}"))
}

impl Vovr {
    /// `scale` — от 1 (восстановление без увеличения) до 4.
    pub fn open(path: &Path, ordinal: usize, scale: u32) -> Result<Self> {
        if !(1..=4).contains(&scale) {
            return Err(Error::Unsupported(format!("vovr: масштаб ×{scale} (есть ×1…×4)")));
        }
        synaptix_kernels_cpu::ensure_registered();
        synaptix_kernels_cuda::ensure_registered();
        let m = match Model::load(path, Device::Cuda(ordinal)) {
            Ok(m) => m,
            Err(e) => {
                release(ordinal);
                return Err(err(e));
            }
        };
        Ok(Self { m: Some(m), ordinal, scale, stream: None, rgb: Vec::new(), rgba: Vec::new(), name: format!("VOVR ×{scale}") })
    }

    fn with(&mut self, emit: &mut dyn FnMut(Frame), f: impl FnOnce(&Model, &mut VovrStream, &[u8], &mut dyn FnMut(RgbFrame)) -> synaptix_video_vovr::Result<()>) -> Result<()> {
        let (Some(m), Some((_, s))) = (&self.m, &mut self.stream) else { return Ok(()) };
        let rgba = &mut self.rgba;
        let r = f(m, s, &self.rgb, &mut |o| {
            rgba.resize(o.w * o.h * 4, 255);
            for (d, s) in rgba.chunks_exact_mut(4).zip(o.rgb.chunks_exact(3)) {
                d[..3].copy_from_slice(s);
                d[3] = 255;
            }
            emit(Frame { rgba, width: o.w as u32, height: o.h as u32 });
        });
        if r.is_err() {
            // Состояние потока после сбоя (обычно — нехватка видеопамяти) неполное.
            self.stream = None;
            release(self.ordinal);
        }
        r.map_err(err)
    }
}

impl Upscaler for Vovr {
    fn name(&self) -> &str {
        &self.name
    }

    fn scale(&self) -> u32 {
        self.scale
    }

    fn latency(&self) -> usize {
        LATENCY
    }

    fn push(&mut self, rgba: &[u8], width: u32, height: u32, emit: &mut dyn FnMut(Frame)) -> Result<()> {
        if self.stream.as_ref().is_some_and(|(d, _)| *d != (width, height)) {
            self.flush(emit)?;
        }
        if self.stream.is_none() {
            let m = self.m.as_ref().ok_or_else(|| err("модель закрыта"))?;
            self.stream = Some(((width, height), m.stream(width as usize, height as usize, self.scale as usize, SEED).map_err(err)?));
        }
        self.rgb.clear();
        self.rgb.extend(rgba.chunks_exact(4).flat_map(|p| [p[0], p[1], p[2]]));
        self.with(emit, |m, s, rgb, e| s.push(m, rgb, e))
    }

    fn flush(&mut self, emit: &mut dyn FnMut(Frame)) -> Result<()> {
        let r = self.with(emit, |m, s, _, e| s.finish(m, e));
        self.stream = None;
        r
    }

    fn reset(&mut self) {
        self.stream = None;
    }
}

impl Drop for Vovr {
    fn drop(&mut self) {
        self.stream = None;
        drop(self.m.take());
        release(self.ordinal);
    }
}
